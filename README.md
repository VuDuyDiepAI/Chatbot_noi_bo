# MB Bank Internal RAG Chatbot

Hệ thống **Trợ lý AI nội bộ** dành cho **Ngân hàng TMCP Quân đội (MB Bank)**, xây dựng theo kiến trúc **Routing RAG Workflow (LangGraph + Corrective RAG)** — phục vụ tra cứu quy định, sản phẩm tín dụng, biểu phí, hướng dẫn nghiệp vụ kèm trích dẫn tài liệu gốc và công cụ tính toán tài chính chính xác.

---

## 1. Tổng quan & Năng lực cốt lõi

Hệ thống áp dụng **Routing RAG Workflow có kiểm soát** thiết kế riêng cho đặc thù văn bản và nghiệp vụ Ngân hàng MB:

1. **Hybrid Search (Dense Vector + BM25 Keyword + Weighted RRF)**
   - Kết hợp tìm kiếm ngữ nghĩa (`Vietnamese-SBERT 768D`) với tìm kiếm từ khóa `BM25Okapi` và thưởng điểm khớp chính xác mã hiệu văn bản (`01/2024/TT-NHNN`, `128/QĐ-MB`, `Điều 5`, `Khoản 2`, mã màn hình T24 / BIZ MBBank).
2. **Quản lý vòng đời & hiệu lực văn bản (Document Lifecycle Metadata)**
   - Tự động trích xuất số hiệu văn bản (`doc_number`), ngày ban hành (`issued_date`), ngày hiệu lực (`effective_date`) và trạng thái (`active` / `expired` / `amended` / `draft`).
   - Tự động loại trừ văn bản hết hiệu lực (`expired`) khi truy vấn và hỗ trợ cập nhật trạng thái nhanh qua API.
3. **Corrective RAG (Tự viết lại truy vấn có giới hạn)**
   - Khi bộ chấm điểm (`BAAI/bge-reranker-v2-m3`, chuẩn hóa sigmoid `[0, 1]`) chưa tìm được đoạn tài liệu đạt ngưỡng, `QueryRewriter` tự động mở rộng thuật ngữ/từ viết tắt nghiệp vụ MB (`KHCN`, `KHDN`, `SME`, `TSBD`, `SXKD`...) rồi truy xuất lại tối đa `MAX_REWRITE_ATTEMPTS` vòng trước khi trả về fallback an toàn.
4. **Công cụ tính toán tài chính riêng (Deterministic Financial Calculator)**
   - Tách riêng nhánh `CALCULATOR` bằng Python (`Decimal`) tính chính xác lãi vay dư nợ giảm dần, trả góp cố định (EMI), lãi đơn, tiền gửi tiết kiệm số App MBBank và xuất lịch trả nợ CSV — không để LLM tự nhẩm toán.
5. **Pipeline nạp tài liệu tối ưu & Giao diện MB Bank hiện đại**
   - Trang PDF văn bản gốc đi fast-path bằng `pdfplumber`; chỉ OCR chọn lọc các trang scan/bảng bằng **PaddleOCR v3.7 + PP-StructureV3 + ProtonX**, giữ nguyên cấu trúc bảng và chia chunk ngữ nghĩa (`SmartChunker v4`).
   - Giao diện **MB Bank Workplace** ([mb_chat_ui.py](RAG_Core/mb_chat_ui.py)) thiết kế sáng hiện đại theo nhận diện MB Bank với 4 phân hệ: **Trợ lý AI**, **Tính lãi & Khoản vay**, **Kho văn bản** và **Biểu lãi suất MB**.

---

## 2. Kiến trúc hệ thống

### Luồng nạp tài liệu (`Embedding_vectorDB` — port `8022` / host `18000`)

```mermaid
flowchart LR
    A["Upload File\n(PDF, DOCX, XLSX, TXT, Ảnh)"] --> B["MinIO Storage\n+ Milvus document_urls"]
    A --> C{"Phân loại trang\n(PageClassifier)"}
    C -- "Text gốc / DOCX" --> D["pdfplumber / python-docx\n(Fast-path)"]
    C -- "Scan / Bảng / Ảnh" --> E["PaddleOCR v3.7 +\nPP-StructureV3 + ProtonX"]
    D --> F["Metadata hiệu lực\n+ SmartChunker v4"]
    E --> F
    F --> G["Vietnamese-SBERT 768D\n(Batch Embedding)"]
    G --> H["Milvus: document_chunks"]
```

### Luồng hỏi đáp (`RAG_Core` — port `8522` / host `18501`)

```mermaid
flowchart TD
    Q["Câu hỏi người dùng\n+ Lịch sử hội thoại"] --> R["Router\n(Phân loại + Contextualize follow-up)"]
    R -- "HELLO" --> H["HelloHandler"]
    R -- "CALCULATOR" --> CALC["CalculatorHandler\n(Python Decimal Tool)"]
    R -- "CHATTER / OTHER / REPORTER" --> MISC["Chatter / Other / Reporter"]
    R -- "FAQ / Nghiệp vụ" --> PAR["Chạy song song:\nFAQ Search & Hybrid Retriever\n(Vector + BM25 + Lọc hiệu lực)"]
    PAR -- "FAQ đạt ngưỡng" --> FAQ["FAQHandler (Streaming)"]
    PAR -- "Chưa trúng FAQ" --> G["Grader\n(BGE-Reranker-v2-m3 Sigmoid)"]
    G -- "Đạt ngưỡng" --> GEN["Generator (Streaming)\n+ Trích dẫn nguồn & Link tải"]
    G -- "Chưa đạt & còn lượt thử" --> RW["QueryRewriter\n(Corrective RAG)"]
    RW --> RET["Hybrid Retriever"]
    RET --> G
    G -- "Hết lượt thử" --> NEI["NotEnoughInfo\n(Fallback an toàn + Hotline 1900 545 426)"]
```

---

## 3. Tech Stack

| Lớp | Công nghệ sử dụng |
|---|---|
| **LLM** | Ollama local hoặc Google Colab GPU (`qwen2.5:7b` / `gpt-oss:20b` qua `langchain-ollama` & `httpx` SSE streaming) |
| **Embedding** | `keepitreal/vietnamese-sbert` (768 chiều, cosine) |
| **Hybrid Search** | Milvus `v2.3.0` (HNSW) + `BM25Okapi` + Weighted RRF + Exact Legal-Code Boost |
| **Reranker** | `BAAI/bge-reranker-v2-m3` (`transformers`, chuẩn hóa sigmoid `[0, 1]`) |
| **OCR & Tài liệu** | `PaddleOCR 3.7.0` (`PP-OCRv5_mobile` + `PP-StructureV3`), `pdfplumber`, `python-docx`, `pandas`, `ProtonX` |
| **Workflow & UI** | `LangGraph`, `FastAPI`, `Uvicorn`, `Streamlit` (`mb_chat_ui.py`) & Web Workspace (`/ui`) |
| **Lưu trữ & Hạ tầng** | `Milvus v2.3.0`, `MinIO`, `etcd v3.5.23`, `Attu`, `Docker Compose`, CUDA `12.6` |

---

## 4. Cấu trúc dự án

```text
.
├── Embedding_vectorDB/                 # Dịch vụ OCR, chunking & nạp văn bản (port 8022)
│   ├── main.py                         # FastAPI (upload, lifecycle status, FAQ, URL, health)
│   ├── config.py                       # Cấu hình từ biến môi trường
│   ├── paddle_ocr_processor.py         # PaddleOCR v3.7 + PP-StructureV3 + ProtonX
│   ├── document_processor.py           # SmartChunker v4 + trích xuất metadata hiệu lực
│   ├── embedding_service.py            # Vietnamese-SBERT batch embedding
│   ├── milvus_client.py                # Quản lý collection Milvus & cập nhật hiệu lực
│   ├── document_urls_collection.py     # Quản lý collection document_urls
│   ├── create_collections.py           # Khởi tạo 3 collection Milvus
│   ├── upload_and_store_urls.py        # Upload hàng loạt tài liệu lên MinIO
│   └── check_and_download_teacher.py   # Kiểm tra/tải model ProtonX
│
├── RAG_Core/                           # Dịch vụ hỏi đáp RAG & giao diện MB Bank (port 8522)
│   ├── main.py                         # Entry point khởi chạy FastAPI RAG
│   ├── mb_chat_ui.py                   # Giao diện Streamlit MB Bank Workplace
│   ├── .streamlit/config.toml          # Cấu hình theme sáng chuẩn MB (#141ED2)
│   ├── assets/                         # Logo chính thức MB Bank & ảnh banner
│   ├── frontend/                       # Web Workspace tích hợp sẵn tại /ui
│   ├── api/                            # FastAPI endpoints & Pydantic schemas
│   ├── workflow/rag_workflow.py        # LangGraph Routing Workflow + Corrective RAG
│   ├── agents/                         # Các node xử lý: Router, Retriever, Grader, Rewriter, Generator, Calculator...
│   ├── tools/                          # Hybrid Search (BM25 + RRF), Vector Search & Financial Calculator
│   ├── models/                         # Ollama LLM, Vietnamese-SBERT Embedding & BGE Reranker
│   ├── database/milvus_client.py       # Kết nối Milvus, lọc hiệu lực & nạp corpus BM25
│   ├── services/                       # Ánh xạ URL tài liệu & Kho tri thức nội bộ cục bộ (Strict Grounded RAG)
│   ├── config/settings.py              # Cấu hình hệ thống đọc từ .env
│   └── utils/text_utils.py             # Tokenize tiếng Việt, trích mã văn bản, format lịch sử
│
├── docker-compose.yml                  # Điều phối etcd, MinIO, Milvus, Attu, document-api, rag-api
├── Dockerfile                          # CUDA 12.6 + Python 3.10 + PaddleOCR + PyTorch
├── requirements.txt                    # Thư viện Python
├── .env.example                        # Mẫu biến môi trường chuẩn
└── .gitignore
```

---

## 5. Cài đặt & Khởi chạy

### Bước 1: Cấu hình biến môi trường
```bash
cp .env.example .env
```
Điều chỉnh `OLLAMA_URL` và `LLM_MODEL` trong `.env` theo môi trường Ollama local hoặc URL tunnel từ Google Colab GPU.

### Bước 2: Khởi chạy đầy đủ bằng Docker Compose (Milvus + MinIO + API)
```bash
docker compose up -d --build
```

| Dịch vụ | Cổng Host | Mô tả |
|---|---|---|
| **MB Bank Streamlit UI** | `http://localhost:8501` | Giao diện làm việc chính MB Bank Workplace |
| **Document API** | `http://localhost:18000/docs` | Nạp tài liệu, OCR, quản lý FAQ & hiệu lực văn bản |
| **RAG Core API & Web UI** | `http://localhost:18501/ui` | Hỏi đáp RAG streaming SSE, tính lãi vay & Web Workspace |
| **MinIO API / Console** | `19100` / `19101` | Lưu trữ file gốc tài liệu |
| **Milvus / Attu** | `19532` / `13000` | Vector database & giao diện quản trị |

### Bước 3: Chạy giao diện MB Bank Workplace (Local)
```bash
# Terminal 1 — Khởi chạy Backend API (cổng 8522)
cd RAG_Core
python -m uvicorn api.main:app --host 127.0.0.1 --port 8522

# Terminal 2 — Khởi chạy Giao diện Streamlit MB Bank (cổng 8501)
cd RAG_Core
streamlit run mb_chat_ui.py --server.port 8501
```
Mở trình duyệt tại `http://127.0.0.1:8501` (hoặc Web UI tích hợp tại `http://127.0.0.1:8522/ui`).
