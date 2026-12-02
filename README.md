# MB Bank Internal RAG Chatbot

Hệ thống **Trợ lý AI nội bộ** dành cho **Ngân hàng TMCP Quân đội (MB Bank)**, chạy hoàn toàn on-premise trên GPU với kiến trúc **Routing RAG Workflow (LangGraph + Corrective RAG)** — phục vụ tra cứu quy định, sản phẩm tín dụng, biểu phí, hướng dẫn nghiệp vụ kèm trích dẫn tài liệu gốc và công cụ tính toán tài chính chính xác.

---

## 1. Tổng quan & Năng lực cốt lõi

Thay vì dùng kiến trúc tự do nhiều vòng gây độ trễ cao và khó kiểm soát, hệ thống áp dụng **Routing RAG Workflow có kiểm soát** được thiết kế riêng cho đặc thù văn bản và nghiệp vụ Ngân hàng MB:

1. **Hybrid Search (Dense Vector + BM25 Keyword + Weighted RRF)**
   - Kết hợp tìm kiếm ngữ nghĩa (`Vietnamese-SBERT 768D`) với tìm kiếm từ khóa `BM25Okapi` và thưởng điểm khớp chính xác mã hiệu văn bản (`01/2024/TT-NHNN`, `128/QĐ-MB`, `Điều 5`, `Khoản 2`, mã màn hình T24 / BIZ MBBank).
2. **Quản lý vòng đời & hiệu lực văn bản (Document Lifecycle Metadata)**
   - Tự động trích xuất số hiệu văn bản (`doc_number`), ngày ban hành (`issued_date`), ngày hiệu lực (`effective_date`) và theo dõi trạng thái (`active` / `expired` / `amended` / `draft`).
   - Tự động loại trừ văn bản `expired` khi truy vấn và hỗ trợ cập nhật trạng thái nhanh qua `PATCH /api/v1/document/status/{document_id}`.
3. **Corrective RAG (Vòng lặp tự sửa truy vấn có giới hạn)**
   - Khi bộ chấm điểm (`Grader` — `BAAI/bge-reranker-v2-m3` chuẩn hóa sigmoid `[0, 1]`) chưa tìm được đoạn tài liệu đạt ngưỡng, `QueryRewriter` tự động mở rộng thuật ngữ/từ viết tắt nghiệp vụ MB (`KHCN`, `KHDN`, `SME`, `TSBD`, `SXKD`...) rồi truy xuất lại tối đa `MAX_REWRITE_ATTEMPTS` vòng trước khi trả về fallback an toàn.
4. **Công cụ tính toán tài chính riêng (Deterministic Financial Calculator)**
   - Tách riêng nhánh `CALCULATOR` bằng Python (`Decimal`) để tính lãi vay dư nợ giảm dần, trả góp niên kim cố định (EMI), lãi đơn, tiền gửi tiết kiệm số App MBBank và biểu lãi suất tham khảo MB Bank — tuyệt đối không để LLM tự nhẩm toán.
5. **Pipeline nạp tài liệu tối ưu (PDF / DOCX / XLSX / Ảnh)**
   - Trang PDF văn bản gốc đi fast-path bằng `pdfplumber`; chỉ render chọn lọc các trang scan/bảng/hỗn hợp sang **PaddleOCR v3.7.0 + PP-StructureV3 (`PP-OCRv5_mobile`)**, chuyển bảng HTML có `colspan`/`rowspan` sang Markdown nguyên vẹn, hậu xử lý chính tả tiếng Việt bằng **ProtonX** (chỉ áp dụng cho text từ OCR để tránh timeout trên file lớn), rồi chia chunk ngữ nghĩa giữ nguyên ngữ cảnh heading (`SmartChunker v4`).

---

## 2. Kiến trúc hệ thống

### Luồng nạp tài liệu (`Embedding_vectorDB` — port `8022` / host `18000`)

```mermaid
flowchart LR
    A["Upload File\n(PDF, DOCX, XLSX, TXT, Ảnh)"] --> B["MinIO Storage\n+ Milvus document_urls"]
    A --> C{"Phân loại trang\n(PageClassifier)"}
    C -- "Text gốc / DOCX" --> D["pdfplumber / python-docx\n(Fast-path)"]
    C -- "Scan / Bảng / Ảnh" --> E["PaddleOCR v3.7 +\nPP-StructureV3 + ProtonX"]
    D --> F["Trích xuất Metadata hiệu lực\n+ SmartChunker v4"]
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
    G -- "Hết lượt thử" --> NEI["NotEnoughInfo\n(Fallback tĩnh + Hotline 1900 545 426)"]
```

---

## 3. Tech Stack

| Lớp | Công nghệ sử dụng |
|---|---|
| **LLM nội bộ** | `gpt-oss:20b` qua Ollama (`langchain-ollama` & `httpx` SSE streaming) |
| **Embedding** | `keepitreal/vietnamese-sbert` (768 chiều, normalized cosine) |
| **Hybrid Search** | Milvus `v2.3.0` (HNSW Cosine) + Pure-Python `BM25Okapi` + Weighted RRF + Exact Legal-Code Boost |
| **Reranker** | Local cross-encoder `BAAI/bge-reranker-v2-m3` (`transformers`, FP16 GPU, chuẩn hóa sigmoid `[0, 1]`) |
| **OCR & Tài liệu** | `PaddleOCR 3.7.0` (`PP-OCRv5_mobile` + `PP-StructureV3`), `pdfplumber`, `python-docx`, `pandas`, `ProtonX` |
| **Workflow & UI** | `LangGraph`, `FastAPI`, `Uvicorn`, `Streamlit` (`mb_chat_ui.py`) & Web Workspace tích hợp (`/ui`) |
| **Lưu trữ & Hạ tầng** | `Milvus v2.3.0`, `MinIO`, `etcd v3.5.23`, `Attu`, `Docker Compose`, CUDA `12.6` |

---

## 4. Cấu trúc dự án

```text
.
├── Embedding_vectorDB/                 # Dịch vụ xử lý, OCR, chunking & nạp dữ liệu (port 8022)
│   ├── main.py                         # FastAPI v6.1 (upload, lifecycle status, FAQ, URL, health)
│   ├── config.py                       # Cấu hình từ biến môi trường
│   ├── paddle_ocr_processor.py         # PaddleOCR v3.7 + PP-StructureV3 + ProtonX + selective PDF render
│   ├── document_processor.py           # SmartChunker v4 + tự trích xuất metadata hiệu lực văn bản
│   ├── embedding_service.py            # Vietnamese-SBERT batch embedding (GPU/CPU fallback)
│   ├── milvus_client.py                # MilvusManager v3 (schema-aware + cập nhật effective_status)
│   ├── document_urls_collection.py     # Quản lý collection document_urls
│   ├── create_collections.py           # Script CLI khởi tạo 3 collection Milvus
│   ├── upload_and_store_urls.py        # Script upload hàng loạt URL lên MinIO/Cloudinary/GitHub
│   ├── check_and_download_teacher.py   # Kiểm tra/tải cache model ProtonX
│   ├── test_API.py                     # Script batch upload & kiểm thử Document API
│   └── API_DOCUMENTATION.md            # Tài liệu chi tiết Document API v6.1
│
├── RAG_Core/                           # Dịch vụ hỏi đáp RAG & giao diện MB Bank (port 8522)
│   ├── main.py                         # Entry point khởi chạy FastAPI RAG
│   ├── assets/mb_logo.png              # Logo chính thức Ngân hàng TMCP Quân đội (MB)
│   ├── mb_chat_ui.py                   # Giao diện Streamlit tối giản sang trọng chuẩn MB Bank
│   ├── frontend/                       # Web Workspace tích hợp sẵn tại /ui (không phụ thuộc CDN)
│   │   ├── index.html
│   │   ├── styles.css
│   │   ├── app.js
│   │   └── assets/mb_logo.png
│   ├── api/
│   │   ├── main.py                     # FastAPI v3.2 (/ui, /chat, /api/calculate, /api/rates, /health, /workflow)
│   │   └── schemas.py                  # Pydantic schemas (kèm doc_number, effective_status, url)
│   ├── workflow/
│   │   └── rag_workflow.py             # LangGraph Routing Workflow + Corrective RAG + Streaming SSE
│   ├── agents/                         # Các node xử lý chuyên trách trong workflow
│   │   ├── supervisor.py               # Router phân loại yêu cầu & chuẩn hóa ngữ cảnh follow-up
│   │   ├── faq_agent.py                # Node tra cứu & trả lời FAQ
│   │   ├── retriever_agent.py          # Node truy xuất Hybrid Search
│   │   ├── grader_agent.py             # Node chấm điểm BGE-Reranker
│   │   ├── query_rewriter.py           # Node viết lại truy vấn (Corrective RAG)
│   │   ├── generator_agent.py          # Node tổng hợp câu trả lời kèm trích dẫn nguyên văn
│   │   ├── calculator_agent.py         # Node trích tham số & gọi công cụ tính toán tài chính
│   │   ├── hello_agent.py              # Node chào hỏi / giới thiệu
│   │   ├── reporter_agent.py           # Node kiểm tra kết nối DB & báo trạng thái hệ thống
│   │   └── base_agent.py               # StreamingChatter / StreamingOther / StreamingNotEnoughInfo
│   ├── tools/
│   │   ├── hybrid_search.py            # BM25Okapi + Exact Legal-Code Boost + Weighted RRF
│   │   ├── vector_search.py            # LangChain tools kết nối Hybrid Search, Milvus & Reranker
│   │   └── banking_calculator.py       # Hàm tính lãi vay/tiết kiệm chính xác (Decimal) & biểu lãi suất MB
│   ├── models/
│   │   ├── llm_model.py                # Ollama client (non-streaming + raw async streaming)
│   │   ├── embedding_model.py          # Vietnamese-SBERT wrapper
│   │   └── reranker_model.py           # Local BGE-Reranker-v2-m3 (sigmoid normalized)
│   ├── database/
│   │   └── milvus_client.py            # MilvusClient v4 (lọc effective_status + tải corpus BM25)
│   ├── services/
│   │   └── document_url_service.py     # Ánh xạ document_id -> URL tải tài liệu
│   ├── config/
│   │   └── settings.py                 # Pydantic BaseSettings đọc từ .env
│   ├── utils/
│   │   └── text_utils.py               # Tokenize tiếng Việt, trích mã văn bản, format lịch sử chat
│   └── chat_client.py                  # Client CLI kiểm thử nhanh qua terminal
│
├── tests/
│   └── test_upgrades.py                # Bộ unit test tự động cho toàn bộ tính năng
├── docker-compose.yml                  # Điều phối etcd, MinIO, Milvus, Attu, document-api, rag-api
├── Dockerfile                          # CUDA 12.6 + Python 3.10 + PaddleOCR + PyTorch
├── requirements.txt                    # Danh sách thư viện Python
├── .env.example                        # Mẫu biến môi trường chuẩn
└── .gitignore
```

---

## 5. Cài đặt và khởi chạy

### Bước 1: Tạo file cấu hình `.env`
```bash
cp .env.example .env
```

### Bước 2: Khởi động dịch vụ bằng Docker Compose
```bash
docker compose up -d --build
docker compose ps
```

| Dịch vụ | Cổng Host | Mô tả |
|---|---|---|
| **Document API** | `http://localhost:18000` (`/docs`) | Nạp tài liệu, OCR, quản lý FAQ & hiệu lực văn bản |
| **RAG Core API & Web UI** | `http://localhost:18501` (`/ui`, `/docs`) | Hỏi đáp RAG streaming SSE, tính toán tài chính & Web Workspace |
| **MinIO API / Console** | `19100` / `19101` | Lưu trữ file gốc tài liệu |
| **Milvus / Attu** | `19532` / `13000` | Vector database & giao diện quản trị |

### Bước 3: Chạy giao diện MB Bank Workplace
- **Streamlit UI (`mb_chat_ui.py`)**:
  ```bash
  cd RAG_Core
  streamlit run mb_chat_ui.py --server.port 8501
  # Mở trình duyệt tại: http://127.0.0.1:8501
  ```
- **Web Workspace tích hợp sẵn (không cần Streamlit)**:
  ```bash
  cd RAG_Core
  python -m uvicorn api.main:app --host 127.0.0.1 --port 8522
  # Mở trình duyệt tại: http://127.0.0.1:8522/ui
  ```
- **CLI Client**:
  ```bash
  python RAG_Core/chat_client.py --url http://127.0.0.1:8522
  ```

---

## 6. Kiểm thử tự động

```bash
pytest -v tests/test_upgrades.py
```
