# Document Ingestion API Documentation (v6.1)

Base URL mặc định:
- Chạy local: `http://localhost:8022`
- Chạy Docker Compose: `http://localhost:18000`
- Swagger UI: `<BASE_URL>/docs`

---

## 1. Health Check
```http
GET /api/v1/health
```
Trả về trạng thái kết nối `milvus`, `embedding_model`, `paddle_ocr_v3`, `pp_structure_v3`, `protonx_correction`, `minio` và cờ `lifecycle_fields_enabled`.

---

## 2. Xử lý & Nạp tài liệu (Trọn gói)
```http
POST /api/v1/process-document
Content-Type: multipart/form-data
```

| Field | Kiểu | Bắt buộc | Mô tả |
|---|---|:---:|---|
| `file` | File | Có | `.pdf`, `.docx`, `.doc`, `.xlsx`, `.xls`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.tiff` |
| `document_id` | string | Không | Tự sinh từ tên file nếu bỏ trống |
| `chunk_mode` | string | Không | `smart` (mặc định), `sentence`, `legacy` |
| `upload_to_minio` | bool | Không | Mặc định `true` |
| `correction_model` | string | Không | Override ProtonX: `student` / `teacher` / `nano` |
| `doc_number` | string | Không | Số hiệu văn bản (vd: `01/2024/TT-NHNN`). Tự trích xuất nếu bỏ trống |
| `issued_date` | string | Không | Ngày ban hành (`YYYY-MM-DD`). Tự trích xuất nếu bỏ trống |
| `effective_date` | string | Không | Ngày hiệu lực (`YYYY-MM-DD`) |
| `effective_status` | string | Không | `active` (mặc định), `expired`, `amended`, `draft` |
| `replaces_doc_id` | string | Không | Nếu cung cấp, tự động đánh dấu tài liệu cũ là `expired` |

Ví dụ:
```bash
curl -X POST "http://localhost:18000/api/v1/process-document" \
  -F "file=@quy_dinh_cho_vay_mua_nha_mb.pdf" \
  -F "doc_number=123/QĐ-MB" \
  -F "effective_status=active"
```

---

## 3. Cập nhật trạng thái hiệu lực văn bản
```http
PATCH /api/v1/document/status/{document_id}
Content-Type: application/json
```
Body:
```json
{
  "effective_status": "expired",
  "effective_date": "2026-01-01"
}
```
> Sau khi cập nhật trạng thái hiệu lực hoặc nạp văn bản mới, gọi `POST <RAG_API_URL>/hybrid-index/refresh` để làm mới cache BM25 ngay lập tức.

---

## 4. Quản lý tài liệu & URL
- **Xóa tài liệu (xóa cả chunks trong `document_chunks` và URL trong `document_urls`)**:
  ```http
  DELETE /api/v1/document/delete/{document_id}
  ```
- **Tra cứu URL công khai của tài liệu**:
  ```http
  GET /api/v1/document/url/{document_id}
  ```
- **Chỉ upload file lên MinIO và lưu URL (không OCR/chunking)**:
  ```http
  POST /api/v1/document/upload-url
  ```

---

## 5. Quản lý FAQ
- **Thêm FAQ**:
  ```http
  POST /api/v1/faq/add
  Content-Type: application/json
  ```
  ```json
  {
    "faq_id": "faq_001",
    "question": "Điều kiện vay vốn mua nhà tại MB Bank là gì?",
    "answer": "Khách hàng cá nhân có nguồn thu nhập ổn định và tài sản bảo đảm hợp lệ theo quy định của MB..."
  }
  ```
- **Xóa FAQ**:
  ```http
  DELETE /api/v1/faq/delete/{faq_id}
  ```

---

## 6. Sửa chính tả tiếng Việt (Standalone Debug)
```http
POST /api/v1/correct-text
Content-Type: application/json
```
```json
{
  "text": "ngan hang TMCP Quan doi MB ho tro khach hang vay mua nha",
  "model": "student"
}
```
