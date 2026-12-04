#!/usr/bin/env python3
"""
main.py — Unified Document Processing API v6.1
===============================================
Nâng cấp v6.1:
  - Hỗ trợ metadata hiệu lực văn bản: doc_number, issued_date, effective_date,
    effective_status (active/expired/amended/draft), replaces_doc_id (tự động
    trích xuất số hiệu + ngày ban hành nếu không truyền qua Form).
  - Thêm PATCH /api/v1/document/status/{document_id} để cập nhật hiệu lực văn bản
    (đánh dấu văn bản hết hiệu lực / bị thay thế).
  - Tối ưu hiệu năng ingestion: không block FastAPI event loop (run_in_threadpool),
    tắt ProtonX trên PDF/DOCX text gốc (CORRECT_DIGITAL_TEXT=false), cache corrector.
  - Xóa document đồng thời dọn URL trong document_urls.
  - Kiểm tra giới hạn dung lượng MAX_FILE_SIZE và dùng cấu hình chuẩn từ config.py.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
import uvicorn
import tempfile
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import uuid
import re
import io
import logging
from collections import Counter
from typing import Optional, List, Dict, Any

from document_processor import (
    DocumentProcessor,
    ChunkRecord,
    VALID_EFFECTIVE_STATUSES,
    extract_document_metadata,
)
from embedding_service import EmbeddingService
from milvus_client import MilvusManager
from config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="MB Bank Unified Document Processing API",
    version="6.1.0",
    description=(
        "PaddleOCR v3.7.0 (PP-OCRv5 + PP-StructureV3) + "
        "ProtonX Vietnamese Text Correction + "
        "Document Lifecycle Metadata + "
        "Vietnamese SBERT 768D Embedding + Milvus + MinIO"
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# GLOBAL SERVICES
# =====================================================================

MILVUS_HOST = config.MILVUS_HOST
MILVUS_PORT = str(config.MILVUS_PORT)

MINIO_INTERNAL_ENDPOINT = config.MINIO_INTERNAL_ENDPOINT
MINIO_PUBLIC_ENDPOINT = config.MINIO_PUBLIC_ENDPOINT
MINIO_ACCESS_KEY = config.MINIO_ACCESS_KEY
MINIO_SECRET_KEY = config.MINIO_SECRET_KEY
MINIO_BUCKET = config.MINIO_BUCKET
MINIO_SECURE = config.MINIO_SECURE

milvus_manager = MilvusManager(
    host=MILVUS_HOST,
    port=MILVUS_PORT,
    embedding_dim=config.EMBEDDING_DIMENSION,
)
doc_processor = DocumentProcessor(
    use_gpu=config.USE_GPU,
    correction_model=config.CORRECTION_MODEL,
    lang=config.OCR_LANG,
    enable_spell_correction=config.ENABLE_SPELL_CORRECTION,
    correct_digital_text=config.CORRECT_DIGITAL_TEXT,
)
embedding_service = EmbeddingService()

_minio_client = None
_url_manager = None


# =====================================================================
# HELPERS
# =====================================================================

def sanitize_id(text: str) -> str:
    s = re.sub(r"[^\w\-_.]", "_", text)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def get_safe_temp_filename(original_filename: str) -> str:
    _, ext = os.path.splitext(original_filename)
    return f"tmp_{uuid.uuid4().hex[:8]}{ext.lower()}"


def _chunk_preview(record: ChunkRecord, idx: int) -> Dict[str, Any]:
    flags = []
    if record.has_image:
        flags.append("has_image")
    if record.has_table:
        flags.append("has_table")
    if record.has_heading:
        flags.append("has_heading")
    if record.is_overlap:
        flags.append("is_overlap")

    preview = record.content[:200].replace("\n", " ")
    if len(record.content) > 200:
        preview += "..."

    return {
        "chunk_index": idx,
        "milvus_id": record.milvus_id,
        "chunk_type": record.chunk_type,
        "section_path": record.section_path,
        "page_num": record.page_num,
        "part_index": record.part_index,
        "token_count": record.token_count,
        "char_count": record.char_count,
        "effective_status": record.effective_status,
        "doc_number": record.doc_number,
        "flags": flags,
        "content_preview": preview,
    }


def _extract_file_to_markdown(
    processor: DocumentProcessor,
    temp_file_path: str,
    file_ext: str,
) -> str:
    if file_ext == ".pdf":
        return processor.process_pdf(temp_file_path)
    if file_ext in (".doc", ".docx"):
        return processor.process_word(temp_file_path)
    if file_ext in (".xls", ".xlsx"):
        return processor.process_excel(temp_file_path)
    if file_ext in (".png", ".jpg", ".jpeg", ".tiff"):
        return processor.process_image(temp_file_path)
    if file_ext == ".txt":
        text_content = None
        for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                with open(temp_file_path, "r", encoding=enc) as f:
                    text_content = f.read()
                break
            except UnicodeDecodeError:
                continue
        if text_content is None:
            raise ValueError("Cannot decode text file")
        return processor.process_text(text_content)
    raise ValueError(f"Unsupported extension: {file_ext}")


def _embed_chunk_records(chunk_records: List[ChunkRecord]) -> tuple[int, int]:
    texts = [r.content_with_ctx for r in chunk_records]
    try:
        vectors = embedding_service.get_batch_embeddings(texts, batch_size=32)
        for record, vec in zip(chunk_records, vectors):
            record.content_vector = vec
        return len(chunk_records), 0
    except Exception as e:
        logger.warning(f"Batch embed failed, falling back to per-chunk: {e}")
        embed_ok = embed_fail = 0
        for record in chunk_records:
            try:
                record.content_vector = embedding_service.get_embedding(record.content_with_ctx)
                embed_ok += 1
            except Exception:
                record.content_vector = [0.0] * config.EMBEDDING_DIMENSION
                embed_fail += 1
        return embed_ok, embed_fail


# =====================================================================
# MINIO & URL HELPERS
# =====================================================================

def _get_minio_client():
    global _minio_client
    if _minio_client is not None:
        return _minio_client
    try:
        from minio import Minio
        import json

        client = Minio(
            MINIO_INTERNAL_ENDPOINT,
            access_key=MINIO_ACCESS_KEY,
            secret_key=MINIO_SECRET_KEY,
            secure=MINIO_SECURE,
        )
        if not client.bucket_exists(MINIO_BUCKET):
            client.make_bucket(MINIO_BUCKET)

        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": "*"},
                    "Action": ["s3:GetObject"],
                    "Resource": [f"arn:aws:s3:::{MINIO_BUCKET}/*"],
                }
            ],
        }
        client.set_bucket_policy(MINIO_BUCKET, json.dumps(policy))
        _minio_client = client
        logger.info(f"✅ MinIO ready: {MINIO_INTERNAL_ENDPOINT}/{MINIO_BUCKET}")
        return client
    except Exception as e:
        logger.warning(f"⚠️ MinIO init failed: {e}")
        return None


def _upload_to_minio(file_bytes: bytes, document_id: str, file_ext: str) -> Optional[str]:
    client = _get_minio_client()
    if client is None:
        return None

    content_types = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".doc": "application/msword",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xls": "application/vnd.ms-excel",
        ".txt": "text/plain",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".tiff": "image/tiff",
    }
    content_type = content_types.get(file_ext, "application/octet-stream")
    object_name = f"{document_id}{file_ext}"

    try:
        client.put_object(
            MINIO_BUCKET,
            object_name,
            io.BytesIO(file_bytes),
            length=len(file_bytes),
            content_type=content_type,
        )
        protocol = "https" if MINIO_SECURE else "http"
        return f"{protocol}://{MINIO_PUBLIC_ENDPOINT}/{MINIO_BUCKET}/{object_name}"
    except Exception as e:
        logger.error(f"❌ MinIO upload error: {e}")
        return None


def _get_url_manager():
    global _url_manager
    if _url_manager is None:
        from document_urls_collection import DocumentURLsManager

        _url_manager = DocumentURLsManager(host=MILVUS_HOST, port=MILVUS_PORT)
        _url_manager.create_collection()
        _url_manager._embedding_model = embedding_service.model
    return _url_manager


def _store_url_in_milvus(document_id: str, url: str, filename: str, file_ext: str) -> bool:
    try:
        manager = _get_url_manager()
        return manager.insert_url(
            document_id=document_id,
            url=url,
            filename=filename,
            file_type=file_ext,
        )
    except Exception as e:
        logger.error(f"❌ URL store error: {e}")
        return False


def _delete_url_from_milvus(document_id: str) -> bool:
    try:
        manager = _get_url_manager()
        return manager.delete_url(document_id)
    except Exception as e:
        logger.warning(f"⚠️ URL delete warning for {document_id}: {e}")
        return False


# =====================================================================
# STARTUP
# =====================================================================

@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        await milvus_manager.initialize()
        _get_minio_client()
        logger.info("✅ Document API v6.1 started")
        logger.info(f"   Milvus               : {MILVUS_HOST}:{MILVUS_PORT}")
        logger.info(f"   MinIO                : {MINIO_INTERNAL_ENDPOINT}/{MINIO_BUCKET}")
        logger.info("   OCR Engine           : PaddleOCR v3.7.0 (PP-OCRv5 + PP-StructureV3)")
        logger.info(
            f"   ProtonX Correction   : {config.CORRECTION_MODEL} "
            f"(correct_digital_text={config.CORRECT_DIGITAL_TEXT})"
        )
        logger.info(f"   OCR Lang             : {config.OCR_LANG}")
    except Exception as e:
        logger.error(f"⚠️ Startup warning: {e}")
    yield


app.router.lifespan_context = lifespan


# =====================================================================
# ENDPOINTS
# =====================================================================

@app.get("/")
async def root():
    return {
        "service": "MB Bank Unified Document Processing API",
        "version": "6.1.0",
        "status": "running",
        "features": {
            "ocr_engine": "PaddleOCR v3.7.0 (PP-OCRv5 + PP-StructureV3)",
            "text_correction": f"ProtonX Vietnamese ({config.CORRECTION_MODEL}, digital={config.CORRECT_DIGITAL_TEXT})",
            "table_parsing": "PP-StructureV3 HTML->Markdown (colspan/rowspan aware)",
            "smart_chunking": "semantic v4 (heading/table/image/toc aware)",
            "lifecycle_metadata": "doc_number, issued_date, effective_date, effective_status, replaces_doc_id",
            "embedding": f"{config.EMBEDDING_MODEL} ({config.EMBEDDING_DIMENSION}D)",
            "storage": "Milvus (document_chunks, faq_embeddings, document_urls) + MinIO",
        },
        "supported_formats": [
            ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".txt",
            ".png", ".jpg", ".jpeg", ".tiff",
        ],
        "collections": ["document_chunks", "faq_embeddings", "document_urls"],
    }


@app.post("/api/v1/process-document")
async def process_document(
    file: UploadFile = File(...),
    document_id: Optional[str] = Form(None),
    chunk_mode: str = Form("smart"),
    upload_to_minio: bool = Form(True),
    correction_model: Optional[str] = Form(None),
    # Lifecycle / legal metadata (optional — tự động trích nếu để trống)
    doc_number: Optional[str] = Form(None),
    issued_date: Optional[str] = Form(None),
    effective_date: Optional[str] = Form(None),
    effective_status: str = Form("active"),
    replaces_doc_id: Optional[str] = Form(None),
):
    """
    Pipeline đầy đủ v6.1:
      1. Kiểm tra file & lưu tạm
      2. Upload MinIO + lưu URL vào document_urls
      3. Trích xuất văn bản (non-blocking threadpool): pdfplumber / PaddleOCR v3.7 + ProtonX
      4. Tự trích xuất & hợp nhất metadata hiệu lực văn bản
      5. SmartChunker v4 -> ChunkRecord list
      6. Batch Embed (Vietnamese SBERT 768D) -> Insert vào Milvus document_chunks
      7. Nếu có replaces_doc_id -> tự động đánh dấu văn bản cũ là 'expired'
    """
    temp_file_path = None

    try:
        if not file.filename:
            raise HTTPException(400, "No file provided")

        allowed_ext = {
            ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".txt",
            ".png", ".jpg", ".jpeg", ".tiff",
        }
        original_filename = file.filename
        file_ext = os.path.splitext(original_filename)[1].lower()

        if file_ext not in allowed_ext:
            raise HTTPException(400, f"File type {file_ext} not supported")

        valid_modes = ["smart", "sentence", "legacy"]
        if chunk_mode not in valid_modes:
            raise HTTPException(400, f"chunk_mode must be one of: {valid_modes}")

        status_clean = effective_status.strip().lower()
        if status_clean not in VALID_EFFECTIVE_STATUSES:
            raise HTTPException(
                400, f"effective_status must be one of: {sorted(VALID_EFFECTIVE_STATUSES)}"
            )

        if document_id:
            document_id = sanitize_id(document_id)
        else:
            document_id = sanitize_id(os.path.splitext(original_filename)[0])
        if not document_id:
            document_id = f"doc_{uuid.uuid4().hex[:8]}"

        logger.info(f"📄 [{document_id}] Processing: {original_filename}")

        # ── Step 1: Validate size & save temp ──────────────────────
        content = await file.read()
        if len(content) == 0:
            raise HTTPException(400, "File is empty")
        if len(content) > config.MAX_FILE_SIZE:
            raise HTTPException(
                413,
                f"File exceeds MAX_FILE_SIZE ({config.MAX_FILE_SIZE // (1024 * 1024)} MB)",
            )

        safe_name = get_safe_temp_filename(original_filename)
        temp_file_path = os.path.join(tempfile.gettempdir(), safe_name)
        with open(temp_file_path, "wb") as f:
            f.write(content)
        logger.info(f"✅ [1/5] Saved temp ({len(content)} bytes)")

        # ── Step 2: Upload to MinIO ────────────────────────────────
        public_url = None
        url_stored = False
        if upload_to_minio:
            public_url = await run_in_threadpool(_upload_to_minio, content, document_id, file_ext)
            if public_url:
                url_stored = await run_in_threadpool(
                    _store_url_in_milvus, document_id, public_url, original_filename, file_ext
                )
                logger.info(f"✅ [2/5] MinIO URL stored: {url_stored}")
        else:
            logger.info("⏭️ [2/5] Skipping MinIO upload")

        # ── Step 3: Extract text (chạy trong threadpool không block loop) ─
        logger.info(f"🔍 [3/5] Extracting text ({file_ext})...")

        active_processor = doc_processor
        if correction_model and correction_model != config.CORRECTION_MODEL:
            valid_models = ["teacher", "student", "nano"]
            if correction_model not in valid_models:
                raise HTTPException(400, f"correction_model must be one of: {valid_models}")
            from paddle_ocr_processor import get_text_corrector

            # Tái sử dụng OCR engine singleton, chỉ hoán đổi corrector đã cache
            active_processor.paddle_processor._corrector = get_text_corrector(
                model_size=correction_model, enabled=config.ENABLE_SPELL_CORRECTION
            )
            active_processor.paddle_processor._pdf_proc.corrector = (
                active_processor.paddle_processor._corrector
            )
            active_processor.paddle_processor._pdf_proc.router.corrector = (
                active_processor.paddle_processor._corrector
            )

        try:
            markdown_content = await run_in_threadpool(
                _extract_file_to_markdown, active_processor, temp_file_path, file_ext
            )
        except ValueError as ve:
            raise HTTPException(422, str(ve))

        if not markdown_content or not markdown_content.strip():
            raise HTTPException(422, "Could not extract content from file")
        logger.info(f"✅ [3/5] Extracted {len(markdown_content)} chars")

        # ── Step 4: Metadata hiệu lực & Smart Chunking ──────────────
        auto_meta = extract_document_metadata(markdown_content, original_filename)
        merged_metadata = {
            "doc_number": (doc_number or auto_meta.get("doc_number") or "").strip(),
            "issued_date": (issued_date or auto_meta.get("issued_date") or "").strip(),
            "effective_date": (effective_date or auto_meta.get("effective_date") or "").strip(),
            "effective_status": status_clean,
            "replaces_doc_id": sanitize_id(replaces_doc_id) if replaces_doc_id else "",
        }

        logger.info(f"🧩 [4/5] Chunking (mode={chunk_mode}, meta={merged_metadata})...")
        chunk_records: List[ChunkRecord] = await run_in_threadpool(
            active_processor.parse_markdown_to_chunk_records,
            markdown_content,
            document_id,
            chunk_mode,
            merged_metadata,
        )
        if not chunk_records:
            raise HTTPException(422, "Could not parse markdown into chunks")
        logger.info(f"✅ [4/5] Created {len(chunk_records)} chunks")

        # ── Step 5: Embed & Insert ──────────────────────────────────
        logger.info(f"🔗 [5/5] Embedding {len(chunk_records)} chunks...")
        embed_ok, embed_fail = await run_in_threadpool(_embed_chunk_records, chunk_records)

        stored_count = await milvus_manager.insert_chunks(chunk_records)
        logger.info(f"✅ [5/5] Stored {stored_count}/{len(chunk_records)} vectors")

        # Tự động đánh dấu văn bản cũ hết hiệu lực nếu có replaces_doc_id
        replaced_result = None
        if merged_metadata["replaces_doc_id"]:
            try:
                replaced_result = await milvus_manager.update_document_status(
                    document_id=merged_metadata["replaces_doc_id"],
                    effective_status="expired",
                )
            except Exception as rep_err:
                logger.warning(f"⚠️ Could not mark replaced doc as expired: {rep_err}")

        chunk_previews = [_chunk_preview(r, r.chunk_index) for r in chunk_records]
        type_summary = dict(Counter(r.chunk_type for r in chunk_records))
        flag_summary = {
            "has_image": sum(r.has_image for r in chunk_records),
            "has_table": sum(r.has_table for r in chunk_records),
            "has_heading": sum(r.has_heading for r in chunk_records),
            "is_overlap": sum(r.is_overlap for r in chunk_records),
        }
        pages_detected = len(set(r.page_num for r in chunk_records if r.page_num > 0))

        return {
            "status": "success",
            "message": "Document processed successfully",
            "document_info": {
                "document_id": document_id,
                "original_filename": original_filename,
                "file_type": file_ext,
                "file_size_bytes": len(content),
                "public_url": public_url,
                "url_stored": url_stored,
                "lifecycle": merged_metadata,
                "replaced_document_update": replaced_result,
            },
            "processing_stats": {
                "ocr_engine": "PaddleOCR v3.7.0 (PP-OCRv5 + PP-StructureV3)",
                "correction_model": correction_model or config.CORRECTION_MODEL,
                "correct_digital_text": config.CORRECT_DIGITAL_TEXT,
                "markdown_length": len(markdown_content),
                "pages_detected": pages_detected,
                "total_chunks": len(chunk_records),
                "embed_success": embed_ok,
                "embed_failed": embed_fail,
                "stored_in_milvus": stored_count,
                "chunk_mode": chunk_mode,
                "chunk_type_summary": type_summary,
                "flag_summary": flag_summary,
            },
            "chunk_previews": chunk_previews,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Processing failed: {e}", exc_info=True)
        raise HTTPException(500, f"Processing error: {str(e)}")
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────
# Document Lifecycle Management
# ─────────────────────────────────────────────────────────────────────

@app.patch("/api/v1/document/status/{document_id}")
async def update_document_status(document_id: str, request: dict):
    """
    Cập nhật trạng thái hiệu lực văn bản:
      {
        "effective_status": "expired",  // active | expired | amended | draft
        "effective_date": "2026-01-01", // optional
        "replaces_doc_id": ""           // optional
      }
    """
    try:
        effective_status = (request.get("effective_status") or "").strip().lower()
        if effective_status not in VALID_EFFECTIVE_STATUSES:
            raise HTTPException(
                400,
                f"effective_status must be one of: {sorted(VALID_EFFECTIVE_STATUSES)}",
            )

        res = await milvus_manager.update_document_status(
            document_id=document_id.strip(),
            effective_status=effective_status,
            effective_date=request.get("effective_date"),
            replaces_doc_id=request.get("replaces_doc_id"),
        )
        return {"status": "success", **res}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Status update error: {str(e)}")


# ─────────────────────────────────────────────────────────────────────
# Vietnamese Text Correction endpoint (cached)
# ─────────────────────────────────────────────────────────────────────

@app.post("/api/v1/correct-text")
async def correct_vietnamese_text(request: dict):
    """Sửa chính tả tiếng Việt bằng ProtonX model (tái sử dụng instance đã cache)."""
    try:
        text = (request.get("text") or "").strip()
        model_size = request.get("model", config.CORRECTION_MODEL)

        if not text:
            raise HTTPException(400, "text is required")

        valid_models = ["teacher", "student", "nano"]
        if model_size not in valid_models:
            raise HTTPException(400, f"model must be one of: {valid_models}")

        from paddle_ocr_processor import get_text_corrector

        corrector = get_text_corrector(model_size=model_size, enabled=True)
        corrected = await run_in_threadpool(corrector.correct, text)

        return {
            "status": "success",
            "original": text,
            "corrected": corrected,
            "model": model_size,
            "changed": text != corrected,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Correction error: {str(e)}")


# ─────────────────────────────────────────────────────────────────────
# FAQ endpoints
# ─────────────────────────────────────────────────────────────────────

@app.post("/api/v1/faq/add")
async def add_faq(request: dict):
    try:
        question = (request.get("question") or "").strip()
        answer = (request.get("answer") or "").strip()
        faq_id = (request.get("faq_id") or "").strip()

        if not question:
            raise HTTPException(400, "Question is required")
        if not answer:
            raise HTTPException(400, "Answer is required")
        faq_id = sanitize_id(faq_id) if faq_id else f"faq_{uuid.uuid4().hex[:8]}"

        question_embedding = await run_in_threadpool(embedding_service.get_embedding, question)
        await milvus_manager.insert_faq(faq_id, question, answer, question_embedding)
        return {"status": "success", "faq_id": faq_id, "question": question}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Add FAQ error: {str(e)}")


@app.delete("/api/v1/faq/delete/{faq_id}")
async def delete_faq(faq_id: str):
    try:
        await milvus_manager.delete_faq(faq_id.strip())
        return {"status": "success", "faq_id": faq_id}
    except Exception as e:
        raise HTTPException(500, f"Delete FAQ error: {str(e)}")


# ─────────────────────────────────────────────────────────────────────
# Document management
# ─────────────────────────────────────────────────────────────────────

@app.delete("/api/v1/document/delete/{document_id}")
async def delete_document(document_id: str):
    try:
        clean_id = document_id.strip()
        chunks_deleted = await milvus_manager.delete_document(clean_id)
        url_deleted = await run_in_threadpool(_delete_url_from_milvus, clean_id)
        return {
            "status": "success" if chunks_deleted else "partial",
            "document_id": clean_id,
            "chunks_deleted": chunks_deleted,
            "url_deleted": url_deleted,
        }
    except Exception as e:
        raise HTTPException(500, f"Delete error: {str(e)}")


@app.get("/api/v1/document/url/{document_id}")
async def get_document_url(document_id: str):
    try:
        manager = _get_url_manager()
        info = manager.get_url(document_id.strip())
        if not info:
            raise HTTPException(404, f"No URL found for document_id: {document_id}")
        return {"status": "success", **info}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Get URL error: {str(e)}")


@app.post("/api/v1/document/upload-url")
async def upload_url_only(
    file: UploadFile = File(...),
    document_id: Optional[str] = Form(None),
):
    try:
        content = await file.read()
        if not content:
            raise HTTPException(400, "File is empty")

        original_filename = file.filename or "unknown"
        file_ext = os.path.splitext(original_filename)[1].lower()

        doc_id = (
            sanitize_id(document_id)
            if document_id
            else sanitize_id(os.path.splitext(original_filename)[0])
        )
        if not doc_id:
            doc_id = f"doc_{uuid.uuid4().hex[:8]}"

        public_url = await run_in_threadpool(_upload_to_minio, content, doc_id, file_ext)
        if not public_url:
            raise HTTPException(500, "MinIO upload failed")

        url_stored = await run_in_threadpool(
            _store_url_in_milvus, doc_id, public_url, original_filename, file_ext
        )

        return {
            "status": "success",
            "document_id": doc_id,
            "original_filename": original_filename,
            "file_type": file_ext,
            "file_size_bytes": len(content),
            "public_url": public_url,
            "url_stored_in_milvus": url_stored,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Upload error: {str(e)}")


# ─────────────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────────────

@app.get("/api/v1/health")
async def health_check():
    try:
        milvus_ok = await milvus_manager.health_check()
        embed_ok = embedding_service.is_ready()
        paddle_ok = doc_processor.paddle_processor is not None
        minio_ok = _get_minio_client() is not None
        correct_ok = (
            doc_processor.paddle_processor._corrector.enabled if paddle_ok else False
        )

        all_ok = all([milvus_ok, embed_ok, paddle_ok])
        return {
            "status": "healthy" if all_ok else "degraded",
            "service": "unified-document-api",
            "version": "6.1.0",
            "services": {
                "milvus": milvus_ok,
                "embedding_model": embed_ok,
                "paddle_ocr_v3": paddle_ok,
                "pp_structure_v3": paddle_ok,
                "protonx_correction": correct_ok,
                "minio": minio_ok,
            },
            "config": {
                "ocr_engine": "PaddleOCR v3.7.0 (PP-OCRv5)",
                "correction_model": config.CORRECTION_MODEL,
                "correct_digital_text": config.CORRECT_DIGITAL_TEXT,
                "ocr_lang": config.OCR_LANG,
                "use_gpu": config.USE_GPU,
                "lifecycle_fields_enabled": milvus_manager._has_lifecycle_fields(),
            },
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=config.DOC_API_PORT, log_level="info")
