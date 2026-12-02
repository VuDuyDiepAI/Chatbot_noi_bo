# Embedding_vectorDB/config.py
import os


class Config:
    # ===== Milvus =====
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT: int = int(os.getenv("MILVUS_PORT", "19530"))
    MILVUS_COLLECTION: str = os.getenv("MILVUS_COLLECTION", "document_chunks")
    FAQ_COLLECTION: str = os.getenv("FAQ_COLLECTION", "faq_embeddings")
    DOCUMENT_URLS_COLLECTION: str = os.getenv("DOCUMENT_URLS_COLLECTION", "document_urls")

    # ===== MinIO =====
    MINIO_INTERNAL_ENDPOINT: str = os.getenv("MINIO_INTERNAL_ENDPOINT", "localhost:9000")
    MINIO_PUBLIC_ENDPOINT: str = os.getenv("MINIO_PUBLIC_ENDPOINT", "localhost:19100")
    MINIO_ACCESS_KEY: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    MINIO_SECRET_KEY: str = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    MINIO_BUCKET: str = os.getenv("MINIO_BUCKET", "public-documents")
    MINIO_SECURE: bool = os.getenv("MINIO_SECURE", "false").lower() == "true"

    # ===== API Port =====
    DOC_API_PORT: int = int(os.getenv("DOC_API_PORT", "8022"))

    # ===== Embedding =====
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "keepitreal/vietnamese-sbert")
    EMBEDDING_DIMENSION: int = int(
        os.getenv("EMBEDDING_DIM", os.getenv("EMBEDDING_DIMENSION", "768"))
    )

    # ===== Document Processing =====
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE", "100")) * 1024 * 1024  # 100MB

    # ===== PaddleOCR v3.7.0 Settings =====
    USE_GPU: bool = os.getenv("USE_GPU", "true").lower() == "true"
    OCR_LANG: str = os.getenv("OCR_LANG", "vi")
    IMAGE_SCALE: float = float(os.getenv("IMAGE_SCALE", "1.5"))
    ENABLE_PP_STRUCTURE: bool = os.getenv("ENABLE_PP_STRUCTURE", "true").lower() == "true"

    # ===== ProtonX Vietnamese Text Correction =====
    ENABLE_SPELL_CORRECTION: bool = os.getenv("ENABLE_SPELL_CORRECTION", "true").lower() == "true"
    # Chỉ chạy ProtonX cho text xuất phát từ OCR (scan/ảnh).
    # Đặt false cho text gốc (PDF digital / DOCX) giúp tăng tốc 10-50x và tránh timeout 300s.
    CORRECT_DIGITAL_TEXT: bool = os.getenv("CORRECT_DIGITAL_TEXT", "false").lower() == "true"

    # ProtonX correction model size:
    #   "teacher"  -> protonx-models/protonx-legal-tc          (904MB, ROUGE-L 98.44)
    #   "student"  -> protonx-models/distilled-protonx-legal-tc (507MB, ROUGE-L 97.64)
    #   "nano"     -> protonx-models/nano-protonx-legal-tc      (smallest, fastest)
    CORRECTION_MODEL: str = os.getenv("CORRECTION_MODEL", "student")

    # ===== Table Processing =====
    ENABLE_TABLE_NORMALIZATION: bool = os.getenv("ENABLE_TABLE_NORMALIZATION", "true").lower() == "true"

    # ===== Legacy OCR Fallback =====
    USE_LEGACY_OCR_FALLBACK: bool = os.getenv("USE_LEGACY_OCR_FALLBACK", "false").lower() == "true"
    TESSDATA_PREFIX: str = os.getenv(
        "TESSDATA_PREFIX", "/usr/share/tesseract-ocr/4.00/tessdata"
    )
    OCR_LANGUAGES: str = os.getenv("OCR_LANGUAGES", "vi,en")

    @property
    def ocr_lang_list(self) -> list:
        return [lang.strip() for lang in self.OCR_LANGUAGES.split(",")]


config = Config()
