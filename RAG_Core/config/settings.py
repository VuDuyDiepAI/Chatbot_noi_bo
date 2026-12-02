# RAG_Core/config/settings.py

import os
from pathlib import Path
from typing import Dict, Optional


def _load_dotenv_values() -> Dict[str, str]:
    """Read key=value pairs from project root .env and RAG_Core/.env (if present)."""
    values: Dict[str, str] = {}
    here = Path(__file__).resolve().parent
    candidates = [here.parent.parent / ".env", here.parent / ".env", Path.cwd() / ".env"]
    for env_path in candidates:
        if not env_path.is_file():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k:
                    values[k] = v
        except Exception:
            continue
    return values


try:
    from pydantic_settings import BaseSettings
    V2 = True
except Exception:
    try:
        from pydantic import BaseSettings
        V2 = False
    except Exception:
        from pydantic import BaseModel

        class BaseSettings(BaseModel):  # type: ignore[no-redef]
            """Lightweight fallback when pydantic-settings is not installed."""

            def __init__(self, **data):
                dotenv_vals = _load_dotenv_values()
                merged = {}
                for field_name in self.__class__.model_fields:
                    if field_name in data:
                        merged[field_name] = data[field_name]
                    elif field_name in os.environ:
                        merged[field_name] = os.environ[field_name]
                    elif field_name in dotenv_vals and dotenv_vals[field_name] != "":
                        merged[field_name] = dotenv_vals[field_name]
                super().__init__(**merged)

        V2 = True


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env."""

    # ===== Milvus =====
    MILVUS_HOST: str = "milvus"
    MILVUS_PORT: str = "19530"
    DOCUMENT_COLLECTION: str = "document_chunks"
    FAQ_COLLECTION: str = "faq_embeddings"
    DOCUMENT_URLS_COLLECTION: str = "document_urls"

    DOCUMENT_VECTOR_FIELD: str = "content_vector"
    FAQ_VECTOR_FIELD: str = "question_vector"

    # ===== Ollama / LLM =====
    OLLAMA_URL: str = "http://host.docker.internal:11434"
    LLM_MODEL: str = "gpt-oss:20b"
    OLLAMA_BASE_URL: Optional[str] = None

    # ===== Embedding =====
    EMBEDDING_MODEL: str = "keepitreal/vietnamese-sbert"
    EMBEDDING_DIM: int = 768

    # ===== Local Cross-Encoder Reranker (sigmoid normalized [0, 1]) =====
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_USE_FP16: bool = True
    RERANKER_MAX_LENGTH: int = 1024
    RERANKER_DEVICE: str = "cuda:0"
    RERANKER_BATCH_SIZE: int = 32

    # ===== Search / Hybrid RAG =====
    SIMILARITY_THRESHOLD: float = 0.2
    TOP_K: int = 20
    HYBRID_SEARCH_ENABLED: bool = True
    HYBRID_VECTOR_WEIGHT: float = 0.6
    HYBRID_BM25_WEIGHT: float = 0.4
    HYBRID_EXACT_CODE_BOOST: float = 0.25
    HYBRID_RRF_K: int = 60
    HYBRID_CORPUS_REFRESH_SECONDS: int = 300
    HYBRID_CORPUS_MAX_DOCS: int = 50000

    # ===== Document Lifecycle Filter =====
    FILTER_EXPIRED_DOCS: bool = True

    # ===== Corrective RAG (Query Rewrite Loop) =====
    MAX_REWRITE_ATTEMPTS: int = 1

    # ===== FAQ Settings (sigmoid [0, 1] scale) =====
    FAQ_VECTOR_THRESHOLD: float = 0.5
    FAQ_TOP_K: int = 10
    FAQ_RERANK_THRESHOLD: float = 0.6

    # ===== Document Grader Settings (sigmoid [0, 1] scale) =====
    DOCUMENT_RERANK_THRESHOLD: float = 0.65

    # ===== Document URL Settings =====
    MINIO_INTERNAL_URL: str = "http://localhost:19100"
    MINIO_PUBLIC_ENDPOINT: Optional[str] = None
    NGROK_PUBLIC_URL: Optional[str] = None
    ENABLE_URL_REPLACEMENT: bool = False
    MAX_REFERENCE_URLS: int = 5

    # ===== Contact & Identity =====
    SUPPORT_PHONE: str = "1900 545 426"
    BANK_FULL_NAME: str = "Ngân hàng TMCP Quân đội (MB Bank)"
    ASSISTANT_NAME: str = "Trợ lý AI nội bộ MB Bank"

    # ===== API Port =====
    RAG_API_PORT: int = 8522
    DOC_API_PORT: Optional[int] = None

    if V2:
        model_config = {"env_file": ".env", "extra": "ignore"}
    else:
        class Config:
            env_file = ".env"
            extra = "ignore"

    def get_public_url(self, internal_url: str) -> str:
        """Rewrite internal MinIO URL prefix to public URL when configured."""
        if not internal_url or not self.NGROK_PUBLIC_URL:
            return internal_url
        if not self.ENABLE_URL_REPLACEMENT:
            return internal_url

        target = self.NGROK_PUBLIC_URL.rstrip("/")
        candidates = [self.MINIO_INTERNAL_URL.rstrip("/")]
        if self.MINIO_PUBLIC_ENDPOINT:
            ep = self.MINIO_PUBLIC_ENDPOINT.rstrip("/")
            if not ep.startswith(("http://", "https://")):
                candidates.extend([f"http://{ep}", f"https://{ep}"])
            else:
                candidates.append(ep)
        # Fallback for legacy localhost:9000 URLs
        candidates.append("http://localhost:9000")

        for prefix in candidates:
            if prefix and internal_url.startswith(prefix):
                return internal_url.replace(prefix, target, 1)
        return internal_url


settings = Settings()
