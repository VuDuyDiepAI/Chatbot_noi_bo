# RAG_Core/services/__init__.py

try:
    from .document_url_service import document_url_service
except Exception:
    document_url_service = None

__all__ = ["document_url_service"]
