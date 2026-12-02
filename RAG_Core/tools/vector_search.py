# RAG_Core/tools/vector_search.py
"""
vector_search.py — v5
- Hybrid Search: Dense Vector (Vietnamese-SBERT) + BM25 Keyword + Weighted RRF + Exact Legal-Code Boost
- Tự động lọc văn bản hết hiệu lực (effective_status != "expired") trừ khi người dùng hỏi về văn bản cũ
- Local cross-encoder reranker BAAI/bge-reranker-v2-m3 (chuẩn hóa sigmoid [0, 1])
"""

import logging
from typing import Any, Dict, List
import numpy as np
from langchain_core.tools import tool

from config.settings import settings
from database.milvus_client import milvus_client
from models.embedding_model import embedding_model
from models.reranker_model import reranker_model
from tools.hybrid_search import hybrid_searcher
from utils.text_utils import query_requests_expired_docs

logger = logging.getLogger(__name__)


def _doc_to_text(doc: Dict[str, Any]) -> str:
    """Ưu tiên content_with_ctx (có context header), kèm số hiệu văn bản nếu có."""
    body = (
        doc.get("content_with_ctx")
        or doc.get("content")
        or doc.get("description", "")
        or ""
    )
    doc_num = doc.get("doc_number")
    if doc_num and doc_num not in body:
        return f"Số hiệu văn bản: {doc_num}\n{body}"
    return body


def _faq_to_text(faq: Dict[str, Any]) -> str:
    question = faq.get("question", "").strip()
    answer = faq.get("answer", "").strip()
    return f"Câu hỏi: {question}\nTrả lời: {answer}"


# ============================================================================
# FAQ RERANKING
# ============================================================================

@tool
def rerank_faq(query: str, faq_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rerank FAQ bằng local cross-encoder BAAI/bge-reranker-v2-m3 (sigmoid [0, 1])."""
    if not faq_results:
        return []

    if not reranker_model.available:
        logger.warning("Reranker not available, returning FAQs sorted by similarity_score")
        return sorted(faq_results, key=lambda x: x.get("similarity_score", 0), reverse=True)

    try:
        documents = [_faq_to_text(faq) for faq in faq_results]
        indexed_scores = reranker_model.rerank_with_index(
            query=query,
            documents=documents,
            max_length=settings.RERANKER_MAX_LENGTH,
        )

        reranked = []
        for orig_idx, score in indexed_scores:
            faq_copy = faq_results[orig_idx].copy()
            faq_copy["rerank_score"] = round(float(score), 5)
            faq_copy["rerank_source"] = "bge-reranker-v2-m3"
            reranked.append(faq_copy)

        logger.info(
            f"✅ Reranked {len(reranked)} FAQs. "
            f"Best score: {reranked[0].get('rerank_score', 0):.4f}"
        )
        return reranked

    except Exception as e:
        logger.error(f"❌ Error in FAQ reranking: {e}", exc_info=True)
        return sorted(faq_results, key=lambda x: x.get("similarity_score", 0), reverse=True)


# ============================================================================
# DOCUMENT RERANKING
# ============================================================================

@tool
def rerank_documents(query: str, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rerank document chunks bằng local cross-encoder BAAI/bge-reranker-v2-m3 (sigmoid [0, 1])."""
    if not documents:
        return []

    if not reranker_model.available:
        logger.warning("Reranker not available, returning documents as-is")
        return documents

    try:
        doc_texts = [_doc_to_text(doc) for doc in documents]
        if not any(doc_texts):
            logger.warning("No valid document texts found for reranking")
            return documents

        logger.info(f"🔄 Reranking {len(doc_texts)} chunks với bge-reranker-v2-m3")
        indexed_scores = reranker_model.rerank_with_index(
            query=query,
            documents=doc_texts,
            max_length=settings.RERANKER_MAX_LENGTH,
        )

        reranked = []
        for orig_idx, score in indexed_scores:
            doc_copy = documents[orig_idx].copy()
            doc_copy["rerank_score"] = round(float(score), 5)
            doc_copy["rerank_source"] = "bge-reranker-v2-m3"
            reranked.append(doc_copy)

        logger.info(
            f"✅ Reranked {len(reranked)} chunks. "
            f"Best score: {reranked[0].get('rerank_score', 0):.4f}"
        )
        return reranked

    except Exception as e:
        logger.error(f"❌ Error in document reranking: {e}", exc_info=True)
        return documents


# ============================================================================
# HYBRID + VECTOR SEARCH
# ============================================================================

def pad_vector_to_dimension(vector: np.ndarray, target_dim: int) -> np.ndarray:
    current_dim = vector.shape[0] if vector.ndim == 1 else vector.shape[1]
    if current_dim >= target_dim:
        return vector[:target_dim] if vector.ndim == 1 else vector[:, :target_dim]
    if vector.ndim == 1:
        padding = np.zeros(target_dim - current_dim, dtype=vector.dtype)
        return np.concatenate([vector, padding])
    padding = np.zeros((vector.shape[0], target_dim - current_dim), dtype=vector.dtype)
    return np.concatenate([vector, padding], axis=1)


def safe_encode_and_fix_dimension(
    query: str, target_collection: str, target_field: str
) -> np.ndarray:
    query_vector = embedding_model.encode_single(query)
    expected_dim = milvus_client._get_collection_dimension(target_collection, target_field)
    if expected_dim > 0 and query_vector.shape[0] != expected_dim:
        logger.warning(
            f"Dimension mismatch. Expected: {expected_dim}, "
            f"Got: {query_vector.shape[0]}. Auto-fixing..."
        )
        query_vector = pad_vector_to_dimension(query_vector, expected_dim)
    return query_vector


@tool
def search_documents(query: str, include_expired: bool = False) -> List[Dict[str, Any]]:
    """
    Tìm kiếm chunk tài liệu bằng Hybrid Search (Dense Vector + BM25 + RRF)
    với bộ lọc tự động loại bỏ văn bản hết hiệu lực (trừ khi người dùng yêu cầu).
    """
    try:
        effective_include_expired = include_expired or query_requests_expired_docs(query)

        query_vector = safe_encode_and_fix_dimension(
            query, settings.DOCUMENT_COLLECTION, milvus_client.DOC_VECTOR_FIELD
        )
        vector_results = milvus_client.search_documents(
            query_vector=query_vector,
            top_k=settings.TOP_K,
            include_expired=effective_include_expired,
        )

        if not settings.HYBRID_SEARCH_ENABLED:
            return vector_results

        return hybrid_searcher.search(
            query=query,
            vector_results=vector_results,
            corpus_loader=lambda inc_exp: milvus_client.fetch_all_chunks(include_expired=inc_exp),
            top_k=settings.TOP_K,
            include_expired=effective_include_expired,
            vector_weight=settings.HYBRID_VECTOR_WEIGHT,
            bm25_weight=settings.HYBRID_BM25_WEIGHT,
            rrf_k=settings.HYBRID_RRF_K,
            exact_code_boost=settings.HYBRID_EXACT_CODE_BOOST,
            refresh_ttl=settings.HYBRID_CORPUS_REFRESH_SECONDS,
        )
    except Exception as e:
        logger.error(f"Error in search_documents: {e}")
        return [{"error": f"Lỗi tìm kiếm tài liệu: {e}"}]


@tool
def search_faq(query: str, top_k: int = None) -> List[Dict[str, Any]]:
    """Tìm kiếm FAQ với top_k cao hơn để reranking có nhiều lựa chọn."""
    try:
        if top_k is None:
            top_k = getattr(settings, "FAQ_TOP_K", 10)

        query_vector = safe_encode_and_fix_dimension(
            query, settings.FAQ_COLLECTION, milvus_client.FAQ_VECTOR_FIELD
        )
        results = milvus_client.search_faq(query_vector, top_k)
        logger.info(f"Retrieved {len(results)} FAQ candidates for reranking")
        return results
    except Exception as e:
        logger.error(f"Error in search_faq: {e}")
        return [{"error": f"Lỗi tìm kiếm FAQ: {e}"}]


@tool
def check_database_connection() -> Dict[str, Any]:
    """Kiểm tra kết nối cơ sở dữ liệu, chỉ mục Hybrid Search và trạng thái reranker."""
    try:
        is_connected = milvus_client.check_connection()
        result: Dict[str, Any] = {
            "connected": is_connected,
            "message": "Kết nối bình thường" if is_connected else "Mất kết nối cơ sở dữ liệu",
        }

        if is_connected:
            try:
                test_vector = embedding_model.encode_single("test")
                embedding_dim = test_vector.shape[0]
                doc_dim = milvus_client._get_collection_dimension(
                    settings.DOCUMENT_COLLECTION, milvus_client.DOC_VECTOR_FIELD
                )
                faq_dim = milvus_client._get_collection_dimension(
                    settings.FAQ_COLLECTION, milvus_client.FAQ_VECTOR_FIELD
                )

                result["dimension_info"] = {
                    "embedding_model_dimension": embedding_dim,
                    "document_collection_dimension": doc_dim,
                    "faq_collection_dimension": faq_dim,
                    "dimension_match": {
                        "documents": embedding_dim == doc_dim,
                        "faq": embedding_dim == faq_dim,
                    },
                }
            except Exception as dim_error:
                result["dimension_check_error"] = str(dim_error)

        result["hybrid_search"] = {
            "enabled": settings.HYBRID_SEARCH_ENABLED,
            "bm25_indexed_chunks": hybrid_searcher.bm25_index.size,
            "filter_expired_docs": settings.FILTER_EXPIRED_DOCS,
            "lifecycle_metadata_available": milvus_client.has_lifecycle_metadata(),
        }
        result["local_reranker"] = {
            "available": reranker_model.available,
            "model": settings.RERANKER_MODEL,
            "fp16": settings.RERANKER_USE_FP16,
            "max_length": settings.RERANKER_MAX_LENGTH,
        }
        return result

    except Exception as e:
        return {"connected": False, "message": f"Lỗi kiểm tra kết nối: {e}"}
