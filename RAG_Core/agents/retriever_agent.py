# RAG_Core/agents/retriever_agent.py
"""
RetrieverAgent — Truy xuất chunks tài liệu bằng Hybrid Search (Vector + BM25 + RRF)
kèm bộ lọc văn bản hết hiệu lực.
"""

from typing import Dict, Any
import logging

from config.settings import settings
from tools.vector_search import search_documents

logger = logging.getLogger(__name__)


class RetrieverAgent:
    """Tìm chunk tài liệu liên quan từ collection document_chunks qua Hybrid Search."""

    def __init__(self):
        self.name = "RETRIEVER"
        self.tools = [search_documents]

    def process(
        self,
        question: str,
        contextualized_question: str = "",
        is_followup: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        try:
            if is_followup or contextualized_question:
                search_query = contextualized_question
                logger.info("🔍 Using CONTEXTUALIZED/REWRITTEN QUESTION for Hybrid Search")
            else:
                search_query = question
                logger.info("🔍 Using ORIGINAL QUESTION for Hybrid Search")

            logger.info(f"📚 Hybrid searching chunks with query: {search_query[:100]}...")
            search_results = search_documents.invoke({"query": search_query})

            if not search_results or (
                isinstance(search_results[0], dict) and "error" in search_results[0]
            ):
                logger.warning("Hybrid/Vector search failed or returned error")
                return {"status": "ERROR", "documents": [], "next_agent": "NOT_ENOUGH_INFO"}

            # Giữ lại cả chunk vượt ngưỡng vector similarity LẪN chunk trúng từ khóa BM25 / mã hiệu văn bản
            relevant_docs = [
                doc
                for doc in search_results
                if doc.get("similarity_score", 0) > settings.SIMILARITY_THRESHOLD
                or doc.get("bm25_score", 0) > 0
                or doc.get("exact_code_matches", 0) > 0
            ]

            if not relevant_docs:
                logger.info(
                    f"No chunks above threshold {settings.SIMILARITY_THRESHOLD}, "
                    f"returning all {len(search_results)} for grader"
                )
                return {
                    "status": "NOT_FOUND",
                    "documents": search_results,
                    "search_query_used": search_query,
                    "next_agent": "GRADER",
                }

            logger.info(f"✅ Found {len(relevant_docs)} relevant chunks")
            return {
                "status": "SUCCESS",
                "documents": relevant_docs,
                "search_query_used": search_query,
                "next_agent": "GRADER",
            }

        except Exception as e:
            logger.error(f"❌ Retriever error: {e}", exc_info=True)
            return {"status": "ERROR", "documents": [], "next_agent": "REPORTER"}
