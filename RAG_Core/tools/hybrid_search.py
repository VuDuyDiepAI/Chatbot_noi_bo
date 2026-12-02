# RAG_Core/tools/hybrid_search.py
"""
Hybrid Search Engine (Dense Vector + BM25 Keyword + Exact Legal-Code Boost + Weighted RRF)
==========================================================================================
Giải quyết điểm yếu lớn nhất của Vector Search thuần trong nghiệp vụ ngân hàng:
  - Khớp chính xác số hiệu văn bản (vd: 01/2024/TT-NHNN, 78/2002/NĐ-CP, QĐ 123)
  - Khớp chính xác Điều / Khoản / Phụ lục / mã màn hình CoreBank
  - Kết hợp ngữ nghĩa (Vietnamese-SBERT) + từ khóa (BM25Okapi) bằng Weighted RRF
"""

import logging
import math
import threading
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from utils.text_utils import (
    extract_legal_codes,
    strip_accents,
    tokenize_vietnamese,
)

logger = logging.getLogger(__name__)


def _chunk_dedup_key(doc: Dict[str, Any]) -> str:
    chunk_id = doc.get("chunk_id") or doc.get("id")
    if chunk_id:
        return str(chunk_id)
    doc_id = str(doc.get("document_id", ""))
    page = str(doc.get("page_num", 0))
    snippet = (doc.get("content") or doc.get("content_with_ctx") or "")[:120]
    return f"{doc_id}::{page}::{snippet}"


def _doc_searchable_text(doc: Dict[str, Any]) -> str:
    parts = [
        doc.get("doc_number") or "",
        doc.get("document_id") or "",
        doc.get("section_path") or "",
        doc.get("content_with_ctx") or doc.get("content") or doc.get("description") or "",
    ]
    return " ".join(p for p in parts if p)


class BM25Index:
    """
    Pure-Python BM25Okapi index tối ưu cho tài liệu ngân hàng tiếng Việt.
    Không phụ thuộc thư viện ngoài, có cơ chế TTL refresh từ Milvus.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._lock = threading.Lock()
        self._docs: List[Dict[str, Any]] = []
        self._doc_lens: List[int] = []
        self._avgdl: float = 0.0
        self._idf: Dict[str, float] = {}
        self._postings: Dict[str, List[Tuple[int, int]]] = {}
        self._built_at: float = 0.0
        self._include_expired: bool = False

    @property
    def size(self) -> int:
        return len(self._docs)

    def build(self, documents: List[Dict[str, Any]], include_expired: bool = False) -> None:
        """Xây dựng inverted index và bảng IDF từ danh sách chunks."""
        with self._lock:
            self._docs = list(documents)
            n = len(self._docs)
            self._doc_lens = []
            postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
            df: Dict[str, int] = defaultdict(int)

            for idx, doc in enumerate(self._docs):
                tokens = tokenize_vietnamese(_doc_searchable_text(doc))
                self._doc_lens.append(len(tokens))
                tf_counts = Counter(tokens)
                for term, tf in tf_counts.items():
                    postings[term].append((idx, tf))
                    df[term] += 1

            self._avgdl = (sum(self._doc_lens) / n) if n > 0 else 0.0
            self._idf = {
                term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
                for term, freq in df.items()
            }
            self._postings = dict(postings)
            self._built_at = time.time()
            self._include_expired = include_expired

    def invalidate(self) -> None:
        with self._lock:
            self._built_at = 0.0

    def needs_refresh(self, ttl_seconds: int, include_expired: bool) -> bool:
        if self._built_at == 0.0:
            return True
        if include_expired != self._include_expired:
            return True
        return (time.time() - self._built_at) > ttl_seconds

    def search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        """Tìm kiếm BM25 trả về top_k chunks có điểm bm25_score > 0."""
        with self._lock:
            if not self._docs or self._avgdl <= 0:
                return []

            query_tokens = tokenize_vietnamese(query)
            if not query_tokens:
                return []

            scores: Dict[int, float] = defaultdict(float)
            for term in set(query_tokens):
                idf = self._idf.get(term)
                if idf is None:
                    continue
                for doc_idx, tf in self._postings.get(term, ()):
                    dl = self._doc_lens[doc_idx]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                    scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom

            if not scores:
                return []

            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            results: List[Dict[str, Any]] = []
            for doc_idx, score in ranked:
                doc_copy = dict(self._docs[doc_idx])
                doc_copy["bm25_score"] = round(float(score), 5)
                results.append(doc_copy)
            return results


def _count_exact_code_matches(doc: Dict[str, Any], legal_codes: List[str]) -> int:
    if not legal_codes:
        return 0
    haystack_raw = _doc_searchable_text(doc).lower()
    haystack_ascii = strip_accents(haystack_raw)
    matched = 0
    for code in legal_codes:
        code_ascii = strip_accents(code)
        if code in haystack_raw or (code_ascii and code_ascii in haystack_ascii):
            matched += 1
    return matched


def fuse_hybrid_results(
    vector_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    query: str,
    top_k: int = 20,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
    rrf_k: int = 60,
    exact_code_boost: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Hợp nhất kết quả Dense Vector + BM25 bằng Weighted Reciprocal Rank Fusion (RRF),
    kèm thưởng điểm khi khớp chính xác số hiệu văn bản / Điều / Khoản.
    """
    legal_codes = extract_legal_codes(query)
    merged: Dict[str, Dict[str, Any]] = {}
    rrf_scores: Dict[str, float] = defaultdict(float)
    sources: Dict[str, set] = defaultdict(set)

    for rank, doc in enumerate(vector_results, start=1):
        key = _chunk_dedup_key(doc)
        if key not in merged:
            merged[key] = dict(doc)
        else:
            # Giữ similarity_score từ vector search
            merged[key]["similarity_score"] = max(
                float(merged[key].get("similarity_score", 0.0)),
                float(doc.get("similarity_score", 0.0)),
            )
        rrf_scores[key] += vector_weight / (rrf_k + rank)
        sources[key].add("vector")

    for rank, doc in enumerate(bm25_results, start=1):
        key = _chunk_dedup_key(doc)
        if key not in merged:
            merged[key] = dict(doc)
        merged[key]["bm25_score"] = float(doc.get("bm25_score", 0.0))
        rrf_scores[key] += bm25_weight / (rrf_k + rank)
        sources[key].add("bm25")

    # Chuẩn hóa điểm RRF về thang dễ đọc và cộng thưởng exact legal-code match
    max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0
    final_docs: List[Dict[str, Any]] = []
    for key, doc in merged.items():
        norm_rrf = rrf_scores[key] / max_rrf if max_rrf > 0 else 0.0
        exact_hits = _count_exact_code_matches(doc, legal_codes)
        bonus = (exact_code_boost * (exact_hits / len(legal_codes))) if legal_codes else 0.0

        src_set = sources[key]
        if len(src_set) == 2:
            src_label = "hybrid"
        else:
            src_label = next(iter(src_set))

        doc["hybrid_score"] = round(norm_rrf + bonus, 5)
        doc["exact_code_matches"] = exact_hits
        doc["retrieval_source"] = src_label
        final_docs.append(doc)

    final_docs.sort(key=lambda d: d.get("hybrid_score", 0.0), reverse=True)
    return final_docs[:top_k]


class HybridSearcher:
    """Quản lý BM25Index + hợp nhất với Vector Search."""

    def __init__(self):
        self.bm25_index = BM25Index()

    def search(
        self,
        query: str,
        vector_results: List[Dict[str, Any]],
        corpus_loader: Optional[Callable[[bool], List[Dict[str, Any]]]] = None,
        top_k: int = 20,
        include_expired: bool = False,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        rrf_k: int = 60,
        exact_code_boost: float = 0.25,
        refresh_ttl: int = 300,
    ) -> List[Dict[str, Any]]:
        if corpus_loader and self.bm25_index.needs_refresh(refresh_ttl, include_expired):
            try:
                corpus = corpus_loader(include_expired)
                if corpus:
                    self.bm25_index.build(corpus, include_expired=include_expired)
            except Exception as e:
                logger.warning(f"⚠️ BM25 corpus refresh skipped: {e}")

        bm25_results = self.bm25_index.search(query, top_k=top_k) if self.bm25_index.size > 0 else []

        # Nếu corpus chưa load được nhưng có vector_results, vẫn chấm điểm exact legal-code trên tập ứng viên
        fused = fuse_hybrid_results(
            vector_results=vector_results,
            bm25_results=bm25_results,
            query=query,
            top_k=top_k,
            vector_weight=vector_weight,
            bm25_weight=bm25_weight,
            rrf_k=rrf_k,
            exact_code_boost=exact_code_boost,
        )
        logger.info(
            f"🔀 Hybrid Search: vector={len(vector_results)}, bm25={len(bm25_results)} "
            f"-> fused={len(fused)} chunks (codes={extract_legal_codes(query)})"
        )
        return fused

    def invalidate(self) -> None:
        self.bm25_index.invalidate()


hybrid_searcher = HybridSearcher()
