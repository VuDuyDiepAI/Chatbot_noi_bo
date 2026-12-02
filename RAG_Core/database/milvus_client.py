# RAG_Core/database/milvus_client.py
"""
MilvusClient v4 — tương thích schema `document_chunks` có metadata hiệu lực văn bản
và hỗ trợ xuất corpus cho Hybrid Search (BM25 + Vector).
"""

from pymilvus import connections, Collection, utility, db
from typing import List, Dict, Any, Optional
import numpy as np
from config.settings import settings
import logging
import time

logger = logging.getLogger(__name__)


class MilvusClient:

    DOC_VECTOR_FIELD = settings.DOCUMENT_VECTOR_FIELD      # "content_vector"
    BASE_DOC_OUTPUT_FIELDS = [
        "id", "document_id", "content", "content_with_ctx", "section_path",
        "context_header", "chunk_type", "page_num",
        "has_table", "has_image", "has_heading",
    ]
    LIFECYCLE_FIELDS = [
        "doc_number", "issued_date", "effective_date",
        "effective_status", "replaces_doc_id",
    ]

    FAQ_VECTOR_FIELD = settings.FAQ_VECTOR_FIELD           # "question_vector"
    FAQ_OUTPUT_FIELDS = ["faq_id", "question", "answer"]

    def __init__(self):
        self.connected = False
        self.collections_cache: Dict[str, Collection] = {}
        self._schema_fields_cache: Dict[str, set] = {}
        self._connect()

    def _connect(self):
        max_retries = 3
        for attempt in range(max_retries):
            try:
                try:
                    connections.disconnect("default")
                except Exception:
                    pass

                connections.connect(
                    alias="default",
                    host=settings.MILVUS_HOST,
                    port=settings.MILVUS_PORT,
                    timeout=10,
                )
                logger.info(f"✅ Connected to Milvus: {settings.MILVUS_HOST}:{settings.MILVUS_PORT}")

                try:
                    db.using_database("default")
                except Exception as db_err:
                    logger.warning(f"Could not switch database: {db_err}")

                self.connected = True

                try:
                    self._load_collections()
                except Exception as load_err:
                    logger.warning(f"Collection loading failed (non-fatal): {load_err}")

                return

            except Exception as e:
                logger.warning(f"Connection attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    logger.error(f"Failed to connect to Milvus after {max_retries} attempts")
                    self.connected = False

    def _load_collections(self):
        try:
            available_collections = utility.list_collections()
            logger.info(f"📚 Available collections: {available_collections}")

            for col_name in (settings.DOCUMENT_COLLECTION, settings.FAQ_COLLECTION):
                if col_name in available_collections:
                    try:
                        collection = Collection(col_name)
                        collection.load()
                        self.collections_cache[col_name] = collection
                        self._schema_fields_cache[col_name] = {
                            f.name for f in collection.schema.fields
                        }
                        logger.info(f"✅ Loaded: {col_name} ({collection.num_entities} entities)")
                    except Exception as e:
                        logger.warning(f"Could not load {col_name}: {e}")

        except Exception as e:
            logger.error(f"Error loading collections: {e}")

    def check_connection(self) -> bool:
        if not self.connected:
            return False
        try:
            utility.list_collections(timeout=2)
            return True
        except Exception:
            logger.warning("Connection lost, reconnecting...")
            self._connect()
            return self.connected

    def _get_collection(self, collection_name: str) -> Collection:
        if collection_name in self.collections_cache:
            collection = self.collections_cache[collection_name]
            try:
                _ = collection.num_entities
                return collection
            except Exception:
                logger.warning(f"Cached collection {collection_name} is stale, reloading...")
                del self.collections_cache[collection_name]
                self._schema_fields_cache.pop(collection_name, None)

        if not utility.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")

        collection = Collection(collection_name)
        collection.load()
        self.collections_cache[collection_name] = collection
        self._schema_fields_cache[collection_name] = {
            f.name for f in collection.schema.fields
        }
        logger.info(f"✅ Loaded collection: {collection_name}")
        return collection

    def _get_doc_output_fields(self, collection: Collection) -> List[str]:
        """Tự động chọn output_fields khớp với schema thực tế (tương thích schema cũ & mới)."""
        available = self._schema_fields_cache.get(collection.name)
        if not available:
            available = {f.name for f in collection.schema.fields}
            self._schema_fields_cache[collection.name] = available
        wanted = self.BASE_DOC_OUTPUT_FIELDS + self.LIFECYCLE_FIELDS
        return [f for f in wanted if f in available]

    def has_lifecycle_metadata(self) -> bool:
        try:
            col = self._get_collection(settings.DOCUMENT_COLLECTION)
            fields = self._schema_fields_cache.get(col.name, set())
            return "effective_status" in fields
        except Exception:
            return False

    def _get_collection_dimension(self, collection_name: str, vector_field: str) -> int:
        try:
            collection = self._get_collection(collection_name)
            for field in collection.schema.fields:
                if field.name == vector_field:
                    return field.params.get("dim", 0)
            logger.warning(f"Vector field {vector_field} not found in {collection_name}")
            return 0
        except Exception as e:
            logger.error(f"Error getting dimension: {e}")
            return 0

    def _validate_vector_dimension(
        self,
        vector: np.ndarray,
        collection_name: str,
        vector_field: str,
        auto_fix: bool = True,
    ) -> np.ndarray:
        expected_dim = self._get_collection_dimension(collection_name, vector_field)
        actual_dim = vector.shape[0] if vector.ndim == 1 else vector.shape[1]

        if expected_dim == 0 or actual_dim == expected_dim:
            return vector
        if auto_fix:
            logger.warning(
                f"Dimension mismatch: expected {expected_dim}, got {actual_dim}. Auto-fixing..."
            )
            return self._adjust_vector_dimension(vector, expected_dim)
        raise ValueError(f"Dimension mismatch: expected {expected_dim}, got {actual_dim}")

    def _adjust_vector_dimension(self, vector: np.ndarray, target_dim: int) -> np.ndarray:
        if vector.ndim > 1:
            current_dim = vector.shape[1]
            if current_dim < target_dim:
                padding = np.zeros((vector.shape[0], target_dim - current_dim), dtype=vector.dtype)
                return np.concatenate([vector, padding], axis=1)
            return vector[:, :target_dim]
        current_dim = vector.shape[0]
        if current_dim < target_dim:
            padding = np.zeros(target_dim - current_dim, dtype=vector.dtype)
            return np.concatenate([vector, padding])
        return vector[:target_dim]

    @staticmethod
    def _entity_to_doc_dict(entity: Any, similarity_score: float = 0.0) -> Dict[str, Any]:
        getter = entity.get if hasattr(entity, "get") else lambda k, d=None: d
        return {
            "chunk_id":         getter("id") or "",
            "document_id":      getter("document_id") or "",
            "content":          getter("content") or "",
            "content_with_ctx": getter("content_with_ctx") or "",
            "section_path":     getter("section_path") or "",
            "context_header":   getter("context_header") or "",
            "chunk_type":       getter("chunk_type") or "",
            "page_num":         getter("page_num") or 0,
            "has_table":        bool(getter("has_table")),
            "has_image":        bool(getter("has_image")),
            "has_heading":      bool(getter("has_heading")),
            "doc_number":       getter("doc_number") or "",
            "issued_date":      getter("issued_date") or "",
            "effective_date":   getter("effective_date") or "",
            "effective_status": getter("effective_status") or "active",
            "replaces_doc_id":  getter("replaces_doc_id") or "",
            "similarity_score": float(similarity_score),
        }

    # ================================================================
    # SEARCH — document_chunks (với bộ lọc hiệu lực văn bản)
    # ================================================================

    def search_documents(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        include_expired: bool = False,
        doc_number_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        max_retries = 2

        for attempt in range(max_retries):
            try:
                if not self.check_connection():
                    raise ConnectionError("Not connected to Milvus")

                collection = self._get_collection(settings.DOCUMENT_COLLECTION)
                output_fields = self._get_doc_output_fields(collection)
                available_fields = self._schema_fields_cache.get(collection.name, set())

                query_vector = self._validate_vector_dimension(
                    query_vector, settings.DOCUMENT_COLLECTION, self.DOC_VECTOR_FIELD
                )

                # Xây dựng bộ lọc hiệu lực văn bản (bỏ văn bản hết hiệu lực trừ khi được yêu cầu)
                expr_parts: List[str] = []
                if (
                    settings.FILTER_EXPIRED_DOCS
                    and not include_expired
                    and "effective_status" in available_fields
                ):
                    expr_parts.append('effective_status != "expired"')

                if doc_number_filter and "doc_number" in available_fields:
                    safe_num = doc_number_filter.replace('"', '\\"')
                    expr_parts.append(f'doc_number == "{safe_num}"')

                expr = " and ".join(expr_parts) if expr_parts else None
                search_params = {"metric_type": "COSINE", "params": {"ef": 64}}

                results = collection.search(
                    data=[query_vector.tolist()],
                    anns_field=self.DOC_VECTOR_FIELD,
                    param=search_params,
                    limit=top_k,
                    expr=expr,
                    output_fields=output_fields,
                )

                documents = []
                for hits in results:
                    for hit in hits:
                        documents.append(self._entity_to_doc_dict(hit.entity, hit.score))

                logger.info(f"✅ Vector search found {len(documents)} chunks (expr={expr})")
                return documents

            except Exception as e:
                logger.error(f"Search attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    self._connect()
                    time.sleep(1)
                else:
                    raise

    def fetch_all_chunks(
        self,
        include_expired: bool = False,
        max_docs: int = None,
    ) -> List[Dict[str, Any]]:
        """
        Tải danh sách chunks từ Milvus để dựng chỉ mục BM25 phục vụ Hybrid Search.
        Dùng phân trang theo batch nhỏ để tránh vượt giới hạn query của Milvus.
        """
        max_docs = max_docs or settings.HYBRID_CORPUS_MAX_DOCS
        try:
            if not self.check_connection():
                return []

            collection = self._get_collection(settings.DOCUMENT_COLLECTION)
            output_fields = self._get_doc_output_fields(collection)
            available_fields = self._schema_fields_cache.get(collection.name, set())

            if (
                settings.FILTER_EXPIRED_DOCS
                and not include_expired
                and "effective_status" in available_fields
            ):
                expr = 'effective_status != "expired"'
            else:
                expr = 'document_id != ""'

            chunks: List[Dict[str, Any]] = []
            batch_limit = 2000
            offset = 0

            while len(chunks) < max_docs:
                limit = min(batch_limit, max_docs - len(chunks))
                try:
                    rows = collection.query(
                        expr=expr,
                        output_fields=output_fields,
                        limit=limit,
                        offset=offset,
                    )
                except TypeError:
                    # Fallback nếu pymilvus cũ không hỗ trợ offset
                    rows = collection.query(
                        expr=expr,
                        output_fields=output_fields,
                        limit=min(16384, max_docs),
                    )
                    chunks.extend(self._entity_to_doc_dict(r, 0.0) for r in rows)
                    break

                if not rows:
                    break
                chunks.extend(self._entity_to_doc_dict(r, 0.0) for r in rows)
                if len(rows) < limit:
                    break
                offset += len(rows)

            logger.info(f"📚 Loaded {len(chunks)} chunks for BM25 Hybrid Search index")
            return chunks

        except Exception as e:
            logger.warning(f"⚠️ Could not fetch chunks for BM25 index: {e}")
            return []

    def search_faq(self, query_vector: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        max_retries = 2

        for attempt in range(max_retries):
            try:
                if not self.check_connection():
                    raise ConnectionError("Not connected to Milvus")

                collection = self._get_collection(settings.FAQ_COLLECTION)

                query_vector = self._validate_vector_dimension(
                    query_vector, settings.FAQ_COLLECTION, self.FAQ_VECTOR_FIELD
                )

                search_params = {"metric_type": "COSINE", "params": {"ef": 64}}

                results = collection.search(
                    data=[query_vector.tolist()],
                    anns_field=self.FAQ_VECTOR_FIELD,
                    param=search_params,
                    limit=top_k,
                    output_fields=self.FAQ_OUTPUT_FIELDS,
                )

                faqs = []
                for hits in results:
                    for hit in hits:
                        faqs.append({
                            "faq_id": hit.entity.get("faq_id"),
                            "question": hit.entity.get("question"),
                            "answer": hit.entity.get("answer"),
                            "similarity_score": hit.score,
                        })

                logger.info(f"✅ Found {len(faqs)} FAQs")
                return faqs

            except Exception as e:
                logger.error(f"FAQ search attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt < max_retries - 1:
                    self._connect()
                    time.sleep(1)
                else:
                    raise

    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        try:
            if not utility.has_collection(collection_name):
                return {"error": f"Collection {collection_name} does not exist"}

            collection = Collection(collection_name)
            schema = collection.schema

            fields_info = [
                {"name": f.name, "dtype": str(f.dtype), "params": f.params}
                for f in schema.fields
            ]

            return {
                "collection_name": collection_name,
                "fields": fields_info,
                "description": schema.description,
                "num_entities": collection.num_entities,
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {"error": str(e)}


# Global instance
milvus_client = MilvusClient()
