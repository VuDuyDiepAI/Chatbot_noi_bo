#!/usr/bin/env python3
"""
milvus_client.py — MilvusManager v3
=====================================
Nâng cấp:
  - Hỗ trợ metadata hiệu lực văn bản: doc_number, issued_date, effective_date,
    effective_status, replaces_doc_id.
  - Schema-aware insert_chunks(): tự khớp danh sách field thực tế của collection
    (tương thích ngược với collection cũ 17 field lẫn collection mới 22 field).
  - Bổ sung update_document_status() để cập nhật trạng thái hiệu lực văn bản
    (active / expired / amended / draft) không cần upload lại file.
"""

from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
from typing import List, Dict, Any, Optional
import asyncio
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VALID_EFFECTIVE_STATUSES = {"active", "expired", "amended", "draft"}


class MilvusManager:

    def __init__(self, host: str = None, port: str = None, embedding_dim: int = 768):
        self.host = host or os.getenv("MILVUS_HOST", "localhost")
        self.port = str(port or os.getenv("MILVUS_PORT", "19530"))
        self.embedding_dim = embedding_dim

        self.chunks_collection_name = os.getenv("MILVUS_COLLECTION", "document_chunks")
        self.faq_collection_name = os.getenv("FAQ_COLLECTION", "faq_embeddings")

        self._chunks_col: Optional[Collection] = None
        self._faq_col: Optional[Collection] = None
        self.is_initialized = False

        # Field length limits (mirror schema)
        self._max_limits: Dict[str, int] = {
            "id": 220,
            "document_id": 100,
            "content": 16000,
            "content_with_ctx": 20000,
            "section_path": 500,
            "context_header": 1000,
            "chunk_type": 30,
            "doc_number": 100,
            "issued_date": 20,
            "effective_date": 20,
            "effective_status": 20,
            "replaces_doc_id": 100,
        }
        self._max_question = 60000
        self._max_answer = 60000

    # ================================================================
    # INIT / CONNECT
    # ================================================================

    async def initialize(self, max_retries: int = 5, retry_delay: int = 2):
        for attempt in range(max_retries):
            try:
                logger.info(
                    f"Connecting to Milvus {self.host}:{self.port} "
                    f"(attempt {attempt+1}/{max_retries})"
                )
                try:
                    connections.disconnect("default")
                except Exception:
                    pass
                connections.connect("default", host=self.host, port=int(self.port))
                logger.info("✅ Connected to Milvus")

                await self._ensure_chunks_collection()
                await self._ensure_faq_collection()

                self.is_initialized = True
                logger.info("✅ Milvus initialization complete")
                return True

            except Exception as e:
                logger.error(f"❌ Milvus init error (attempt {attempt+1}): {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delay)
                else:
                    self.is_initialized = False
                    raise

    def _check_initialized(self):
        if not self.is_initialized:
            raise RuntimeError("Milvus is not initialized. Call initialize() first.")

    def _get_chunks_schema_fields(self) -> List[FieldSchema]:
        if not self._chunks_col:
            return []
        return list(self._chunks_col.schema.fields)

    def _has_lifecycle_fields(self) -> bool:
        names = {f.name for f in self._get_chunks_schema_fields()}
        return "effective_status" in names

    # ================================================================
    # COLLECTION SETUP
    # ================================================================

    async def _ensure_chunks_collection(self):
        """Load document_chunks if exists; create otherwise."""
        name = self.chunks_collection_name
        try:
            if utility.has_collection(name):
                logger.info(f"📦 {name} already exists — loading")
                self._chunks_col = Collection(name)
                self._chunks_col.load()
                # Đồng bộ giới hạn max_length thực tế từ schema hiện có
                for f in self._chunks_col.schema.fields:
                    if f.dtype == DataType.VARCHAR and "max_length" in (f.params or {}):
                        self._max_limits[f.name] = int(f.params["max_length"])
                logger.info(
                    f"✅ Loaded {name} ({self._chunks_col.num_entities} entities, "
                    f"lifecycle_fields={self._has_lifecycle_fields()})"
                )
                return

            logger.info(f"Creating collection: {name}")
            dim = self.embedding_dim
            fields = [
                FieldSchema("id",               DataType.VARCHAR, max_length=220,   is_primary=True),
                FieldSchema("document_id",      DataType.VARCHAR, max_length=100),
                FieldSchema("content",          DataType.VARCHAR, max_length=16000),
                FieldSchema("content_with_ctx", DataType.VARCHAR, max_length=20000),
                FieldSchema("section_path",     DataType.VARCHAR, max_length=500),
                FieldSchema("context_header",   DataType.VARCHAR, max_length=1000),
                FieldSchema("chunk_type",       DataType.VARCHAR, max_length=30),
                FieldSchema("page_num",         DataType.INT32),
                FieldSchema("part_index",       DataType.INT16),
                FieldSchema("total_parts",      DataType.INT16),
                FieldSchema("token_count",      DataType.INT32),
                FieldSchema("char_count",       DataType.INT32),
                FieldSchema("has_table",        DataType.INT8),
                FieldSchema("has_image",        DataType.INT8),
                FieldSchema("has_heading",      DataType.INT8),
                FieldSchema("is_overlap",       DataType.INT8),
                # Document lifecycle metadata
                FieldSchema("doc_number",       DataType.VARCHAR, max_length=100),
                FieldSchema("issued_date",      DataType.VARCHAR, max_length=20),
                FieldSchema("effective_date",   DataType.VARCHAR, max_length=20),
                FieldSchema("effective_status", DataType.VARCHAR, max_length=20),
                FieldSchema("replaces_doc_id",  DataType.VARCHAR, max_length=100),
                # Vector
                FieldSchema("content_vector",   DataType.FLOAT_VECTOR, dim=dim),
            ]
            schema = CollectionSchema(
                fields, description="Document chunks — full + lifecycle metadata 768D"
            )
            self._chunks_col = Collection(name=name, schema=schema)
            self._chunks_col.create_index(
                field_name="content_vector",
                index_params={
                    "metric_type": "COSINE",
                    "index_type": "HNSW",
                    "params": {"M": 16, "efConstruction": 200},
                },
            )
            self._chunks_col.load()
            logger.info(f"✅ Created {name} with HNSW index + lifecycle metadata")

        except Exception as e:
            logger.error(f"❌ {name} setup error: {e}")
            raise

    async def _ensure_faq_collection(self):
        name = self.faq_collection_name
        try:
            if utility.has_collection(name):
                self._faq_col = Collection(name)
                self._faq_col.load()
                logger.info(f"✅ Loaded {name}")
                return

            fields = [
                FieldSchema("faq_id",          DataType.VARCHAR, max_length=100,  is_primary=True),
                FieldSchema("question",        DataType.VARCHAR, max_length=65000),
                FieldSchema("answer",          DataType.VARCHAR, max_length=65000),
                FieldSchema("question_vector", DataType.FLOAT_VECTOR, dim=self.embedding_dim),
            ]
            schema = CollectionSchema(fields, description="FAQ embeddings 768D")
            self._faq_col = Collection(name=name, schema=schema)
            self._faq_col.create_index(
                field_name="question_vector",
                index_params={
                    "metric_type": "COSINE",
                    "index_type": "HNSW",
                    "params": {"M": 16, "efConstruction": 200},
                },
            )
            self._faq_col.load()
            logger.info(f"✅ Created {name}")
        except Exception as e:
            logger.error(f"❌ {name} setup error: {e}")
            raise

    # ================================================================
    # INSERT CHUNKS (schema-aware)
    # ================================================================

    def _trim_record(self, d: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(d)
        for key, max_len in self._max_limits.items():
            if key in out and isinstance(out[key], str):
                out[key] = out[key][:max_len]
        return out

    async def insert_chunks(self, records) -> int:
        """
        Insert List[ChunkRecord] vào document_chunks theo đúng thứ tự field của schema hiện tại.
        """
        self._check_initialized()
        if not self._chunks_col or not records:
            return 0

        try:
            self._chunks_col.load()
        except Exception:
            pass

        schema_fields = self._get_chunks_schema_fields()
        field_names = [f.name for f in schema_fields]

        valid: List[Dict[str, Any]] = []
        for rec in records:
            vec = rec.content_vector
            if not vec or len(vec) != self.embedding_dim:
                logger.warning(f"  Skip chunk {rec.chunk_index}: invalid vector")
                continue
            d = self._trim_record(rec.to_milvus_dict())
            valid.append(d)

        if not valid:
            logger.warning("No valid chunks to insert")
            return 0

        total_inserted = 0
        batch_size = 50

        for start in range(0, len(valid), batch_size):
            batch = valid[start: start + batch_size]
            entities = [
                [x.get(fname, "" if f.dtype == DataType.VARCHAR else 0) for x in batch]
                for f, fname in zip(schema_fields, field_names)
            ]
            try:
                self._chunks_col.insert(entities)
                total_inserted += len(batch)
                batch_num = start // batch_size + 1
                total_batches = (len(valid) + batch_size - 1) // batch_size
                logger.info(f"  Batch {batch_num}/{total_batches}: {total_inserted} inserted")
            except Exception as e:
                logger.error(f"  Batch insert error: {e}")
                continue

        self._chunks_col.flush()
        logger.info(f"✅ Total inserted into document_chunks: {total_inserted}")
        return total_inserted

    # ================================================================
    # UPDATE DOCUMENT LIFECYCLE STATUS
    # ================================================================

    async def update_document_status(
        self,
        document_id: str,
        effective_status: str,
        effective_date: Optional[str] = None,
        replaces_doc_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Cập nhật trạng thái hiệu lực (active / expired / amended / draft) cho tất cả
        chunks thuộc document_id trong Milvus (delete + re-insert vì Milvus 2.3 không hỗ trợ partial update).
        """
        self._check_initialized()
        status = effective_status.strip().lower()
        if status not in VALID_EFFECTIVE_STATUSES:
            raise ValueError(f"effective_status must be one of {sorted(VALID_EFFECTIVE_STATUSES)}")

        if not self._has_lifecycle_fields():
            return {
                "updated": 0,
                "warning": (
                    "Collection document_chunks đang dùng schema cũ (chưa có effective_status). "
                    "Hãy chạy create_collections.py --collection document_chunks --drop-existing để nâng cấp."
                ),
            }

        self._chunks_col.load()
        schema_fields = self._get_chunks_schema_fields()
        field_names = [f.name for f in schema_fields]

        safe_id = document_id.replace('"', '\\"')
        rows = self._chunks_col.query(
            expr=f'document_id == "{safe_id}"',
            output_fields=field_names,
            limit=16384,
        )
        if not rows:
            return {"updated": 0, "message": f"No chunks found for document_id={document_id}"}

        for row in rows:
            row["effective_status"] = status[:20]
            if effective_date is not None:
                row["effective_date"] = effective_date[:20]
            if replaces_doc_id is not None:
                row["replaces_doc_id"] = replaces_doc_id[:100]

        # Delete existing chunks then re-insert updated rows
        self._chunks_col.delete(f'document_id == "{safe_id}"')
        self._chunks_col.flush()

        batch_size = 50
        updated = 0
        for start in range(0, len(rows), batch_size):
            batch = rows[start: start + batch_size]
            entities = [[r[fname] for r in batch] for fname in field_names]
            self._chunks_col.insert(entities)
            updated += len(batch)

        self._chunks_col.flush()
        logger.info(f"✅ Updated lifecycle status for {document_id} -> {status} ({updated} chunks)")
        return {"updated": updated, "document_id": document_id, "effective_status": status}

    # ================================================================
    # DELETE
    # ================================================================

    async def delete_document(self, document_id: str) -> bool:
        try:
            self._check_initialized()
            safe_id = document_id.replace('"', '\\"')
            expr = f'document_id == "{safe_id}"'
            self._chunks_col.delete(expr)
            self._chunks_col.flush()
            logger.info(f"✅ Deleted chunks for document_id: {document_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Delete document error: {e}")
            return False

    # ================================================================
    # FAQ
    # ================================================================

    async def insert_faq(
        self, faq_id: str, question: str, answer: str, question_vector: List[float]
    ) -> bool:
        try:
            self._check_initialized()
            if not self._faq_col:
                return False
            try:
                self._faq_col.load()
            except Exception:
                pass

            faq_id = faq_id[:100]
            question = question[:self._max_question]
            answer = answer[:self._max_answer]

            if len(question_vector) != self.embedding_dim:
                return False

            self._faq_col.insert([[faq_id], [question], [answer], [question_vector]])
            self._faq_col.flush()
            logger.info(f"✅ Inserted FAQ: {faq_id}")
            return True
        except Exception as e:
            logger.error(f"❌ FAQ insert error: {e}")
            return False

    async def delete_faq(self, faq_id: str) -> bool:
        try:
            self._check_initialized()
            safe_id = faq_id.replace('"', '\\"')
            self._faq_col.delete(f'faq_id == "{safe_id}"')
            self._faq_col.flush()
            logger.info(f"✅ Deleted FAQ: {faq_id}")
            return True
        except Exception as e:
            logger.error(f"❌ FAQ delete error: {e}")
            return False

    # ================================================================
    # HEALTH
    # ================================================================

    async def health_check(self) -> bool:
        try:
            if not self.is_initialized:
                return False
            connections.get_connection_addr("default")
            return True
        except Exception:
            return False
