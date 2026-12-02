# RAG_Core/models/reranker_model.py
"""
Local cross-encoder reranker dùng BAAI/bge-reranker-v2-m3 qua transformers thuần.
- Không dùng FlagEmbedding -> không spawn multi-process pool
- Chuẩn hóa đầu ra qua sigmoid về khoảng [0.0, 1.0] để khớp ngưỡng lọc trong settings
- Xử lý an toàn batch size = 1 bằng logits.view(-1)
"""

import os
import logging
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config.settings import settings

# Chỉ giới hạn 1 GPU nếu môi trường chưa chỉ định CUDA_VISIBLE_DEVICES
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

logger = logging.getLogger(__name__)


class RerankerModel:
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.device = None
        self._load_model()

    def _load_model(self):
        try:
            logger.info(f"⏳ Loading reranker: {settings.RERANKER_MODEL} ...")

            if settings.RERANKER_DEVICE.startswith("cuda") and torch.cuda.is_available():
                self.device = torch.device(settings.RERANKER_DEVICE)
            else:
                self.device = torch.device("cpu")

            self.tokenizer = AutoTokenizer.from_pretrained(settings.RERANKER_MODEL)

            dtype = (
                torch.float16
                if settings.RERANKER_USE_FP16 and self.device.type == "cuda"
                else torch.float32
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                settings.RERANKER_MODEL,
                torch_dtype=dtype,
            )
            self.model.to(self.device)
            self.model.eval()

            logger.info(f"✅ Reranker ready on {self.device} (fp16={dtype == torch.float16})")

        except Exception as e:
            logger.error(f"❌ Failed to load reranker model: {e}")
            self.tokenizer = None
            self.model = None

    @property
    def available(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    @torch.no_grad()
    def rerank(self, query: str, documents: List[str], max_length: int = None) -> List[float]:
        """Trả về điểm liên quan đã chuẩn hóa sigmoid trong [0.0, 1.0]."""
        if not self.available:
            raise RuntimeError("Reranker model is not loaded")
        if not documents:
            return []

        max_length = max_length or settings.RERANKER_MAX_LENGTH
        pairs = [[query, doc] for doc in documents]

        scores_all: List[float] = []

        for i in range(0, len(pairs), settings.RERANKER_BATCH_SIZE):
            batch = pairs[i : i + settings.RERANKER_BATCH_SIZE]

            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)

            # view(-1) an toàn cả khi batch có đúng 1 phần tử; sigmoid chuẩn hóa về [0, 1]
            logits = self.model(**inputs).logits.view(-1)
            probs = torch.sigmoid(logits.float())
            scores_all.extend(probs.cpu().tolist())

        return scores_all

    def rerank_with_index(
        self, query: str, documents: List[str], max_length: int = None
    ) -> List[tuple[int, float]]:
        scores = self.rerank(query, documents, max_length)
        return sorted(enumerate(scores), key=lambda x: x[1], reverse=True)


# Load 1 lần duy nhất khi import
reranker_model = RerankerModel()
