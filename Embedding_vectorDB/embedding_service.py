from typing import List
import logging
import torch
from sentence_transformers import SentenceTransformer

from config import config

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str = None, use_gpu: bool = None):
        """Initialize Vietnamese SBERT embedding model (768D)."""
        model_name = model_name or config.EMBEDDING_MODEL
        use_gpu = config.USE_GPU if use_gpu is None else use_gpu

        self.device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        logger.info(f"Loading embedding model '{model_name}' on {self.device}")

        try:
            self.model = SentenceTransformer(model_name, device=self.device)
        except Exception as e:
            if self.device != "cpu":
                logger.warning(f"GPU load failed ({e}), falling back to CPU")
                self.device = "cpu"
                self.model = SentenceTransformer(model_name, device="cpu")
            else:
                raise

        self.embedding_dim = config.EMBEDDING_DIMENSION
        logger.info(
            f"Embedding model loaded on {self.device}. Dimension: {self.embedding_dim}"
        )

    def get_embedding(self, text: str) -> List[float]:
        """Generate normalized embedding for a single text."""
        try:
            text = (text or "").strip()
            if not text:
                return [0.0] * self.embedding_dim

            with torch.no_grad():
                embedding = self.model.encode(
                    text,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            return [0.0] * self.embedding_dim

    def get_batch_embeddings(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate normalized embeddings in batches."""
        if not texts:
            return []
        cleaned = [(t or "").strip() or " " for t in texts]
        with torch.no_grad():
            vectors = self.model.encode(
                cleaned,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return [vec.tolist() for vec in vectors]

    def is_ready(self) -> bool:
        """Check if embedding model is operational."""
        try:
            test_embedding = self.get_embedding("test")
            return len(test_embedding) == self.embedding_dim
        except Exception:
            return False
