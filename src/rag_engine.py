"""Chunking, embedding and cosine-similarity retrieval.

Vectors are L2-normalised, so inner product equals cosine similarity.
FAISS (``IndexFlatIP``) is used when installed; otherwise an exact NumPy
matrix product gives identical results.
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class HashingEmbedder:
    """Zero-download deterministic fallback embedder for air-gapped/offline runs."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: List[str], **_: Any) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for token in (text or "").lower().split():
                cleaned = token.strip(".,!?;:\"'()[]{}")
                if not cleaned:
                    continue
                idx = int.from_bytes(hashlib.blake2b(cleaned.encode("utf-8"), digest_size=4).digest(), "big") % self.dim
                out[row, idx] += 1.0
        return out


class RAGEngine:
    def __init__(self, model_name: Optional[str] = None, embedder: Optional[Any] = None):
        """``embedder`` may be any object with ``encode(list[str]) -> ndarray`` (used in tests)."""
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_MODEL)
        self._embedder = embedder
        self.embedder_backend = "custom" if embedder is not None else "uninitialized"
        self._faiss_index = None
        self._matrix: Optional[np.ndarray] = None
        self.chunks: List[str] = []
        self.metadata: List[Dict[str, Any]] = []

    @property
    def embedder(self):
        if self._embedder is None:
            if os.getenv("OFFLINE_EMBEDDER", "").strip().lower() == "true":
                logger.info("OFFLINE_EMBEDDER=true; using HashingEmbedder fallback")
                self._embedder = HashingEmbedder()
                self.embedder_backend = "hashing-fallback"
                return self._embedder
            logger.info("Loading embedding model: %s", self.model_name)
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self.model_name)
                self.embedder_backend = "sentence-transformers"
            except Exception as exc:
                logger.warning("SentenceTransformer unavailable (%s); using HashingEmbedder fallback", exc)
                self._embedder = HashingEmbedder()
                self.embedder_backend = "hashing-fallback"
        return self._embedder

    def reset(self) -> None:
        self.chunks, self.metadata = [], []
        self._faiss_index, self._matrix = None, None

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        source_id: str = "default",
        replace_existing: bool = True,
    ) -> List[str]:
        """Split ``text`` into overlapping word windows and store them."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")
        words = (text or "").split()
        if not words:
            logger.warning("Empty text for source '%s'", source_id)
            return []
        if replace_existing and any(m.get("source") == source_id for m in self.metadata):
            kept = [(c, m) for c, m in zip(self.chunks, self.metadata) if m.get("source") != source_id]
            self.chunks = [c for c, _ in kept]
            self.metadata = [{**m, "chunk_idx": idx} for idx, (_, m) in enumerate(kept)]
            self._faiss_index, self._matrix = None, None
        step = chunk_size - chunk_overlap

        created: List[str] = []
        for i in range(0, len(words), step):
            window = words[i : i + chunk_size]
            segment = " ".join(window)
            self.chunks.append(segment)
            self.metadata.append(
                {"source": source_id, "chunk_idx": len(self.chunks) - 1, "word_count": len(window)}
            )
            created.append(segment)
            if i + chunk_size >= len(words):  # window already reached the end
                break
        logger.info("Created %d chunks from '%s'", len(created), source_id)
        return created

    def _encode(self, texts: List[str]) -> np.ndarray:
        vecs = np.asarray(self.embedder.encode(texts), dtype="float32")
        if vecs.ndim == 1:
            vecs = vecs[None, :]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-12)

    def build_index(self) -> int:
        """(Re)build the index over all stored chunks; returns the number of vectors."""
        if not self.chunks:
            logger.warning("build_index called with no chunks")
            return 0
        vecs = self._encode(self.chunks)
        self._matrix = vecs
        try:
            import faiss

            self._faiss_index = faiss.IndexFlatIP(vecs.shape[1])
            self._faiss_index.add(vecs)
        except ImportError:
            self._faiss_index = None
            logger.info("faiss not installed; using NumPy exact search")
        return len(self.chunks)

    def query(self, query_text: str, top_k: int = 3, similarity_threshold: float = 0.20) -> List[Dict[str, Any]]:
        if not len(self.chunks) or self._matrix is None:
            logger.warning("query called before build_index")
            return []
        if not (query_text or "").strip() or top_k <= 0:
            return []
        if self._matrix.shape[0] != len(self.chunks):
            logger.info("Chunks appended after last build_index(); rebuilding index")
            self.build_index()
        qv = self._encode([query_text])
        k = min(top_k, len(self.chunks))
        if self._faiss_index is not None:
            scores, idxs = self._faiss_index.search(qv, k)
            pairs = list(zip(idxs[0].tolist(), scores[0].tolist()))
        else:
            sims = (self._matrix @ qv[0]).tolist()
            pairs = sorted(enumerate(sims), key=lambda p: p[1], reverse=True)[:k]

        results = []
        for idx, score in pairs:
            if idx >= 0 and score >= similarity_threshold:
                results.append(
                    {
                        "rank": len(results) + 1,
                        "chunk_id": int(idx),
                        "similarity_score": float(score),
                        "text": self.chunks[idx],
                        "metadata": self.metadata[idx],
                    }
                )
        return results
