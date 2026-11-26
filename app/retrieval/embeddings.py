"""BGE sentence embeddings with normalized vectors and per-process caching."""

import hashlib
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class EmbeddingProvider(Protocol):
    model_name: str

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]: ...

    def embed_query(self, text: str) -> NDArray[np.float32]: ...


class SentenceTransformerEmbeddings:
    """Lazy BGE embeddings; duplicate text vectors are cached in memory."""

    _QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32) -> None:
        if not model_name.strip():
            raise ValueError("Embedding model name cannot be empty.")
        if batch_size < 1:
            raise ValueError("Embedding batch size must be greater than zero.")
        self.model_name = model_name.strip()
        self.batch_size = batch_size
        self._model = None
        self._cache: dict[str, NDArray[np.float32]] = {}

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        model = self._load_model()
        get_dimension = getattr(model, "get_embedding_dimension", None)
        dimension = (
            get_dimension()
            if callable(get_dimension)
            else model.get_sentence_embedding_dimension()
        )
        if not isinstance(dimension, int) or dimension < 1:
            raise ValueError(f"Embedding model '{self.model_name}' returned an invalid dimension.")
        return dimension

    def _embed(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        keys = [
            hashlib.sha256(f"{self.model_name}\0{text}".encode("utf-8")).hexdigest()
            for text in texts
        ]
        missing: list[str] = []
        missing_keys: list[str] = []
        seen: set[str] = set()
        for key, text in zip(keys, texts):
            if key not in self._cache and key not in seen:
                missing.append(text)
                missing_keys.append(key)
                seen.add(key)
        if missing:
            vectors = self._load_model().encode(
                missing,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vectors = np.asarray(vectors, dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape != (len(missing), self.dimension):
                raise ValueError(
                    f"Embedding model '{self.model_name}' returned shape {vectors.shape}; "
                    f"expected ({len(missing)}, {self.dimension})."
                )
            if not np.isfinite(vectors).all():
                raise ValueError(f"Embedding model '{self.model_name}' returned non-finite values.")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError(f"Embedding model '{self.model_name}' returned a zero vector.")
            vectors = vectors / norms
            for key, vector in zip(missing_keys, vectors):
                self._cache[key] = vector.copy()
        return np.vstack([self._cache[key] for key in keys]).astype(np.float32, copy=False)

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        """Embed passages using the configured BGE model."""

        return self._embed(texts)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        """Embed a query using BGE's retrieval-query instruction."""

        if not text.strip():
            raise ValueError("Search query cannot be empty.")
        return self._embed([self._QUERY_PREFIX + text])[0]
