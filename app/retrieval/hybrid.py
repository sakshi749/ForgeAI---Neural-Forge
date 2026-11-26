"""FAISS semantic search, BM25 lexical search, and reciprocal-rank fusion."""

import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.ingestion.models import EvidenceRecord
from app.retrieval.embeddings import EmbeddingProvider, SentenceTransformerEmbeddings

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


class RetrievalResult:
    """One retrieved evidence passage with source reference and component ranks."""

    def __init__(
        self,
        record: EvidenceRecord,
        semantic_rank: int | None,
        bm25_rank: int | None,
        fusion_score: float,
    ) -> None:
        self.evidence_id = record.evidence_id
        self.source_reference = record.source_reference
        self.passage_text = record.text
        self.semantic_rank = semantic_rank
        self.bm25_rank = bm25_rank
        self.fusion_score = fusion_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source_reference": self.source_reference,
            "passage_text": self.passage_text,
            "semantic_rank": self.semantic_rank,
            "bm25_rank": self.bm25_rank,
            "fusion_score": self.fusion_score,
        }


class HybridRetriever:
    """A persisted, configurable FAISS + BM25 evidence index."""

    def __init__(
        self,
        embeddings: EmbeddingProvider | None = None,
        *,
        top_k: int = 5,
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        bm25_weight: float = 1.0,
        chunk_size: int = 700,
        chunk_overlap: int = 120,
    ) -> None:
        if top_k < 1 or rrf_k < 1:
            raise ValueError("top_k and rrf_k must be greater than zero.")
        if semantic_weight <= 0 or bm25_weight <= 0:
            raise ValueError("Fusion weights must be greater than zero.")
        if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")
        self.embeddings = embeddings or SentenceTransformerEmbeddings()
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.records: list[EvidenceRecord] = []
        self._faiss_index: faiss.Index | None = None
        self._bm25: BM25Okapi | None = None
        self._tokens: list[list[str]] = []

    @property
    def embedding_dimension(self) -> int | None:
        """Return the persisted vector dimension, if a semantic index exists."""

        return self._faiss_index.d if self._faiss_index is not None else None

    def build(self, records: list[EvidenceRecord]) -> None:
        """Build both independent retrieval indexes from the same evidence records."""

        self.records = [record for record in records if record.text.strip()]
        self._tokens = [_tokens(record.text) for record in self.records]
        self._bm25 = BM25Okapi(
            [tokens if tokens else ["__no_lexical_terms__"] for tokens in self._tokens]
        ) if any(self._tokens) else None
        if not self.records:
            self._faiss_index = None
            return
        vectors = np.asarray(
            self.embeddings.embed_documents([record.text for record in self.records]),
            dtype=np.float32,
        )
        expected = (len(self.records), self.embeddings.dimension)
        if vectors.shape != expected:
            raise ValueError(f"Embedding batch shape {vectors.shape}; expected {expected}.")
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain non-finite values.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Embeddings contain a zero vector.")
        vectors = np.ascontiguousarray(vectors / norms, dtype=np.float32)
        self._faiss_index = faiss.IndexFlatIP(vectors.shape[1])
        self._faiss_index.add(vectors)

    def search(self, query: str, *, top_k: int | None = None) -> list[RetrievalResult]:
        """Return fused real passages; no result is emitted without an indexed record."""

        if not query.strip():
            raise ValueError("Search query cannot be empty.")
        limit = self.top_k if top_k is None else top_k
        if limit < 1:
            raise ValueError("top_k must be greater than zero.")
        if not self.records:
            return []
        candidate_count = min(limit, len(self.records))
        semantic_ranked: list[int] = []
        if self._faiss_index is not None:
            query_vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32).reshape(1, -1)
            if query_vector.shape[1] != self._faiss_index.d:
                raise ValueError(
                    f"Query embedding dimension {query_vector.shape[1]} does not match "
                    f"index dimension {self._faiss_index.d}."
                )
            if not np.isfinite(query_vector).all():
                raise ValueError("Query embedding contains non-finite values.")
            norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
            if np.any(norm == 0):
                raise ValueError("Query embedding is a zero vector.")
            _, positions = self._faiss_index.search(
                np.ascontiguousarray(query_vector / norm, dtype=np.float32),
                candidate_count,
            )
            semantic_ranked = [int(position) for position in positions[0] if position >= 0]
        lexical_ranked: list[int] = []
        if self._bm25 is not None:
            query_tokens = set(_tokens(query))
            scores = self._bm25.get_scores(list(query_tokens))
            lexical_ranked = sorted(
                (
                    position
                    for position, document_tokens in enumerate(self._tokens)
                    if query_tokens.intersection(document_tokens)
                ),
                key=lambda position: (-float(scores[position]), position),
            )[:candidate_count]

        semantic_ranks = {position: rank for rank, position in enumerate(semantic_ranked, 1)}
        lexical_ranks = {position: rank for rank, position in enumerate(lexical_ranked, 1)}
        all_positions = set(semantic_ranks) | set(lexical_ranks)
        scores_by_position = {
            position: (
                (self.semantic_weight / (self.rrf_k + semantic_ranks[position])
                 if position in semantic_ranks else 0.0)
                + (self.bm25_weight / (self.rrf_k + lexical_ranks[position])
                   if position in lexical_ranks else 0.0)
            )
            for position in all_positions
        }
        ranked = sorted(all_positions, key=lambda position: (-scores_by_position[position], position))
        return [
            RetrievalResult(
                self.records[position],
                semantic_ranks.get(position),
                lexical_ranks.get(position),
                scores_by_position[position],
            )
            for position in ranked[:limit]
        ]

    def save(self, directory: Path) -> None:
        """Persist the FAISS index, source-linked evidence, and tuning configuration."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self._faiss_index is not None:
            faiss.write_index(self._faiss_index, str(directory / "faiss.index"))
        else:
            (directory / "faiss.index").unlink(missing_ok=True)
        (directory / "evidence.json").write_text(
            json.dumps([record.model_dump(mode="json") for record in self.records], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        config = {
            "embedding_model": self.embeddings.model_name,
            "embedding_dimension": self._faiss_index.d if self._faiss_index is not None else None,
            "top_k": self.top_k,
            "rrf_k": self.rrf_k,
            "semantic_weight": self.semantic_weight,
            "bm25_weight": self.bm25_weight,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "document_count": len({record.document_id for record in self.records}),
            "evidence_count": len(self.records),
        }
        (directory / "retrieval_config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        directory: Path,
        embeddings: EmbeddingProvider | None = None,
    ) -> "HybridRetriever":
        """Load a persisted index and rebuild BM25 from its evidence text."""

        directory = Path(directory)
        config_path = directory / "retrieval_config.json"
        evidence_path = directory / "evidence.json"
        if not config_path.is_file() or not evidence_path.is_file():
            raise FileNotFoundError(f"Retrieval index is incomplete: {directory}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        provider = embeddings or SentenceTransformerEmbeddings(config["embedding_model"])
        if provider.model_name != config["embedding_model"]:
            raise ValueError(
                f"Index uses '{config['embedding_model']}', but provider uses '{provider.model_name}'."
            )
        retriever = cls(
            provider,
            top_k=config["top_k"],
            rrf_k=config["rrf_k"],
            semantic_weight=config["semantic_weight"],
            bm25_weight=config["bm25_weight"],
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
        )
        records = [
            EvidenceRecord.model_validate(item)
            for item in json.loads(evidence_path.read_text(encoding="utf-8"))
        ]
        retriever.records = [record for record in records if record.text.strip()]
        retriever._tokens = [_tokens(record.text) for record in retriever.records]
        retriever._bm25 = (
            BM25Okapi(
                [
                    tokens if tokens else ["__no_lexical_terms__"]
                    for tokens in retriever._tokens
                ]
            )
            if any(retriever._tokens)
            else None
        )
        index_path = directory / "faiss.index"
        if retriever.records and index_path.is_file():
            persisted = faiss.read_index(str(index_path))
            if persisted.ntotal != len(retriever.records):
                raise ValueError("Persisted FAISS index size does not match evidence metadata.")
            if config["embedding_dimension"] != persisted.d:
                raise ValueError("Persisted FAISS index dimension does not match retrieval configuration.")
            retriever._faiss_index = persisted
        elif retriever.records:
            raise FileNotFoundError(f"FAISS index is missing: {index_path}")
        return retriever
