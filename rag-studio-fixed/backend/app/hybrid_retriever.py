"""
4. HYBRID RETRIEVER: dense + BM25 via LangChain EnsembleRetriever (RRF), then RRF again ACROSS the expanded queries.

Fixed: the original looped over the queries and stopped as soon as k results were collected, so the expanded
second query was usually ignored. Now every query's ranking votes in a Reciprocal Rank Fusion.
"""
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document

from .bm25_retriever import SparseBM25Store
from .fusion import rrf_fuse
from .models import User
from .vector_retriever import VectorRetrieverStore


class HybridRRFEngine:
    """Fuses dense vector search + sparse BM25 search with Reciprocal Rank Fusion (RRF)."""

    def __init__(self, vector_store: VectorRetrieverStore, bm25_store: SparseBM25Store):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self._cache: dict[tuple[str, frozenset[str], tuple[str, ...] | None, int], EnsembleRetriever] = {}

    def invalidate(self) -> None:
        self._cache.clear()

    def get_ensemble(self, user: User, k: int = 20, partitions: list[str] | None = None) -> EnsembleRetriever | None:
        part_key = tuple(sorted(partitions)) if partitions else None
        key = (user.company, frozenset(user.roles), part_key, k)
        if key in self._cache:
            return self._cache[key]
        bm25 = self.bm25_store.get_retriever(user, k=k, partitions=partitions)
        if bm25 is None:
            return None
        dense = self.vector_store.as_retriever(user, k=k, partitions=partitions)
        ensemble = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5], c=60)
        self._cache[key] = ensemble
        return ensemble

    def search(self, queries: list[str], user: User, k: int = 10, per_retriever_k: int = 20, partitions: list[str] | None = None) -> list[Document]:
        ensemble = self.get_ensemble(user, k=per_retriever_k, partitions=partitions)
        if ensemble is None:
            return []
        by_id: dict[str, Document] = {}
        rankings: list[list[str]] = []
        for q in queries[:2]:
            ranked = ensemble.invoke(q)
            for d in ranked:
                by_id.setdefault(d.metadata["id"], d)
            rankings.append([d.metadata["id"] for d in ranked])
        return [by_id[i] for i, _ in rrf_fuse(rankings)[:k]]
