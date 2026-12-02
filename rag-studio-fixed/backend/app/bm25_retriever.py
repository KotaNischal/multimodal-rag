"""
3. BM25 RETRIEVER: Pre-built partition-sharded sparse keyword retriever (LangChain BM25Retriever).
   Maintains one cached BM25Retriever per `company/department/year` shard so cold queries and
   all-shard searches NEVER rebuild BM25 indexes at query time (<15ms across 1,800+ chunks).
"""
from collections import defaultdict

from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from .fusion import rrf_fuse
from .guardrails import tokenize
from .models import User


class _ShardedBM25Retriever(BaseRetriever):
    """LangChain BaseRetriever querying pre-built per-partition BM25 shards with RBAC filtering."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    bm25_store: "SparseBM25Store"
    user: User
    k: int = 20
    partitions: list[str] | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.bm25_store.search(query, self.user, k=self.k, partitions=self.partitions)


class SparseBM25Store:
    """Maintains pre-built per-shard LangChain BM25Retriever instances with ACL post-filtering."""

    def __init__(self):
        self.all_chunks: list[Document] = []
        self.shards: dict[str, list[Document]] = defaultdict(list)
        self.shard_company: dict[str, str] = {}
        self._shard_retrievers: dict[str, BM25Retriever] = {}

    def add_chunks(self, chunks: list[Document]) -> None:
        if not chunks:
            return
        self.all_chunks.extend(chunks)
        touched: set[str] = set()
        for ch in chunks:
            part = ch.metadata["partition"]
            self.shards[part].append(ch)
            self.shard_company[part] = ch.metadata["company"]
            touched.add(part)
        for part in touched:
            docs = self.shards[part]
            self._shard_retrievers[part] = BM25Retriever.from_documents(docs, preprocess_func=tokenize, k=min(20, len(docs)))

    def get_retriever(self, user: User, k: int = 20, partitions: list[str] | None = None) -> BaseRetriever | None:
        target_parts = (
            [p for p in partitions if p in self.shards and self.shard_company.get(p) == user.company]
            if partitions
            else [p for p, co in self.shard_company.items() if co == user.company]
        )
        if not target_parts:
            return None
        return _ShardedBM25Retriever(bm25_store=self, user=user, k=k, partitions=target_parts)

    def search(self, query: str, user: User, k: int = 4, partitions: list[str] | None = None) -> list[Document]:
        target_parts = (
            [p for p in partitions if p in self._shard_retrievers and self.shard_company.get(p) == user.company]
            if partitions
            else [p for p, co in self.shard_company.items() if co == user.company and p in self._shard_retrievers]
        )
        q_tokens = tokenize(query)
        scored: list[tuple[float, Document]] = []
        per_shard_rankings: list[list[Document]] = []
        use_scores = True
        for part in target_parts:
            ret = self._shard_retrievers[part]
            try:
                # real BM25 scores from the shard's rank_bm25 index (the original re-sorted by raw word overlap)
                scores = ret.vectorizer.get_scores(q_tokens)
                order = sorted(range(len(scores)), key=lambda i: -scores[i])[: ret.k]
                for i in order:
                    d = ret.docs[i]
                    if scores[i] > 0 and set(d.metadata["allowed_roles"]) & user.roles:
                        scored.append((float(scores[i]), d))
            except AttributeError:
                use_scores = False
                per_shard_rankings.append([d for d in ret.invoke(query) if set(d.metadata["allowed_roles"]) & user.roles])
        if use_scores:
            scored.sort(key=lambda x: -x[0])
            return [d for _, d in scored[:k]]
        by_id = {d.metadata["id"]: d for ranked in per_shard_rankings for d in ranked}
        fused = rrf_fuse([[d.metadata["id"] for d in ranked] for ranked in per_shard_rankings])
        return [by_id[i] for i, _ in fused[:k]]
