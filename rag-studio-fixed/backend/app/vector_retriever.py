"""
2. VECTOR RETRIEVER: Persistent ChromaDB dense vector store (HNSW cosine) with partition & RBAC metadata filtering.
   Supports both local 512-d vectors (when GEMINI_FULL_CORPUS_EMBED=0) and Gemini gemini-embedding-001 (when =1).
"""
import functools
import json
import logging
import math
import os
import zlib
from collections import defaultdict
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from .gemini_client import embed_query_gemini, embed_texts_gemini, get_gemini_api_key
from .guardrails import tokenize
from .models import User

log = logging.getLogger("rag.vector")
_BACKEND_DIR = Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=4096)
def _hash_vec(text: str, dim: int = 512) -> tuple[float, ...]:
    v = [0.0] * dim
    for tok in tokenize(text):
        padded = f"#{tok}#"
        for i in range(len(padded) - 2):
            v[zlib.crc32(padded[i : i + 3].encode()) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return tuple(x / norm for x in v)


class HybridEmbeddings(Embeddings):
    """Consistent 512-d chunk vectors (uses gemini-embedding-001 when GEMINI_FULL_CORPUS_EMBED=1, else local 512-d)."""

    @property
    def embed_mode(self) -> str:
        return "gemini" if (os.getenv("GEMINI_FULL_CORPUS_EMBED", "0") == "1" and get_gemini_api_key()) else "hash"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if os.getenv("GEMINI_FULL_CORPUS_EMBED", "0") == "1" and get_gemini_api_key():
            vecs = embed_texts_gemini(texts)
            if vecs:
                return vecs
        return [list(_hash_vec(t)) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if os.getenv("GEMINI_FULL_CORPUS_EMBED", "0") == "1" and get_gemini_api_key():
            vec = embed_query_gemini(text)
            if vec:
                return vec
        return list(_hash_vec(text))


class _ShardedLangChainRetriever(BaseRetriever):
    """LangChain BaseRetriever adapter querying ONLY routed tenant shards in Chroma."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    vector_store: "VectorRetrieverStore"
    user: User
    k: int = 12
    partitions: list[str] | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        hits = self.vector_store.search_similarity(query, self.user, k=self.k, partitions=self.partitions)
        return [d for d, _ in hits]


class VectorRetrieverStore:
    """ChromaDB-backed LangChain vector store with HNSW cosine index and tenant/partition/role metadata filtering."""

    def __init__(self, embeddings: Embeddings | None = None, persist_dir: str | None = None, collection_name: str = "rag_chunks"):
        self.embeddings = embeddings or HybridEmbeddings()
        self.persist_dir = persist_dir if persist_dir is not None else os.getenv("RAG_CHROMA_DIR", str(_BACKEND_DIR / "data" / "chroma_db"))
        self.collection_name = collection_name

        if self.persist_dir == ":memory:":
            self.client = chromadb.EphemeralClient()
        else:
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))

        self.chroma = self._open_collection()
        self.shard_company: dict[str, str] = {}
        self._chunk_counts: dict[str, int] = defaultdict(int)
        self._docs_by_id: dict[str, Document] = {}
        self._embed_mode = getattr(self.embeddings, "embed_mode", "custom")

    def _open_collection(self) -> Chroma:
        return Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )

    @property
    def _collection(self):
        return self.chroma._collection

    def _reset_collection(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.chroma = self._open_collection()

    def prune_other_docs(self, active_doc_ids: set[str]) -> None:
        """Remove persisted chunks whose doc_id is not in active_doc_ids or whose embed_mode changed."""
        if not active_doc_ids:
            return
        rows = self._collection.get(include=["metadatas"])
        stale_ids: list[str] = []
        for cid, meta in zip(rows.get("ids") or [], rows.get("metadatas") or []):
            if not meta or meta.get("embed_mode") != self._embed_mode:
                self._reset_collection()
                return
            if meta.get("doc_id") not in active_doc_ids:
                stale_ids.append(cid)
        if stale_ids:
            for start in range(0, len(stale_ids), 500):
                self._collection.delete(ids=stale_ids[start : start + 500])

    @staticmethod
    def _to_chroma_doc(ch: Document, embed_mode: str) -> tuple[str, Document]:
        meta = dict(ch.metadata)
        cid = str(meta.get("id") or f"{meta.get('doc_id', 'doc')}#{hash(ch.page_content)}")
        flat: dict[str, str | int | float | bool] = {
            "id": cid,
            "doc_id": str(meta.get("doc_id", "")),
            "company": str(meta.get("company", "")),
            "partition": str(meta.get("partition", "")),
            "source": str(meta.get("source", "")),
            "embed_mode": embed_mode,
            "meta_json": json.dumps(meta, default=str),
        }
        for role in meta.get("allowed_roles") or []:
            r_clean = str(role).strip().lower()
            if r_clean:
                flat[f"role_{r_clean}"] = True
        return cid, Document(page_content=ch.page_content, metadata=flat)

    def _from_chroma_doc(self, ch: Document) -> Document:
        cid = str(ch.metadata.get("id", ""))
        if cid in self._docs_by_id:
            return self._docs_by_id[cid]
        if raw := ch.metadata.get("meta_json"):
            try:
                return Document(page_content=ch.page_content, metadata=json.loads(raw))
            except Exception:
                pass
        return ch

    def add_chunks(self, chunks: list[Document]) -> None:
        if not chunks:
            return
        by_part: dict[str, list[Document]] = defaultdict(list)
        for ch in chunks:
            by_part[ch.metadata["partition"]].append(ch)
            self._docs_by_id[str(ch.metadata.get("id") or f"{ch.metadata.get('doc_id', 'doc')}#{hash(ch.page_content)}")] = ch
        for part, group in by_part.items():
            self.shard_company[part] = group[0].metadata["company"]
            self._chunk_counts[part] += len(group)

        prepared = [self._to_chroma_doc(ch, self._embed_mode) for ch in chunks]
        ids = [cid for cid, _ in prepared]
        existing: set[str] = set()
        for start in range(0, len(ids), 500):
            got = self._collection.get(ids=ids[start : start + 500], include=[])
            existing.update(got.get("ids") or [])

        missing_docs = [doc for cid, doc in prepared if cid not in existing]
        missing_ids = [cid for cid, _ in prepared if cid not in existing]
        if missing_docs:
            for start in range(0, len(missing_docs), 500):
                self.chroma.add_documents(
                    missing_docs[start : start + 500],
                    ids=missing_ids[start : start + 500],
                )

    def _target_shards(self, user: User, partitions: list[str] | None) -> list[str]:
        if partitions:
            return [p for p in partitions if p in self._chunk_counts and self.shard_company.get(p) == user.company]
        return [p for p, co in self.shard_company.items() if co == user.company and p in self._chunk_counts]

    @staticmethod
    def _build_where(user: User, target_shards: list[str]) -> dict:
        clauses: list[dict] = [{"company": user.company}]
        if len(target_shards) == 1:
            clauses.append({"partition": target_shards[0]})
        elif len(target_shards) > 1:
            clauses.append({"partition": {"$in": target_shards}})
        role_clauses = [{f"role_{r}": True} for r in sorted(user.roles) if r]
        if len(role_clauses) == 1:
            clauses.append(role_clauses[0])
        elif len(role_clauses) > 1:
            clauses.append({"$or": role_clauses})
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def as_retriever(self, user: User, k: int = 12, partitions: list[str] | None = None) -> BaseRetriever:
        return _ShardedLangChainRetriever(vector_store=self, user=user, k=k, partitions=partitions)

    def search_similarity(self, query: str, user: User, k: int = 4, partitions: list[str] | None = None) -> list[tuple[Document, float]]:
        target = self._target_shards(user, partitions)
        if not target or not user.roles:
            return []
        where = self._build_where(user, target)
        q_vec = self.embeddings.embed_query(query)
        res = self._collection.query(query_embeddings=[q_vec], n_results=k, where=where, include=["distances"])
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        if any(cid not in self._docs_by_id for cid in ids):
            raw_hits = self.chroma.similarity_search_with_score(query, k=k, filter=where)
            hits = [(self._from_chroma_doc(rd), max(0.0, 1.0 - float(dist))) for rd, dist in raw_hits]
        else:
            hits = [(self._docs_by_id[cid], max(0.0, 1.0 - float(dist))) for cid, dist in zip(ids, dists)]
        hits = [
            (d, s) for d, s in hits
            if d.metadata.get("company") == user.company and (set(d.metadata.get("allowed_roles") or []) & user.roles)
        ]
        hits.sort(key=lambda x: -x[1])
        return hits[:k]

    def search_mmr(self, query: str, user: User, k: int = 4, partitions: list[str] | None = None) -> list[Document]:
        target = self._target_shards(user, partitions)
        if not target or not user.roles:
            return []
        where = self._build_where(user, target)
        raw_docs = self.chroma.max_marginal_relevance_search(query, k=k, fetch_k=max(20, k * 2), filter=where)
        out: list[Document] = []
        for raw_doc in raw_docs:
            doc = self._from_chroma_doc(raw_doc)
            if doc.metadata.get("company") == user.company and (set(doc.metadata.get("allowed_roles") or []) & user.roles):
                out.append(doc)
        return out[:k]
