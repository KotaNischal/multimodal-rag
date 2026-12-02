"""
6. RERANKER: CohereRerank + ContextualCompressionRetriever (with BaseDocumentCompressor offline fallback).
"""
import os
from collections.abc import Sequence

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.retrievers import BaseRetriever

from .guardrails import tokenize


class LocalRelevanceCompressor(BaseDocumentCompressor):
    """Offline BaseDocumentCompressor matching CohereRerank's relevance_score output."""

    top_n: int = 4

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        if not documents:
            return []
        q = set(tokenize(query))
        scored: list[tuple[float, Document]] = []
        for idx, doc in enumerate(documents):
            meta = f"{doc.metadata.get('company', '')} {doc.metadata.get('department', '')} {doc.metadata.get('year', '')}"
            c = set(tokenize(f"{meta} {doc.page_content}"))
            lex_cov = len(q & c) / max(len(q), 1)
            score = round(lex_cov + 0.01 * max(0.0, 1.0 - idx * 0.05), 4)
            scored.append((score, Document(page_content=doc.page_content, metadata={**doc.metadata, "relevance_score": score})))
        scored.sort(key=lambda x: -x[0])
        return [d for _, d in scored[: self.top_n]]


def get_compressor(top_n: int = 4) -> BaseDocumentCompressor:
    api_key = os.getenv("COHERE_API_KEY", "")
    if api_key:
        return CohereRerank(cohere_api_key=api_key, model=os.getenv("COHERE_RERANK_MODEL", "rerank-english-v3.0"), top_n=top_n)
    return LocalRelevanceCompressor(top_n=top_n)


def rerank_documents(query: str, docs: list[Document], top_n: int = 4) -> list[Document]:
    if not docs:
        return []
    return list(get_compressor(top_n=top_n).compress_documents(docs, query))


def compress_with_retriever(query: str, base_retriever: BaseRetriever, top_n: int = 4) -> list[Document]:
    retriever = ContextualCompressionRetriever(base_compressor=get_compressor(top_n=top_n), base_retriever=base_retriever)
    return retriever.invoke(query)
