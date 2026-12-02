"""
11. ORCHESTRATOR PIPELINE: Connects all separate modules cleanly:
    unstructured ingestion -> vectorless_router -> sharded vector/bm25/hybrid -> reranker -> Gemini multimodal generation -> guardrails
"""
import os
import re
import time
import uuid
from collections import defaultdict

from langchain_core.documents import Document

from .bm25_retriever import SparseBM25Store
from .cache_queue import CacheAndQueue
from .gemini_client import gemini_summary_scores, get_gemini_api_key, judge_answer_gemini
from .history import is_followup, prior_doc_ids
from .quality import STRICT_INSTRUCTION, judge_answer, plan_repair
from .config import AGENTIC_VERIFY, MAX_RETRIES, MIN_GROUNDING, MIN_RELEVANCE, MIN_RELEVANCE_FOLLOWUP, QUALITY_LLM_JUDGE, TOP_K
from .generation import contextualize_with_history, correct_spelling, expand_queries, generate_chain, rank_summaries_auto
from .guardrails import (LOW_RELEVANCE_REFUSAL, REFUSAL, check_input,
                         grounding_score, relevance_score, tokenize)
from .hybrid_retriever import HybridRRFEngine
from .ingestion import shred_to_lc_chunks, summarize_text
from .models import Doc, User
from .reranker import rerank_documents
from .vector_retriever import VectorRetrieverStore
from .vectorless_router import route_partitions

MODES = ("vector", "vectorless", "routed")


class RAGPipeline:
    def __init__(self, docs: list[Doc], cache: CacheAndQueue | None = None):
        self.cache = cache or CacheAndQueue()
        self.docs: dict[str, Doc] = {}
        self.chunks_by_doc: dict[str, list[Document]] = defaultdict(list)
        self.vocab: set[str] = set()
        self.audit_log: list[dict] = []

        # Partition-sharded LangChain Retriever Stores:
        self.vector_store = VectorRetrieverStore()
        self.vector_store.prune_other_docs({d.id for d in docs})
        self.bm25_store = SparseBM25Store()
        self.hybrid = HybridRRFEngine(self.vector_store, self.bm25_store)

        for d in docs:
            self.add_document(d)

    def record_audit(self, event: str, user_id: str, company: str, flags: list[str]) -> None:
        self.audit_log.insert(
            0,
            {"ts": round(time.time(), 2), "event": event, "user_id": user_id, "company": company, "flags": flags},
        )
        del self.audit_log[100:]

    def add_document(self, doc: Doc) -> list[Document]:
        if not doc.summary:
            doc.summary = summarize_text(doc.text)
        if not doc.filename:
            doc.filename = doc.source.rsplit("/", 1)[-1]
        self.docs[doc.id] = doc
        self.vocab.update(tokenize(f"{doc.company} {doc.department} {doc.id.replace('_', ' ')} {doc.text}"))
        chunks = shred_to_lc_chunks(doc)
        self.chunks_by_doc[doc.id] = chunks
        self.vector_store.add_chunks(chunks)
        self.bm25_store.add_chunks(chunks)
        self.hybrid.invalidate()
        self.cache.bump_version()
        return chunks

    def find_duplicate(self, company: str, filename: str, file_size: int, file_hash: str) -> tuple[Doc | None, str]:
        """Check metadata (company, filename, file_size, sha256) against existing documents."""
        norm_name = filename.strip().lower()
        for existing in self.docs.values():
            if existing.company != company:
                continue
            if file_hash and existing.file_hash and existing.file_hash == file_hash:
                return existing, "metadata:sha256"
            ex_name = (existing.filename or existing.source.rsplit("/", 1)[-1]).strip().lower()
            if ex_name == norm_name and (existing.file_size == file_size or existing.file_size == 0):
                return existing, "metadata:filename+size"
        return None, ""

    def get_document_for_user(self, doc_id: str, user: User) -> Doc | None:
        d = self.docs.get(doc_id)
        if d is None or d.company != user.company or not (d.allowed_roles & user.roles):
            self.record_audit("acl_denied_doc", user.id, user.company, [f"doc:{doc_id}"])
            return None
        return d

    def retrieve(self, question: str, user: User, mode: str = "routed", scan_type: str = "hybrid_rrf", k: int = 5, chat_history: list[dict] | None = None) -> tuple[list[Document], dict]:
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")

        standalone, hist_turns = contextualize_with_history(question, chat_history=chat_history, vocab=self.vocab)
        corrected = correct_spelling(standalone, vocab=self.vocab)
        queries = expand_queries(standalone, vocab=self.vocab)
        trace = {
            "standalone_query": standalone,
            "history_turns_used": hist_turns,
            "corrected_query": corrected,
            "queries": queries,
            "partitions": None,
            "route_trace": [],
            "vector_hits": [],
            "bm25_hits": [],
            "hybrid_hits": [],
            "reranked_hits": [],
            "unstructured_chunks": [],
            "timings": {"route_ms": 0.0, "search_ms": 0.0, "rerank_ms": 0.0},
        }

        partitions: list[str] | None = None
        if mode in ("vectorless", "routed"):
            t_r = time.perf_counter()
            partitions, route_trace = route_partitions(corrected, self.docs, user, rank_summaries_auto, k=2)
            trace["timings"]["route_ms"] = round((time.perf_counter() - t_r) * 1000, 2)
            trace["partitions"] = partitions
            trace["route_trace"] = route_trace

        if mode == "vectorless":
            t_s = time.perf_counter()
            docs_in_parts = {
                d.id: d.summary
                for d in self.docs.values()
                if d.company == user.company and (d.allowed_roles & user.roles) and (not partitions or d.partition in partitions)
            }
            top_ids = [did for did, s in rank_summaries_auto(corrected, docs_in_parts) if s > 0][:k]
            cands = [c for did in top_ids for c in self.chunks_by_doc[did]]
            trace["timings"]["search_ms"] = round((time.perf_counter() - t_s) * 1000, 2)
        else:
            t_s = time.perf_counter()
            active_parts = partitions if (mode == "routed" and partitions) else None
            vec_only = self.vector_store.search_similarity(corrected, user, k=20, partitions=active_parts)
            trace["vector_hits"] = [{"source": d.metadata["source"], "score": round(float(s), 4)} for d, s in vec_only]
            bm_only = self.bm25_store.search(corrected, user, k=20, partitions=active_parts)
            trace["bm25_hits"] = [{"source": d.metadata["source"]} for d in bm_only]

            if scan_type == "mmr":
                cands = self.vector_store.search_mmr(corrected, user, k=10, partitions=active_parts)
            elif scan_type == "vector_only":
                cands = [d for d, _ in vec_only[:10]]
            else:
                cands = self.hybrid.search(queries, user, k=10, per_retriever_k=20, partitions=active_parts)
            trace["hybrid_hits"] = [{"source": d.metadata["source"], "snippet": d.page_content[:120]} for d in cands[:10]]
            trace["timings"]["search_ms"] = round((time.perf_counter() - t_s) * 1000, 2)

        t_rr = time.perf_counter()
        reranked = rerank_documents(corrected, cands, top_n=len(cands) or k)
        # Boost rerank scores with Gemini 512d semantic similarity over authorized doc summaries when cached/configured
        auth_summaries = {
            d.id: d.summary
            for d in self.docs.values()
            if d.company == user.company and (d.allowed_roles & user.roles) and (not partitions or d.partition in partitions)
        }
        gem_scores = gemini_summary_scores(corrected, auth_summaries)
        if gem_scores:
            for d in reranked:
                g_sim = gem_scores.get(d.metadata["doc_id"], 0.0)
                d.metadata["gemini_sim"] = g_sim
                d.metadata["relevance_score"] = round(float(d.metadata.get("relevance_score", 0.0)) + 0.15 * max(0.0, g_sim), 4)
            reranked.sort(key=lambda d: -float(d.metadata.get("relevance_score", 0.0)))
        reranked = reranked[:k]
        prior_ids = prior_doc_ids(chat_history) if is_followup(question, chat_history) else []
        if prior_ids:                       # follow-up: favour the documents the previous answer cited
            reranked = self._favor_prior_docs(corrected, user, reranked, prior_ids, k)
            trace["history_doc_boost"] = prior_ids
        trace["timings"]["rerank_ms"] = round((time.perf_counter() - t_rr) * 1000, 2)
        trace["reranked_hits"] = [
            {"source": d.metadata["source"], "score": d.metadata.get("relevance_score", 0.0), "snippet": d.page_content[:140]}
            for d in reranked
        ]
        trace["unstructured_chunks"] = [
            {
                "id": d.metadata.get("id"),
                "source": d.metadata.get("source"),
                "element_type": d.metadata.get("element_type"),
                "content_types": d.metadata.get("content_types", ["text"]),
                "orig_element_categories": d.metadata.get("orig_element_categories", []),
                "tables_count": len(d.metadata.get("tables_html") or []),
                "images_count": len(d.metadata.get("images") or []),
            }
            for d in reranked
        ]
        return reranked, trace

    def _favor_prior_docs(self, corrected: str, user: User, docs: list[Document], prior_ids: list[str], k: int) -> list[Document]:
        prior = [d for d in prior_ids if self.get_document_for_user(d, user)]     # access control still applies
        if not prior:
            return docs
        boosted = [
            Document(page_content=d.page_content, metadata={**d.metadata, "relevance_score": round(float(d.metadata.get("relevance_score", 0.0)) + 0.10, 4)})
            if d.metadata["doc_id"] in prior else d
            for d in docs
        ]
        if not any(d.metadata["doc_id"] in prior for d in boosted):
            boosted = rerank_documents(corrected, self.chunks_by_doc.get(prior[0], []), top_n=1) + boosted
        boosted.sort(key=lambda d: -float(d.metadata.get("relevance_score", 0.0)))
        return boosted[:k]

    def _generate_verified(self, question: str, corrected: str, docs: list[Document], user: User, mode: str, scan_type: str, chat_history: list[dict] | None):
        """Agentic loop: generate -> grade -> (widen search | regenerate strictly) -> grade again. Returns (answer, docs, report)."""
        retries = MAX_RETRIES if (AGENTIC_VERIFY and get_gemini_api_key()) else 0     # offline extractive mode returns the same text, so retrying is pointless
        judge = judge_answer_gemini if QUALITY_LLM_JUDGE else None
        attempts: list[dict] = []
        tried: set[str] = set()
        cur_docs, extra = docs, ""
        for n in range(retries + 1):
            answer = generate_chain.invoke({"question": question, "docs": cur_docs, "chat_history": chat_history or [], "extra_instruction": extra})
            report = judge_answer(question, corrected, answer, cur_docs, has_history=bool(chat_history), llm_judge=judge)
            attempts.append({"attempt": n + 1, "verdict": report["verdict"], "issues": list(report["issues"]), "quality_score": report["quality_score"]})
            generator = getattr(answer, "provider", "unknown")
            if report["verdict"] != "retry" or n == retries or generator == "extractive_fallback":
                break
            action = plan_repair(report["issues"], tried)
            if action is None:
                break
            tried.add(action)
            attempts[-1]["next_action"] = action
            if action == "widen":
                wide, _ = self.retrieve(question, user, mode="vector", scan_type=scan_type, k=TOP_K + 3, chat_history=chat_history)
                if wide:
                    cur_docs = wide
            else:
                extra = STRICT_INSTRUCTION
        report["attempts"] = attempts
        report["generator"] = getattr(answer, "provider", "unknown")
        report["agentic"] = retries > 0
        return answer, cur_docs, report

    def _handle_all_media_query(self, clean_query: str, user: User, result: dict, t0: float) -> dict | None:
        q_low = clean_query.lower()
        wants_images = bool(re.search(r"\b(images?|figures?|charts?|diagrams?|pictures?|photos?)\b", q_low))
        wants_tables = bool(re.search(r"\btables?\b", q_low))
        wants_all = bool(re.search(r"\b(all|every|list|show|give|get|retrieve|display|extract)\b", q_low))
        if not (wants_all and (wants_images or wants_tables)):
            return None

        # Only return documents authorized for user's company + effective roles
        accessible = [d for d in self.docs.values() if d.company == user.company and (d.allowed_roles & user.roles)]
        uploaded_ids = {j["doc_id"] for j in self.cache.list_jobs() if j.get("status") == "stored" and j.get("doc_id")}
        accessible.sort(key=lambda d: (0 if d.id in uploaded_ids else 1, d.source))

        # Narrow by topic keywords only if the query names specific topic words beyond generic media terms
        generic = {"give", "me", "all", "every", "show", "list", "get", "retrieve", "display", "extract", "the", "in", "of", "from", "with", "my", "upload", "uploaded", "doc", "docs", "document", "documents", "file", "files", "pdf", "pdfs", "image", "images", "figure", "figures", "chart", "charts", "diagram", "diagrams", "picture", "pictures", "photo", "photos", "table", "tables", "access", "have", "can", "i", "please", "find"}
        topic_toks = [t for t in re.findall(r"[a-z0-9]+", q_low) if t not in generic and len(t) > 2]
        if topic_toks:
            filtered = [d for d in accessible if any(tok in f"{d.source} {d.summary} {d.text[:2500]}".lower() for tok in topic_toks)]
            if filtered:
                accessible = filtered

        cits, tbls, imgs = [], [], []
        seen_docs, seen_tbls, seen_imgs = set(), set(), set()

        for d in accessible:
            doc_imgs = d.images if wants_images else []
            doc_tbls = d.tables_html if wants_tables else []
            if not doc_imgs and not doc_tbls:
                continue
            if d.id not in seen_docs:
                seen_docs.add(d.id)
                chunks = self.chunks_by_doc.get(d.id, [])
                cits.append({
                    "doc_id": d.id,
                    "chunk_id": chunks[0].metadata["id"] if chunks else f"{d.id}#0",
                    "source": d.source,
                    "partition": d.partition,
                    "score": 1.0,
                    "content_types": (["image"] if doc_imgs else []) + (["table"] if doc_tbls else []),
                    "element_type": "MultimodalCollection",
                })
            for t_html in doc_tbls:
                if t_html not in seen_tbls:
                    seen_tbls.add(t_html)
                    tbls.append({"source": d.source, "html": t_html})
            for im in doc_imgs:
                key = im.get("url") or im.get("data_uri") or ""
                if key and key not in seen_imgs:
                    seen_imgs.add(key)
                    imgs.append({"source": d.source, **im})

        if not imgs and not tbls:
            return None

        parts = []
        if imgs:
            parts.append(f"{len(imgs)} images")
        if tbls:
            parts.append(f"{len(tbls)} tables")
        result["answer"] = f"Retrieved {' and '.join(parts)} across {len(cits)} authorized documents for {user.company.upper()} ({user.primary_role})."
        result["citations"] = cits
        result["tables"] = tbls
        result["images"] = imgs
        result["grounding"] = 1.0
        result["answer_relevance"] = 1.0
        result["trace"] = {
            "corrected_query": clean_query,
            "queries": [clean_query],
            "partitions": sorted({d.partition for d in accessible}),
            "route_trace": [f"collection_scan:{user.company}", f"authorized_docs:{len(accessible)}"],
            "vector_hits": [],
            "bm25_hits": [],
            "hybrid_hits": [],
            "reranked_hits": [{"source": c["source"], "score": 1.0, "snippet": ""} for c in cits],
            "unstructured_chunks": [],
            "timings": {"route_ms": 0.2, "search_ms": 0.5, "rerank_ms": 0.0},
        }
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result

    def ask(self, question: str, user: User, mode: str = "routed", scan_type: str = "hybrid_rrf", use_cache: bool = True, chat_history: list[dict] | None = None) -> dict:
        tid, t0 = uuid.uuid4().hex[:8], time.perf_counter()
        guard = check_input(question)
        hist_sig = " ".join(str(m.get("content", ""))[:120] for m in (chat_history or [])[-4:])
        result = {
            "trace_id": tid,
            "mode": mode,
            "scan_type": scan_type,
            "answer": REFUSAL,
            "blocked": guard.blocked,
            "flags": guard.flags,
            "citations": [],
            "tables": [],
            "images": [],
            "grounding": None,
            "answer_relevance": None,
            "cache_hit": False,
            "trace": {},
        }
        if guard.blocked:
            self.record_audit("query_blocked", user.id, user.company, guard.flags)
            result["answer"] = "Request blocked by input security guardrail."
            result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return result

        if use_cache:
            cached = self.cache.get_answer(user.company, user.roles, mode, scan_type, guard.clean_query, hist_sig=hist_sig)
            if cached:
                out = dict(cached)
                out["trace_id"] = tid
                out["cache_hit"] = True
                out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return out

        standalone_q, _ = contextualize_with_history(guard.clean_query, chat_history=chat_history, vocab=self.vocab)
        media_res = self._handle_all_media_query(standalone_q, user, result, t0)
        if media_res is not None:
            if use_cache:
                self.cache.set_answer(user.company, user.roles, mode, scan_type, guard.clean_query, media_res, hist_sig=hist_sig)
            return media_res

        docs, trace = self.retrieve(guard.clean_query, user, mode=mode, scan_type=scan_type, k=TOP_K, chat_history=chat_history)
        corrected = trace["corrected_query"]

        top_score = float(docs[0].metadata.get("relevance_score", 0.0)) if docs else 0.0
        floor = 0.15 if mode == "vectorless" else 0.25
        # Corrective step: routed search came back weak -> widen to every partition this user may read.
        if mode == "routed" and trace.get("partitions") and top_score < floor:
            wide_docs, wide_trace = self.retrieve(guard.clean_query, user, mode="vector", scan_type=scan_type, k=TOP_K, chat_history=chat_history)
            wide_top = float(wide_docs[0].metadata.get("relevance_score", 0.0)) if wide_docs else 0.0
            if wide_docs and wide_top > top_score:
                wide_trace["fallback"] = "widened_to_all_partitions"
                wide_trace["routed_partitions_tried"] = trace["partitions"]
                docs, trace, top_score = wide_docs, wide_trace, wide_top
        result["trace"] = trace
        result["gating"] = {"top_score": round(top_score, 3), "floor": floor, "grounding": None, "relevance": None}
        if docs and top_score >= floor:
            t_gen = time.perf_counter()
            answer, docs, report = self._generate_verified(guard.clean_query, corrected, docs, user, mode, scan_type, chat_history)
            result["generation_ms"] = round((time.perf_counter() - t_gen) * 1000, 2)
            gs, rel = report["grounding"], report["relevance"]
            result["quality"] = report
            result["generator"] = report["generator"]
            result["grounding"] = gs
            result["answer_relevance"] = rel
            rel_floor = MIN_RELEVANCE_FOLLOWUP if chat_history else MIN_RELEVANCE
            result["gating"].update(grounding=gs, relevance=rel, relevance_floor=rel_floor, grounding_floor=MIN_GROUNDING)
            if gs >= MIN_GROUNDING and rel >= rel_floor:
                result["answer"] = answer
                seen: set[str] = set()
                cits, tbls, imgs = [], [], []
                seen_tbls, seen_imgs = set(), set()
                for d in docs:
                    did = d.metadata["doc_id"]
                    if did not in seen:
                        seen.add(did)
                        cits.append({
                            "doc_id": did,
                            "chunk_id": d.metadata["id"],
                            "source": d.metadata["source"],
                            "partition": d.metadata["partition"],
                            "score": d.metadata.get("relevance_score", 0.0),
                            "content_types": d.metadata.get("content_types", ["text"]),
                            "element_type": d.metadata.get("element_type", "CompositeElement"),
                        })
                    for t_html in d.metadata.get("tables_html") or []:
                        if t_html not in seen_tbls:
                            seen_tbls.add(t_html)
                            tbls.append({"source": d.metadata["source"], "html": t_html})
                    for img in d.metadata.get("images") or []:
                        key = img.get("url") or img.get("data_uri") or ""
                        if key and key not in seen_imgs:
                            seen_imgs.add(key)
                            imgs.append({"source": d.metadata["source"], **img})
                # Also enrich with the best-matching Table/Image chunk from the top cited paper when text chunks won rank 1-3
                if cits and (not tbls or not imgs):
                    top_did = cits[0]["doc_id"]
                    q_toks = set(tokenize(corrected))
                    sibling_chunks = self.chunks_by_doc.get(top_did, [])
                    if not tbls:
                        tbl_cands = [sc for sc in sibling_chunks if sc.metadata.get("tables_html")]
                        if tbl_cands:
                            best_t = max(tbl_cands, key=lambda sc: len(q_toks & set(tokenize(sc.page_content))))
                            for t_html in (best_t.metadata.get("tables_html") or [])[:1]:
                                tbls.append({"source": best_t.metadata["source"], "html": t_html})
                    if not imgs:
                        img_cands = [sc for sc in sibling_chunks if sc.metadata.get("images")]
                        if img_cands:
                            best_i = max(img_cands, key=lambda sc: len(q_toks & set(tokenize(sc.page_content))))
                            for im in (best_i.metadata.get("images") or [])[:1]:
                                imgs.append({"source": best_i.metadata["source"], **im})
                result["citations"] = cits
                result["tables"] = tbls
                result["images"] = imgs
            elif gs >= MIN_GROUNDING:
                result["answer"] = LOW_RELEVANCE_REFUSAL

        result["retrieval_ms"] = round(sum(trace.get("timings", {}).values()), 2)
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if use_cache:
            self.cache.set_answer(user.company, user.roles, mode, scan_type, guard.clean_query, result, hist_sig=hist_sig)
        return result
