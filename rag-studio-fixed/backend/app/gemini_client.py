"""
GEMINI API CLIENT: Uses GEMINI_API_KEY / GOOGLE_API_KEY (from env, .env, or runtime Settings)
for:
  - Embeddings: gemini-embedding-001 (768-d MRL) with persistent NumPy .npz disk cache + 100-item batching
  - Multimodal Chat & Vision Captioning: gemini-flash-lite-latest (with fallback to gemini-flash-latest / gemini-3-flash-preview)
Falls back gracefully to fast local mode if offline or key is unset.
"""
import functools
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path

import httpx
import numpy as np
from langchain_core.documents import Document

from .config import GEN_MAX_TOKENS, TOP_K, generation_config

log = logging.getLogger("rag.gemini")
_LAST_ERRORS: list[str] = []


def _note_error(model: str, msg: str) -> None:
    _LAST_ERRORS.append(f"{model}: {msg}")
    del _LAST_ERRORS[:-12]

_RUNTIME_KEY: str = ""
_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_BACKEND_DIR = Path(__file__).resolve().parents[1]
_CACHE_NPZ = _BACKEND_DIR / "data" / "gemini_embed_cache.npz"
_HTTP = httpx.Client(timeout=15.0)
_CACHE_LOCK = threading.Lock()
_EMBED_MEMO: dict[str, list[float]] = {}
_CACHE_LOADED = False
_LAST_SAVE = 0.0
_EMBED_COOLDOWN_UNTIL = 0.0


@functools.lru_cache(maxsize=1)
def _load_dotenv_map() -> dict[str, str]:
    vals: dict[str, str] = {}
    for env_path in (Path(".env"), _BACKEND_DIR / ".env", _BACKEND_DIR.parent / ".env", _BACKEND_DIR.parent.parent / ".env"):
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                val = v.strip().strip('"').strip("'")
                if val and k.strip() not in vals:
                    vals[k.strip()] = val
    return vals


def _cfg(name: str, default: str) -> str:
    return os.getenv(name, "").strip() or _load_dotenv_map().get(name, "").strip() or default


def get_gemini_api_key() -> str:
    if _RUNTIME_KEY:
        return _RUNTIME_KEY
    return _cfg("GEMINI_API_KEY", "") or _cfg("GOOGLE_API_KEY", "")


def set_gemini_api_key(key: str) -> None:
    global _RUNTIME_KEY
    _RUNTIME_KEY = key.strip()


def _chat_model() -> str:
    m = _cfg("GEMINI_MODEL", "gemini-flash-lite-latest")
    return "gemini-flash-lite-latest" if m in {"gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-flash-lite"} else m


def _embed_model() -> str:
    m = _cfg("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    return "gemini-embedding-001" if m == "text-embedding-004" else m


def _embed_dim() -> int:
    try:
        return int(_cfg("GEMINI_EMBED_DIM", "768"))
    except ValueError:
        return 768


def gemini_status() -> dict:
    key = get_gemini_api_key()
    return {
        "configured": bool(key),
        "provider": "gemini" if key else "local-fast-fallback",
        "chat_model": _chat_model(),
        "embed_model": f"{_embed_model()} ({_embed_dim()}d)",
        "cached_vectors": len(_EMBED_MEMO),
        "last_errors": list(_LAST_ERRORS[-4:]),
    }


def _text_key(text: str) -> str:
    return hashlib.sha256(f"{_embed_model()}:{_embed_dim()}:{text}".encode("utf-8", errors="ignore")).hexdigest()


def _ensure_cache_loaded() -> None:
    global _CACHE_LOADED
    if _CACHE_LOADED:
        return
    with _CACHE_LOCK:
        if _CACHE_LOADED:
            return
        if _CACHE_NPZ.is_file():
            try:
                data = np.load(_CACHE_NPZ, allow_pickle=False)
                keys = data["keys"]
                vecs = data["vecs"]
                for k, v in zip(keys.tolist(), vecs.tolist()):
                    _EMBED_MEMO[str(k)] = v
            except Exception:
                pass
        _CACHE_LOADED = True


def _save_cache(force: bool = True) -> None:
    """Rewrites the whole .npz, so query-time calls pass force=False (at most once per 30 s)."""
    global _LAST_SAVE
    with _CACHE_LOCK:
        if not _EMBED_MEMO:
            return
        if not force and time.time() - _LAST_SAVE < 30:
            return
        _LAST_SAVE = time.time()
        _CACHE_NPZ.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(_EMBED_MEMO.keys()), dtype=str)
        vecs = np.asarray(list(_EMBED_MEMO.values()), dtype=np.float32)
        np.savez(_CACHE_NPZ, keys=keys, vecs=vecs)


def embed_texts_gemini(texts: list[str], timeout: float = 20.0) -> list[list[float]] | None:
    key = get_gemini_api_key()
    if not key or not texts:
        return None
    _ensure_cache_loaded()

    model = _embed_model()
    dim = _embed_dim()
    hashes = [_text_key(t[:4000]) for t in texts]
    missing_idx = [i for i, h in enumerate(hashes) if h not in _EMBED_MEMO]

    if missing_idx:
        global _EMBED_COOLDOWN_UNTIL
        import time as _t

        if _t.time() < _EMBED_COOLDOWN_UNTIL:
            return None

        # Gemini batchEmbedContents: batch in 40s, retry transient 503 once, trip cooldown on 429
        for start in range(0, len(missing_idx), 40):
            batch_idxs = missing_idx[start : start + 40]
            reqs = [
                {
                    "model": f"models/{model}",
                    "outputDimensionality": dim,
                    "content": {"parts": [{"text": texts[i][:3500]}]},
                }
                for i in batch_idxs
            ]
            ok = False
            for attempt in range(2):
                try:
                    r = _HTTP.post(
                        f"{_BASE_URL}/models/{model}:batchEmbedContents",
                        params={"key": key},
                        json={"requests": reqs},
                        timeout=timeout,
                    )
                    if r.status_code == 429:
                        _EMBED_COOLDOWN_UNTIL = _t.time() + (3600.0 if "per day" in r.text.lower() else 60.0)
                        _note_error(model, f"HTTP 429 embed quota exceeded")
                        return None
                    if r.status_code == 503 and attempt == 0:
                        _t.sleep(0.5)
                        continue
                    r.raise_for_status()
                    embs = r.json().get("embeddings", [])
                    if len(embs) == len(batch_idxs):
                        for i, emb in zip(batch_idxs, embs):
                            _EMBED_MEMO[hashes[i]] = emb["values"]
                        ok = True
                        break
                except Exception:
                    if attempt == 0:
                        _t.sleep(0.3)
            if ok:
                _save_cache()
            else:
                return None

    return [_EMBED_MEMO[h] for h in hashes]


def embed_query_gemini(text: str, timeout: float = 6.0) -> list[float] | None:
    global _EMBED_COOLDOWN_UNTIL
    key = get_gemini_api_key()
    if not key or not text:
        return None
    _ensure_cache_loaded()
    h = _text_key(text[:4000])
    if h in _EMBED_MEMO:
        return _EMBED_MEMO[h]
    if time.time() < _EMBED_COOLDOWN_UNTIL:
        return None

    model = _embed_model()
    dim = _embed_dim()
    try:
        r = _HTTP.post(
            f"{_BASE_URL}/models/{model}:embedContent",
            params={"key": key},
            json={"model": f"models/{model}", "outputDimensionality": dim, "content": {"parts": [{"text": text[:4000]}]}},
            timeout=timeout,
        )
        if r.status_code == 429:
            _EMBED_COOLDOWN_UNTIL = time.time() + (3600.0 if "per day" in r.text.lower() else 60.0)
            _note_error(model, "HTTP 429 query embed quota exceeded")
            return None
        r.raise_for_status()
        vals = r.json().get("embedding", {}).get("values")
        if vals:
            _EMBED_MEMO[h] = vals
            _save_cache(force=False)
            return vals
    except Exception:
        return None
    return None


def _call_chat_models(
    parts: list[dict],
    system_prompt: str = "",
    history_turns: list[dict] | None = None,
    max_tokens: int = 700,
    timeout: float = 12.0,
) -> str | None:
    key = get_gemini_api_key()
    if not key:
        return None
    candidates = []
    for m in (_chat_model(), "gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3-flash-preview"):
        if m not in candidates:
            candidates.append(m)

    contents: list[dict] = []
    for h in (history_turns or []):
        role = "model" if h.get("role") == "model" else "user"
        txt = str(h.get("text", "")).strip()
        if not txt:
            continue
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append({"text": txt})
        else:
            contents.append({"role": role, "parts": [{"text": txt}]})
    if contents and contents[-1]["role"] == "user":
        contents[-1]["parts"].extend(parts)
    else:
        contents.append({"role": "user", "parts": parts})

    for model in candidates:
        for with_thinking in (True, False):                 # a 400 often means "this model rejects thinkingConfig": retry once without it
            body: dict = {"contents": contents, "generationConfig": generation_config(max_tokens, with_thinking=with_thinking)}
            if system_prompt:
                body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
            try:
                r = _HTTP.post(f"{_BASE_URL}/models/{model}:generateContent", params={"key": key}, json=body, timeout=timeout)
            except Exception as exc:
                _note_error(model, f"request failed: {type(exc).__name__}")
                break
            if r.status_code == 400 and with_thinking and "thinkingConfig" in body["generationConfig"]:
                _note_error(model, "400 with thinkingConfig, retrying without it")
                continue
            if r.status_code != 200:
                _note_error(model, f"HTTP {r.status_code}: {r.text[:120]}")
                break
            cands = r.json().get("candidates", [])
            if cands:
                content = cands[0].get("content", {})
                text = "".join(p.get("text", "") for p in content.get("parts", [])).strip()
                if text:
                    return text
            _note_error(model, "200 but empty candidates")
            break
    log.warning("All Gemini chat models failed: %s", "; ".join(_LAST_ERRORS[-4:]))
    return None


def gemini_summary_scores(query: str, summaries: dict[str, str]) -> dict[str, float]:
    """Compute semantic cosine similarity via gemini-embedding-001 (512d MRL) over doc summaries (cached)."""
    if not get_gemini_api_key() or not summaries:
        return {}
    q_vec = embed_query_gemini(query)
    if not q_vec:
        return {}
    keys = list(summaries.keys())
    texts = [summaries[k] for k in keys]
    doc_vecs = embed_texts_gemini(texts)
    if not doc_vecs:
        return {}
    qv = np.asarray(q_vec, dtype=np.float32)
    qv = qv / (float(np.linalg.norm(qv)) or 1.0)
    dv = np.asarray(doc_vecs, dtype=np.float32)
    norms = np.linalg.norm(dv, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    dv = dv / norms
    sims = dv @ qv
    return {k: round(float(s), 4) for k, s in zip(keys, sims.tolist())}


def caption_image_gemini(image_b64: str, mime_type: str = "image/png", filename: str = "image.png", timeout: float = 6.0) -> str | None:
    if not get_gemini_api_key() or not image_b64:
        return None
    return _call_chat_models(
        [
            {"text": f"Concisely describe the data, labels, numbers, and diagram flow in this image ({filename}) in 2 sentences for RAG search."},
            {"inline_data": {"mime_type": mime_type, "data": image_b64}},
        ],
        max_tokens=140,
        timeout=timeout,
    )


def generate_answer_gemini(
    question: str,
    docs: list[Document],
    system_prompt: str = "",
    human_prompt: str = "",
    history_turns: list[dict] | None = None,
    timeout: float = 12.0,
) -> str | None:
    if not get_gemini_api_key() or not docs:
        return None
    import base64

    parts: list[dict] = []
    ctx_blocks = []
    for d in docs[:TOP_K]:
        src = d.metadata.get("source", "unknown")
        block = f"[Source: {src}]\n{d.page_content[:1400]}"
        tables = d.metadata.get("tables_html") or []
        if tables:
            block += "\nExtracted Tables:\n" + "\n".join(tables[:2])
        ctx_blocks.append(block)
        for img in (d.metadata.get("images") or [])[:2]:
            uri = img.get("data_uri", "")
            url = img.get("url", "")
            if uri.startswith("data:") and ";base64," in uri:
                header, b64 = uri.split(";base64,", 1)
                mime = header.replace("data:", "") or "image/png"
                parts.append({"inline_data": {"mime_type": mime, "data": b64}})
            elif url.startswith("/assets/"):
                asset_file = _BACKEND_DIR / "data" / "assets" / Path(url).name
                if asset_file.is_file():
                    parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(asset_file.read_bytes()).decode()}})

    prompt = human_prompt or (
        "Answer strictly from the 5 reranked context blocks, tables, and images below, preserving exact figures and citing [source].\n\n"
        "Context:\n" + "\n\n---\n\n".join(ctx_blocks) + f"\n\nQuestion: {question}"
    )
    parts.insert(0, {"text": prompt})
    return _call_chat_models(parts, system_prompt=system_prompt, history_turns=history_turns, max_tokens=GEN_MAX_TOKENS, timeout=timeout)


def rewrite_followup_gemini(question: str, history_turns: list[dict], timeout: float = 6.0) -> str | None:
    """Rewrite a follow-up question into a standalone search query using the recent conversation."""
    if not get_gemini_api_key() or not history_turns:
        return None
    convo = "\n".join(f"{'User' if h.get('role') != 'assistant' else 'Assistant'}: {str(h.get('text', ''))[:300]}" for h in history_turns[-6:])
    prompt = (
        "Rewrite the last user question as one standalone search query that names every entity it refers to. "
        "Return ONLY the query, no quotes.\n\n"
        f"Conversation:\n{convo}\n\nLast user question: {question}"
    )
    out = _call_chat_models([{"text": prompt}], max_tokens=80, timeout=timeout)
    return out.strip().strip('"')[:300] if out else None


def llm_rank_gemini(question: str, items: dict[str, str], timeout: float = 8.0) -> list[tuple[str, float]] | None:
    """LLM-based (vectorless) ranking of candidate folders/documents by their summaries. Returns [(key, score)] or None."""
    if not get_gemini_api_key() or not items:
        return None
    listing = "\n".join(f"- {k}: {v[:300]}" for k, v in items.items())
    prompt = (
        "You route questions to the right document folder. Given the question and the candidates below "
        "(key: summary), return a JSON array of up to 5 candidate keys that most likely contain the answer, best first. "
        "Use only keys from the list. Return ONLY the JSON array.\n\n"
        f"Question: {question}\n\nCandidates:\n{listing}"
    )
    out = _call_chat_models([{"text": prompt}], max_tokens=200, timeout=timeout)
    if not out:
        return None
    try:
        start, end = out.index("["), out.rindex("]") + 1
        keys = [k for k in json.loads(out[start:end]) if k in items]
    except Exception:
        return None
    if not keys:
        return None
    ranked = [(k, round(1.0 - 0.1 * i, 2)) for i, k in enumerate(keys)]
    return ranked + [(k, 0.0) for k in items if k not in keys]


def judge_answer_gemini(question: str, answer: str, docs: list, timeout: float = 10.0) -> dict | None:
    """LLM-as-judge: is the answer faithful to the evidence and does it answer the question? Returns a dict or None."""
    if not get_gemini_api_key() or not docs:
        return None
    evidence = "\n\n".join(f"[{d.metadata.get('source', 'unknown')}] {d.page_content[:900]}" for d in docs[:TOP_K])
    prompt = (
        "You are a strict evaluator. Given EVIDENCE, a QUESTION and an ANSWER, decide: "
        "(1) faithful: every claim in the answer is supported by the evidence; "
        "(2) answers_question: the answer addresses what was asked. "
        'Return ONLY JSON like {"faithful": true, "answers_question": true, "issues": ["short note"]}.\n\n'
        f"EVIDENCE:\n{evidence}\n\nQUESTION: {question}\n\nANSWER: {answer}"
    )
    out = _call_chat_models([{"text": prompt}], max_tokens=200, timeout=timeout)
    if not out:
        return None
    try:
        return json.loads(out[out.index("{"): out.rindex("}") + 1])
    except Exception:
        return None
