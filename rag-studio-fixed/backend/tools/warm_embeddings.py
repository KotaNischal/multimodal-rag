"""
Pre-warm persistent Gemini 512-d chunk & summary vectors into data/gemini_embed_cache.npz.
Respects Google AI Studio free-tier per-minute embedding quota cleanly so startup with
GEMINI_FULL_CORPUS_EMBED=1 hits 100% cache and completes in <1s without 429 drops.

  python tools/warm_embeddings.py
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from app.gemini_client import (
    _BASE_URL,
    _EMBED_MEMO,
    _embed_dim,
    _embed_model,
    _ensure_cache_loaded,
    _save_cache,
    _text_key,
    get_gemini_api_key,
)
from app.pipeline import RAGPipeline
from app.sample_data import DOCS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=35, help="texts per batchEmbedContents call")
    ap.add_argument("--pause", type=float, default=25.0, help="seconds to sleep between free-tier windows")
    a = ap.parse_args()

    key = get_gemini_api_key()
    if not key:
        raise SystemExit("GEMINI_API_KEY is not configured")

    _ensure_cache_loaded()
    pipe = RAGPipeline(DOCS)
    all_texts: list[str] = []
    for d in DOCS:
        all_texts.append(d.summary)
        for ch in pipe.chunks_by_doc[d.id]:
            all_texts.append(ch.page_content)

    # Deduplicate by cache hash while preserving order
    unique_items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for t in all_texts:
        h = _text_key(t[:4000])
        if h not in seen and h not in _EMBED_MEMO:
            seen.add(h)
            unique_items.append((h, t[:3500]))

    print(f"Cached before: {len(_EMBED_MEMO)} | Missing corpus/summary texts: {len(unique_items)}", flush=True)
    if not unique_items:
        return

    model, dim = _embed_model(), _embed_dim()
    client = httpx.Client(timeout=30.0)
    idx = 0
    while idx < len(unique_items):
        batch = unique_items[idx : idx + a.batch]
        reqs = [{"model": f"models/{model}", "outputDimensionality": dim, "content": {"parts": [{"text": txt}]}} for _, txt in batch]
        r = client.post(f"{_BASE_URL}/models/{model}:batchEmbedContents", params={"key": key}, json={"requests": reqs})
        if r.status_code == 429:
            if "per day" in r.text.lower() or "rpd" in r.text.lower():
                raise SystemExit(
                    f"Stopped at {idx}/{len(unique_items)} (cached={len(_EMBED_MEMO)}): "
                    "Google AI Studio Free Tier daily embedding quota (1,000/day) reached. "
                    "Re-run after reset or switch to a billed key, then set GEMINI_FULL_CORPUS_EMBED=1."
                )
            m = re.search(r"retry in (\d+(?:\.\d+)?)s", r.text, re.I)
            wait = (float(m.group(1)) + 2.0) if m else a.pause
            msg = " ".join(r.text.split())[:180]
            print(f"429 rate-limited at {idx}/{len(unique_items)}; waiting {wait:.1f}s ({msg})", flush=True)
            time.sleep(wait)
            continue
        r.raise_for_status()
        embs = r.json().get("embeddings", [])
        if len(embs) != len(batch):
            raise RuntimeError(f"Expected {len(batch)} embeddings, got {len(embs)}")
        for (h, _), emb in zip(batch, embs):
            _EMBED_MEMO[h] = emb["values"]
        _save_cache(force=True)
        idx += len(batch)
        print(f"Warmed {idx}/{len(unique_items)} (total cached={len(_EMBED_MEMO)})", flush=True)
        if idx < len(unique_items):
            time.sleep(a.pause)


if __name__ == "__main__":
    main()
