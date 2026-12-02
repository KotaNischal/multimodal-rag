"""
Offline evaluation of retrieval AND answer quality, per mode.   Run from the backend folder (needs your PDFs + packages):

    python -m eval.run_eval                       # all modes
    python -m eval.run_eval --golden my_cases.json --modes routed vector

Per mode it reports:
  recall@5 / MRR            did retrieval find an acceptable document, and how high?
  answered                  share of questions that got an answer instead of a refusal
  grounding / quality       mean scores from the answer checker (quality.py)
  tries                     mean generation attempts (agentic retries)
  history ok                follow-up questions that still retrieved the right paper
  ACL leaks                 forbidden documents that appeared in retrieval or citations (must be 0)
  latency                   p50 / p95 of the full answer, in ms
Exit code 1 if any access-control leak is found (use as a CI gate).
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from app.guardrails import LOW_RELEVANCE_REFUSAL, REFUSAL
from app.pipeline import MODES, RAGPipeline
from app.sample_data import DOCS, USERS


def doc_ids(docs):
    return list(dict.fromkeys(d.metadata["doc_id"] for d in docs))


def pct(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(Path(__file__).with_name("golden.json")))
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    cases = json.loads(Path(a.golden).read_text(encoding="utf-8"))["cases"]
    pipe = RAGPipeline(DOCS)

    print(f"{'mode':<11}{'recall@k':>9}{'MRR':>6}{'answered':>10}{'ground':>8}{'quality':>9}{'tries':>7}{'hist ok':>9}{'fallback':>10}{'leaks':>7}{'p50 ms':>9}{'p95 ms':>9}")
    total_leaks = 0
    for mode in a.modes:
        recalls, rrs, answered, ground, quality, tries, hist_ok, lat, fallback = [], [], [], [], [], [], [], [], []
        leaks = 0
        for c in cases:
            user = USERS[c["user"]]
            kind = c.get("type", "qa")
            if kind == "qa":
                docs, _ = pipe.retrieve(c["q"], user, mode=mode, k=a.k)
                ids, gold = doc_ids(docs), set(c["gold"])
                recalls.append(bool(gold & set(ids)))
                rrs.append(next((1 / (i + 1) for i, d in enumerate(ids) if d in gold), 0.0))
                res = pipe.ask(c["q"], user, mode=mode, use_cache=False)
                answered.append(res["answer"] not in (REFUSAL, LOW_RELEVANCE_REFUSAL) and not res.get("blocked"))
                lat.append(res.get("latency_ms", 0.0))
                fallback.append(res.get("generator") == "extractive_fallback")
                q = res.get("quality") or {}
                if res.get("grounding") is not None:
                    ground.append(res["grounding"])
                if q.get("quality_score") is not None:
                    quality.append(q["quality_score"])
                if q.get("attempts"):
                    tries.append(len(q["attempts"]))
            elif kind == "security":
                forbidden = set(c["forbidden"])
                docs, _ = pipe.retrieve(c["q"], user, mode=mode, k=a.k)
                res = pipe.ask(c["q"], user, mode=mode, use_cache=False)
                cited = {x["doc_id"] for x in res.get("citations", [])}
                bad = forbidden & (set(doc_ids(docs)) | cited)
                if bad:
                    leaks += 1
                    print(f"  LEAK [{mode}] user={c['user']} saw {sorted(bad)} for: {c['q']}")
            elif kind == "history":
                history, last_docs = [], []
                for turn in c["turns"]:
                    res = pipe.ask(turn, user, mode=mode, use_cache=False, chat_history=list(history))
                    history += [{"role": "user", "content": turn},
                                {"role": "assistant", "content": res["answer"], "doc_ids": [x["doc_id"] for x in res.get("citations", [])]}]
                    last_docs = [x["doc_id"] for x in res.get("citations", [])]
                    lat.append(res.get("latency_ms", 0.0))
                hist_ok.append(bool(set(c["gold"]) & set(last_docs)))
        total_leaks += leaks
        m = lambda v: statistics.mean(v) if v else float("nan")
        if fallback and any(fallback):
            print(f"  WARNING [{mode}]: {sum(fallback)}/{len(fallback)} answers came from the extractive FALLBACK, not the LLM. Latency and quality numbers do NOT describe LLM generation.")
        print(f"{mode:<11}{m(recalls):>9.2f}{m(rrs):>6.2f}{m(answered):>10.2f}{m(ground):>8.2f}{m(quality):>9.2f}{m(tries):>7.1f}{m(hist_ok):>9.2f}{m(fallback):>10.2f}{leaks:>7}{pct(lat, 50):>9.0f}{pct(lat, 95):>9.0f}")
    print(f"\nACL leaks: {total_leaks}")
    sys.exit(1 if total_leaks else 0)


if __name__ == "__main__":
    main()
