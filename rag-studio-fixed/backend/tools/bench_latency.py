"""
Measure latency per mode against a RUNNING server (standard library only).

  python tools/bench_latency.py --base http://localhost:8001 --user alice --password acme123 --runs 3

Reports, per mode: cold requests (cache miss) and cached requests separately, with p50/p95 of
total latency_ms, retrieval_ms and generation_ms as returned by the API. Use your own questions with --questions file.txt.
"""
import argparse
import json
import statistics
import urllib.request

DEFAULT_QUESTIONS = [
    "YOLOv11 curriculum learning lung nodule detection",
    "protecting context and prompts deterministic security",
    "what accuracy did the VGG16 CT scan classifier reach",
    "which datasets were used for land cover classification",
    "how does Sentinel-2 imagery help NDVI change analysis",
]
MODES = ["vector", "vectorless", "routed"]


def post(url, payload, token=None):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def pct(values, p):
    if not values:
        return float("nan")
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8001")
    ap.add_argument("--user", required=True)
    ap.add_argument("--password", required=True)
    ap.add_argument("--runs", type=int, default=3, help="times each question is asked per mode (first = cold, rest = cached)")
    ap.add_argument("--questions", help="text file, one question per line")
    a = ap.parse_args()
    questions = [q.strip() for q in open(a.questions, encoding="utf-8") if q.strip()] if a.questions else DEFAULT_QUESTIONS
    token = post(f"{a.base}/auth/login", {"username_or_email": a.user, "password": a.password})["token"]

    print(f"{'mode':<11}{'kind':<8}{'n':>3}{'total p50':>11}{'total p95':>11}{'retr p50':>10}{'gen p50':>9}")
    for mode in MODES:
        cold, warm = [], []
        for q in questions:
            for i in range(a.runs):
                res = post(f"{a.base}/ask", {"question": q, "mode": mode}, token)
                (warm if res.get("cache_hit") else cold).append(res)
        for kind, rows in (("cold", cold), ("cached", warm)):
            if not rows:
                continue
            tot = [r["latency_ms"] for r in rows if "latency_ms" in r]
            ret = [r["retrieval_ms"] for r in rows if "retrieval_ms" in r]
            gen = [r["generation_ms"] for r in rows if "generation_ms" in r]
            print(f"{mode:<11}{kind:<8}{len(rows):>3}{pct(tot, 50):>11.1f}{pct(tot, 95):>11.1f}"
                  f"{(statistics.median(ret) if ret else float('nan')):>10.1f}{(statistics.median(gen) if gen else float('nan')):>9.1f}")
    print("\nAll values in milliseconds. 'cold' = cache miss (full pipeline); 'cached' = answer cache hit.")


if __name__ == "__main__":
    main()
