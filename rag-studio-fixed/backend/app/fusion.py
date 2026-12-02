"""Reciprocal Rank Fusion, pure Python (easy to unit test)."""
from collections import defaultdict


def rrf_fuse(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> list[tuple[str, float]]:
    """Merge several ranked lists of ids. Each list votes weight/(k+rank). Returns [(id, score)] best first."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, key in enumerate(ranking):
            scores[key] += w / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
