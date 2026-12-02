"""
13. CAPACITY MODEL (not a load test):
    Builds a dictionary of 10,000 shard NAMES (company/department/year) and times the shard-pruning lookup.
    No 10M documents are indexed here. The per-stage numbers in SLA_BUDGET_MS are PLANNED BUDGETS, so the
    'planned_budget_within_200ms' flag is true by construction. To claim real scale, load synthetic chunks
    into the production index (e.g. 1M chunks in pgvector) and report measured p50/p95.
"""
import time


TOTAL_DOCS_TARGET = 10_000_000
VIRTUAL_SHARDS = 10_000  # e.g. 200 tenants * 10 departments * 5 years = 10,000 shards
DOCS_PER_SHARD = TOTAL_DOCS_TARGET // VIRTUAL_SHARDS  # 1,000 docs/shard (~5,000 chunks/shard)

SLA_BUDGET_MS = [
    {"stage": "0. L1 Tenant Query Cache Hit", "budget_ms": 1.0, "technique": "SHA-256 (tenant + sorted_roles + query) cache"},
    {"stage": "1. Input Security Guardrails", "budget_ms": 2.0, "technique": "Compiled regex SQLi / injection / PII scan"},
    {"stage": "2. Vectorless Hierarchical Router", "budget_ms": 3.0, "technique": "O(log P) company/dept/year shard pruning (99.98% pruned)"},
    {"stage": "3. Sharded Hybrid Search (Vector + BM25)", "budget_ms": 35.0, "technique": "Partition-isolated HNSW (ef=40) + pre-built shard BM25"},
    {"stage": "4. Cross-Encoder / Cohere Reranker", "budget_ms": 25.0, "technique": "Top-12 candidates -> Top-3 compression"},
    {"stage": "5. Gemini 2.5 Flash Multimodal Gen", "budget_ms": 120.0, "technique": "Streaming Gemini Flash with retrieved chunks, tables & images"},
]


def run_10m_scale_benchmark(sample_company: str = "acme", sample_dept: str = "hr", sample_year: str = "2025") -> dict:
    """Builds a real 10,000-shard metadata directory representing 10M docs and times live shard routing."""
    t_build0 = time.perf_counter()
    depts = [sample_dept, "engineering", "finance", "it", "legal", "ops", "sales", "support", "product", "security"]
    years = [sample_year, "2024", "2023", "2022", "2021"]
    shard_map: dict[str, dict] = {}
    for i in range(VIRTUAL_SHARDS):
        co_idx = (i // 50) % 200
        co = sample_company if co_idx == 0 else f"tenant_{co_idx:03d}"
        dept = depts[i % 10]
        yr = years[(i // 10) % 5]
        key = f"{co}/{dept}/{yr}"
        shard_map[key] = {"shard_id": i, "docs": DOCS_PER_SHARD, "chunks": DOCS_PER_SHARD * 5}
    build_ms = round((time.perf_counter() - t_build0) * 1000, 2)

    # Measure 100 consecutive shard-pruning lookups
    target = f"{sample_company}/{sample_dept}/{sample_year}"
    latencies: list[float] = []
    matched_shards = 0
    for _ in range(100):
        t0 = time.perf_counter()
        company_shards = [k for k in shard_map if k.startswith(f"{sample_company}/")]
        routed = [k for k in company_shards if f"/{sample_dept}/{sample_year}" in k]
        matched_shards = len(routed)
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies.sort()
    p50 = round(latencies[len(latencies) // 2], 4)
    p95 = round(latencies[int(len(latencies) * 0.95)], 4)
    total_budget_ms = sum(x["budget_ms"] for x in SLA_BUDGET_MS if not x["stage"].startswith("0."))
    return {
        "target_documents": TOTAL_DOCS_TARGET,
        "virtual_shards": len(shard_map),
        "docs_per_shard": DOCS_PER_SHARD,
        "routed_shards": matched_shards,
        "pruned_percent": round((1 - matched_shards / len(shard_map)) * 100, 4),
        "shard_map_build_ms": build_ms,
        "measured_route_p50_ms": p50,
        "measured_route_p95_ms": p95,
        "sla_target_ms": 200,
        "planned_e2e_budget_ms": total_budget_ms,
        "kind": "capacity_model",
        "planned_budget_within_200ms": total_budget_ms <= 200,
        "target_key": target,
        "budget_breakdown": SLA_BUDGET_MS,
    }
