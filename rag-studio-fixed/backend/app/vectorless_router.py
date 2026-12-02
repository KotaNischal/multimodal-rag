"""
5. VECTORLESS ROUTER: Walks Company -> Department -> Year hierarchy using only ACL-permitted summaries.
"""
import re
from collections import defaultdict

from .models import Doc, User


def build_hierarchy(docs: dict[str, Doc], user: User) -> dict[str, dict[str, dict[str, dict[str, str]]]]:
    tree: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for d in docs.values():
        if d.company == user.company and (d.allowed_roles & user.roles):
            tree[d.company][d.department][d.year][d.id] = d.summary
    return {c: {dep: dict(yrs) for dep, yrs in deps.items()} for c, deps in tree.items()}


def route_partitions(question: str, docs: dict[str, Doc], user: User, llm_rank_fn, k: int = 2) -> tuple[list[str], list[str]]:
    hierarchy = build_hierarchy(docs, user)
    trace: list[str] = []
    if not hierarchy:
        return [], trace

    q_lower = question.lower()
    companies = list(hierarchy.keys())
    matched_cos = [c for c in companies if re.search(rf"\b{re.escape(c)}\b", q_lower)]
    sel_cos = matched_cos or (companies if len(companies) == 1 else [c for c, s in llm_rank_fn(question, {c: "" for c in companies}) if s > 0][:2] or companies)
    trace.append(f"companies:{','.join(sel_cos)}")

    dept_summaries = {
        f"{c}/{dep}": " ".join(s for docs_yr in yrs.values() for s in docs_yr.values())
        for c in sel_cos
        for dep, yrs in hierarchy[c].items()
    }
    matched_depts = [key for key in dept_summaries if re.search(rf"\b{re.escape(key.split('/')[1])}\b", q_lower)]
    sel_depts = matched_depts or [d for d, s in llm_rank_fn(question, dept_summaries) if s > 0][:2] or list(dept_summaries)
    trace.append(f"departments:{','.join(sel_depts)}")

    years_in_q = re.findall(r"\b(20\d{2})\b", question)
    cand_parts: dict[str, str] = {}
    for cd in sel_depts:
        c, dep = cd.split("/", 1)
        for yr, yr_docs in hierarchy[c][dep].items():
            if years_in_q and yr not in years_in_q:
                continue
            cand_parts[f"{c}/{dep}/{yr}"] = " ".join(yr_docs.values())
    if not cand_parts:
        for cd in sel_depts:
            c, dep = cd.split("/", 1)
            for yr, yr_docs in hierarchy[c][dep].items():
                cand_parts[f"{c}/{dep}/{yr}"] = " ".join(yr_docs.values())

    chosen = [p for p, s in llm_rank_fn(question, cand_parts) if s > 0][:k]
    trace.append(f"partitions:{','.join(chosen)}")
    return chosen, trace
