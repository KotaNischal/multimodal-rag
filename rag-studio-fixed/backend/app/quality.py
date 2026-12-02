"""
ANSWER QUALITY CHECKER (the "grader" step of agentic RAG). Pure Python, no network.

judge_answer() scores one generated answer on:
  * grounding   - every sentence supported by the evidence, numbers included
  * relevance   - the answer actually addresses the question
  * citations   - cited [source] paths exist in the retrieved evidence (no invented sources)
  * optional LLM judge verdict (faithful? answers the question?)
and returns a verdict: "pass", "retry" (fixable) or "abstain" (the model honestly said it does not know).

plan_repair() picks the next repair action for the retry loop: widen the search, or regenerate with a stricter prompt.
"""
from __future__ import annotations

import re
from typing import Callable

from .config import MIN_GROUNDING, MIN_RELEVANCE, MIN_RELEVANCE_FOLLOWUP
from .guardrails import grounding_score, relevance_score

ABSTAIN_RE = re.compile(
    r"(insufficient (evidence|information)|(not|n't|no)\s+(\w+\s+){0,3}(enough|sufficient)\s+(information|evidence)|"
    r"(cannot|can't|could not|couldn't|unable to) (find|determine|answer)|no (relevant )?information|"
    r"(does|do|did) not (contain|provide|include|mention|specify|report|state)|not (mentioned|provided|specified|reported) in)", re.I)
CITE_RE = re.compile(r"\[([^\[\]]+)\]")

STRICT_INSTRUCTION = (
    "REVISION REQUEST: your previous answer was not fully supported by the evidence. Use only facts, numbers and names "
    "that appear verbatim in the evidence blocks. Cite every claim with the exact source path in square brackets. "
    "If the evidence does not contain the answer, say so plainly instead of guessing."
)


def extract_citations(answer: str) -> list[str]:
    return [m.strip() for m in CITE_RE.findall(answer)]


def judge_answer(question: str, corrected_question: str, answer: str, docs: list, *, has_history: bool = False,
                 llm_judge: Callable[[str, str, list], dict | None] | None = None) -> dict:
    sources = {d.metadata.get("source", "") for d in docs}
    refs = extract_citations(answer)
    path_like = [r for r in refs if "/" in r or r.lower().endswith((".pdf", ".docx", ".txt", ".html"))]
    valid = sorted({r for r in path_like if r in sources})
    fabricated = sorted({r for r in path_like if r not in sources})

    grounding = grounding_score(answer, docs)
    relevance = max(relevance_score(question, answer), relevance_score(corrected_question, answer))
    rel_floor = MIN_RELEVANCE_FOLLOWUP if has_history else MIN_RELEVANCE

    report = {"grounding": grounding, "relevance": relevance, "relevance_floor": rel_floor,
              "valid_citations": valid, "fabricated_citations": fabricated, "issues": [], "llm_judge": None}

    if len(answer) < 400 and ABSTAIN_RE.search(answer) and not re.search(r"\d{2,}", answer):   # honest "I don't know" (no figures claimed): never retry or punish
        report.update(verdict="abstain", quality_score=None)
        return report

    issues = report["issues"]
    if grounding < MIN_GROUNDING:
        issues.append("ungrounded")
    if relevance < rel_floor:
        issues.append("low_relevance")
    if not valid:
        issues.append("no_valid_citation")
    if fabricated:
        issues.append("fabricated_citation")
    if llm_judge is not None:
        verdict = llm_judge(question, answer, docs)
        report["llm_judge"] = verdict
        if verdict:
            if verdict.get("faithful") is False:
                issues.append("llm_unfaithful")
            if verdict.get("answers_question") is False:
                issues.append("llm_off_topic")

    citation_ok = bool(valid) and not fabricated
    report["quality_score"] = round((grounding + (0.0 if "low_relevance" in issues else 1.0) + (1.0 if citation_ok else 0.0)) / 3, 3)
    report["verdict"] = "pass" if not issues else "retry"
    return report


def plan_repair(issues: list[str], tried: set[str]) -> str | None:
    """Next repair action: 'widen' (search every partition, one more chunk) or 'strict' (regenerate with a stricter prompt)."""
    if "low_relevance" in issues and "widen" not in tried:
        return "widen"
    if any(i in issues for i in ("ungrounded", "fabricated_citation", "no_valid_citation", "llm_unfaithful")) and "strict" not in tried:
        return "strict"
    if "widen" not in tried:
        return "widen"
    return None
