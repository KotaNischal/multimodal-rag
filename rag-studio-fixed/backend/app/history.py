"""
CHAT HISTORY REFERENCES, pure Python. Resolves follow-ups like "What datasets did it use?" in two ways:
  1. contextualize()  - rewrite the follow-up into a standalone search query (LLM if provided, word heuristic otherwise)
  2. prior_doc_ids()  - remember WHICH documents the previous answer cited so retrieval can favour them
"""
from __future__ import annotations

import re
from typing import Callable

from .guardrails import tokenize

FOLLOWUP_RE = re.compile(r"\b(it|its|they|them|their|this|that|those|these|above|previous|same)\b", re.I)


def is_followup(question: str, chat_history: list[dict] | None) -> bool:
    if not chat_history or not any(m.get("content") for m in chat_history[-6:]):
        return False
    q = question.strip()
    return bool(FOLLOWUP_RE.search(q)) or len(tokenize(q)) <= 4


def contextualize(question: str, chat_history: list[dict] | None = None,
                  rewrite_fn: Callable[[str, list[dict]], str | None] | None = None) -> tuple[str, int]:
    """Return (standalone_query, number_of_history_messages_used)."""
    if not chat_history:
        return question.strip(), 0
    recent = [m for m in chat_history[-6:] if m.get("content")]
    if not recent:
        return question.strip(), 0
    q = question.strip()
    if not is_followup(q, chat_history):
        return q, len(recent)

    if rewrite_fn is not None:
        rewritten = rewrite_fn(q, [{"role": m.get("role", "user"), "text": str(m.get("content", ""))} for m in recent])
        if rewritten:
            return rewritten, len(recent)

    seen, prior_tokens = set(tokenize(q)), []
    ordered = list(reversed([m for m in recent if m.get("role") != "assistant"])) + list(reversed([m for m in recent if m.get("role") == "assistant"]))
    for m in ordered:
        for tok in tokenize(m.get("content", "")):
            if tok not in seen and len(tok) > 2:
                seen.add(tok)
                prior_tokens.append(tok)
            if len(prior_tokens) >= 7:
                break
        if len(prior_tokens) >= 7:
            break
    return (f"{q} ({' '.join(prior_tokens)})" if prior_tokens else q), len(recent)


def prior_doc_ids(chat_history: list[dict] | None) -> list[str]:
    """Documents cited by the most recent assistant turn that cited any (history items carry a 'doc_ids' list)."""
    for m in reversed(chat_history or []):
        if m.get("role") == "assistant" and m.get("doc_ids"):
            return list(dict.fromkeys(m["doc_ids"]))
    return []
