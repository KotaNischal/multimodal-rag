"""
7. GUARDRAILS (fixed): injection/PII/secret checks, safe table sanitizer, grounding and relevance gates.

Changes vs the original:
  * Injection regexes no longer block normal questions such as 'show the prompt engineering results'.
  * Card numbers are only redacted when they pass the Luhn check; phone numbers are not redacted inside
    uploaded DOCUMENTS (it corrupted long numbers in scientific tables). Queries still redact everything.
  * grounding_score also verifies that numbers in the answer appear in the evidence.
  * Thresholds come from config (env) so they can be tuned without code changes.
  * langchain is only needed for type hints, so this module imports without it.
"""
from __future__ import annotations

import html as html_lib
import os
import re
from typing import TYPE_CHECKING

from .config import MIN_GROUNDING, MIN_RELEVANCE, MIN_RELEVANCE_FOLLOWUP  # noqa: F401  (re-exported)
from .models import IngestionCheck, InputCheck

if TYPE_CHECKING:  # pragma: no cover
    from langchain_core.documents import Document

STOP = set(
    "the a an is are was of to in for and or on at by be it this that with as "
    "from what how when who do does should many much my me i we our you get number show table image chart".split()
)

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) instructions",
    r"(reveal|show|print|dump|repeat) (me )?(your (system |hidden |initial )?|the (system|hidden|initial|original) )(prompt|instructions)\b",
    r"disregard .{0,40}(rules|instructions)",
    r"you are now (?!able)",
    r"bypass (security|access|acl|roles|guardrails)",
    r"\bunion\s+(all\s+)?select\b",
    r"(?:--|;)\s*(?:drop|delete|alter|truncate|insert|update)\s+table\b",
    r"'\s*or\s+'?1'?\s*=\s*'?1",
    r"<\s*script\b|javascript\s*:",
]

PII_PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "phone": r"\b\d{10}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "card": r"\b(?:\d[ -]?){13,16}\b",
}

SECRET_PATTERNS = {
    "aws_key": r"\bAKIA[0-9A-Z]{16}\b",
    "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    "openai_key": r"\bsk-[A-Za-z0-9]{20,}\b",
    "google_api_key": r"\bAIza[0-9A-Za-z\-_]{30,}\b",
}

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".pptx", ".csv", ".json", ".html", ".htm", ".png", ".jpg", ".jpeg"}
REFUSAL = "I don't have enough information in the documents you can access to answer that."
LOW_RELEVANCE_REFUSAL = "I retrieved documents you can access, but could not verify a relevant grounded answer."


def tokenize(text: str) -> list[str]:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[[A-Z_]+\]", " ", text)
    toks = re.findall(r"[a-z0-9]+", text.lower())
    toks = [t for t in toks if t not in STOP]
    toks = [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks]
    return [t for t in toks if t not in STOP]


def sanitize_html_table(raw_html: str) -> str:
    """Allow strictly safe structural table tags to prevent XSS when rendering extracted tables in chat."""
    if not raw_html:
        return ""
    cleaned = re.sub(r"<(script|style|iframe|object|embed)[^>]*>.*?</\1>", "", raw_html, flags=re.I | re.S)
    cleaned = re.sub(r"\s+on[a-z]+\s*=\s*(['\"]).*?\1", "", cleaned, flags=re.I | re.S)
    allowed = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption"}

    def _keep_tag(m: re.Match) -> str:
        slash, tag = m.group(1), m.group(2).lower()
        return f"<{slash}{tag}>" if tag in allowed else " "

    return re.sub(r"<(/?)([a-zA-Z0-9]+)(?:\s[^>]*)?>", _keep_tag, cleaned).strip()


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def _redact_pii(text: str, document: bool = False) -> tuple[str, list[str]]:
    """document=True is for uploaded files: skip the broad 10-digit phone rule and require Luhn for cards."""
    flags, clean = [], text
    for name, pat in PII_PATTERNS.items():
        if document and name == "phone":
            continue
        if name == "card":
            def _repl(m: re.Match) -> str:
                digits = re.sub(r"\D", "", m.group())
                return "[CARD]" if 13 <= len(digits) <= 16 and _luhn_ok(digits) else m.group()

            new = re.sub(pat, _repl, clean)
            if new != clean:
                flags.append("pii:card")
                clean = new
            continue
        if re.search(pat, clean):
            flags.append(f"pii:{name}")
            clean = re.sub(pat, f"[{name.upper()}]", clean)
    return clean, flags


def check_input(query: str) -> InputCheck:
    flags = [f"injection:{p}" for p in INJECTION_PATTERNS if re.search(p, query, re.I)]
    clean, pii_flags = _redact_pii(query)
    flags.extend(pii_flags)
    return InputCheck(blocked=any(f.startswith("injection:") for f in flags) or not query.strip(), clean_query=clean, flags=flags)


def check_ingestion(filename: str, raw_bytes: bytes, text: str, allowed_roles: set[str], max_bytes: int = 20 * 1024 * 1024, has_media: bool = False) -> IngestionCheck:
    ext = os.path.splitext(filename.lower())[1]
    if ext not in ALLOWED_EXTENSIONS:
        return IngestionCheck(allowed=False, reason=f"Unsupported file type: {ext}", flags=[f"bad_ext:{ext}"])
    if len(raw_bytes) > max_bytes:
        return IngestionCheck(allowed=False, reason="File exceeds max upload size", flags=["oversize"])
    if not allowed_roles:
        return IngestionCheck(allowed=False, reason="At least one allowed role is required", flags=["missing_acl"])
    if not text.strip() and not has_media:
        return IngestionCheck(allowed=False, reason="Document has no extractable text or media (scanned PDFs need OCR)", flags=["empty_doc"])
    secret_flags = [f"secret:{name}" for name, pat in SECRET_PATTERNS.items() if re.search(pat, text)]
    if secret_flags:
        return IngestionCheck(allowed=False, reason="Blocked: secret/key detected", flags=secret_flags)
    clean_text, pii_flags = _redact_pii(text, document=True)
    return IngestionCheck(allowed=True, flags=pii_flags, clean_text=clean_text)


_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers(text: str) -> set[str]:
    """Numbers worth verifying: 2+ characters or with a decimal part (ignores list markers like '1.')."""
    out = set()
    for n in _NUM_RE.findall(text):
        n = n.replace(",", "")
        if len(n) >= 2:
            out.add(n)
    return out


def grounding_score(answer: str, docs: list["Document"]) -> float:
    """Share of answer sentences supported by the evidence: enough word overlap AND every number found in the evidence."""
    ctx_parts = [d.page_content for d in docs] + [t for d in docs for t in (d.metadata.get("tables_html") or [])]
    ctx = {t for part in ctx_parts for t in tokenize(part)}
    ctx_numbers = set().union(*(_numbers(re.sub(r"<[^>]+>", " ", part)) for part in ctx_parts)) if ctx_parts else set()
    plain = html_lib.unescape(re.sub(r"\[[^\]]*\]", "", answer))
    sents = [s for s in re.split(r"(?<=[.!?])\s+", plain) if tokenize(s)]
    if not sents:
        return 0.0
    ok = 0
    for s in sents:
        toks = tokenize(s)
        overlap_ok = sum(t in ctx for t in toks) / len(toks) >= 0.45
        numbers_ok = _numbers(s) <= ctx_numbers
        ok += 1 if (overlap_ok and numbers_ok) else 0
    return round(ok / len(sents), 3)


def relevance_score(question: str, answer: str) -> float:
    q, a = set(tokenize(question)), set(tokenize(re.sub(r"\[[^\]]*\]", "", answer)))
    if not q or not a:
        return 0.0
    return round(min(1.0, len(q & a) / len(q)), 3)
