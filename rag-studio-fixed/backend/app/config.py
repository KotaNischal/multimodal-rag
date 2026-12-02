"""Central, env-driven settings (no more magic numbers scattered across modules)."""
import os


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


TOP_K = _int("RAG_TOP_K", 5)                          # chunks sent to the generator
GEN_MAX_TOKENS = _int("GEN_MAX_TOKENS", 900)          # was hard-coded 700
THINKING_BUDGET = _int("GEMINI_THINKING_BUDGET", -1)  # -1 = do not send thinkingConfig (some models reject thinkingBudget:0 with HTTP 400)
ROUTER_MODE = os.getenv("ROUTER_MODE", "lexical").lower()   # "lexical" (word overlap) or "llm" (Gemini ranks summaries)
MIN_GROUNDING = _float("RAG_MIN_GROUNDING", 0.45)
MIN_RELEVANCE = _float("RAG_MIN_RELEVANCE", 0.20)
MIN_RELEVANCE_FOLLOWUP = _float("RAG_MIN_RELEVANCE_FOLLOWUP", 0.12)
MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 20)
MAX_BATCH_FILES = _int("MAX_BATCH_FILES", 10)

# ---- answer verification (agentic RAG "grader" loop) ----
AGENTIC_VERIFY = os.getenv("AGENTIC_VERIFY", "1") == "1"        # check each answer and retry if it fails
MAX_RETRIES = _int("AGENTIC_MAX_RETRIES", 2)
QUALITY_LLM_JUDGE = os.getenv("QUALITY_LLM_JUDGE", "0") == "1"   # extra LLM call per answer: faithfulness + relevance verdict


def generation_config(max_tokens: int, with_thinking: bool = True, thinking_budget: int | None = None) -> dict:
    """Body for Gemini 'generationConfig'. thinkingConfig is only sent when a budget >= 0 is configured."""
    budget = THINKING_BUDGET if thinking_budget is None else thinking_budget
    cfg: dict = {"temperature": 0.0, "maxOutputTokens": max_tokens}
    if with_thinking and budget >= 0:
        cfg["thinkingConfig"] = {"thinkingBudget": budget}
    return cfg
