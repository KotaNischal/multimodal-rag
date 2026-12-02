# What changed and why

## Security
| Problem found | Fix |
|---|---|
| `/assets/*` served figures from restricted PDFs to anyone | Figures load only through signed, expiring links (`?exp=&sig=`) that the API adds to responses it already authorized. Unsigned/tampered/expired = 403 |
| Any client could send `X-User: dave_admin` | Header auth works only when `ALLOW_HEADER_AUTH=1` (tests) |
| Hard-coded default token secret | `AUTH_TOKEN_SECRET` required when `APP_ENV=prod`; dev uses a random per-process secret |
| Any user could replace the server's Gemini key | `/api/gemini/key` is admin-only |
| Demo accounts + public `/auth/demo-accounts`; anyone could upload | Demo seeding off in prod; bootstrap admin from env; uploads need a role in `UPLOAD_ROLES` |
| Passwords salted with the username, 50k rounds | Random salt per user, 200k rounds, no timing difference for unknown users |
| No upload size cap before reading | Streamed read with `MAX_UPLOAD_MB`, batch cap |
| Evidence text could carry instructions | System prompt rule 6: evidence is untrusted data |
| Injection regex blocked "show the prompt engineering results" | Patterns tightened; tests for both sides |

## Correctness / quality
- Redis was connected but never used -> cache, rate limit and job records now really use Redis when `REDIS_URL` is set.
- Hybrid search ignored the expanded query -> queries are fused with RRF.
- BM25 results were re-sorted by raw word overlap -> real BM25 scores (rank-fusion fallback).
- Grounding now also checks that numbers in the answer appear in the evidence; thresholds are env settings; every response includes a `gating` block (top score, grounding, relevance) so refusals can be diagnosed.
- Follow-up rewriting uses the LLM when a key exists; the heuristic no longer fires on words like "results" or "dataset".
- Routed search that comes back weak widens to all partitions the user may read (`trace.fallback`).
- Optional LLM router (`ROUTER_MODE=llm`) next to the word-overlap router, so you can measure both.
- Failed PDF parse now fails the job instead of indexing raw bytes.
- PII redaction no longer corrupts long numbers in documents (phone rule skipped, cards need Luhn).
- Domain synonyms/vocabulary moved from code to `data/domain_lexicon.json`.
- Query-time embedding no longer rewrites the whole cache file on every call.
- Vector dimension mismatch now logs instead of silently skipping a shard.
- Real table extraction through pdfplumber when installed; figure cap configurable (default 15).
- Removed the fake `time.sleep` progress delays; portable PDF path (`RAG_PDF_DIR`).
- `scale_engine` is labelled a capacity model, not a benchmark of 10M documents.

## Still NOT done (be honest about these)
- The index (vectors, BM25), uploaded documents and the upload queue are still in this process's memory. **Run one replica.** Next step: Postgres + pgvector, files in S3, queue in Redis/SQS.
- The browser stores the token in localStorage; chats are in memory.
- Auth is still a custom HMAC token; on AWS replace with Cognito.
- Table/figure extraction quality depends on the PDFs; scanned PDFs need OCR (Textract).
- The default "vector" search is hashed trigrams unless `GEMINI_FULL_CORPUS_EMBED=1`.

## Added in round 2: answer verification, history references, evaluation
| What | Where | Notes |
|---|---|---|
| Answer quality checker | `app/quality.py` | Grounding (words + numbers), relevance, citation validity (no invented sources), honest-abstention detection, optional LLM judge |
| Agentic verify-and-retry loop | `pipeline._generate_verified` | generate -> grade -> widen search OR regenerate with a stricter prompt -> grade again (max `AGENTIC_MAX_RETRIES`, default 2). Disabled automatically when no LLM key is configured. Report returned as `quality` (with `attempts`) and shown as a "Quality %" badge in the UI |
| LLM judge | `gemini_client.judge_answer_gemini` | Off by default (`QUALITY_LLM_JUDGE=1` adds one LLM call per answer) |
| Chat history references | `app/history.py` + `main.send_msg` | Follow-ups ("What datasets did it use?") are rewritten into standalone queries AND favour the documents the previous answer cited (access control still checked) |
| Offline evaluation | `eval/run_eval.py`, `eval/golden.json` | Per mode: recall@k, MRR, answered rate, grounding, quality, tries, history success, ACL leaks, p50/p95 latency. Exit code 1 on any leak |
| Latency benchmark | `tools/bench_latency.py` | Against a running server |
| Tests | `tests/test_quality_history.py` | 14 more pure tests (28 total with `test_fixes_pure`) |

Already present before my changes: lexical grounding/relevance gates, chat endpoints and history rewriting. The agentic loop, citation validation, history document references and the evaluation script did not exist.

**Not verified here:** everything that needs your packages, PDFs or a Gemini key (the loop with a live model, `run_eval.py`, the UI badge). `golden.json` is a starter built from PDF titles only: replace it with questions you checked in the papers.

## Round 3: silent LLM failure found by your own diagnostic
Your assistant's trace showed the fast latencies were the local extractive fallback: `gemini-flash-lite-latest` rejected `thinkingBudget: 0` (HTTP 400) and the other models returned 429 (quota), so no LLM ever generated the answer.
- `thinkingConfig` is no longer sent by default (`GEMINI_THINKING_BUDGET=-1`); if a model still answers 400, the call is retried once without it.
- Every Gemini failure is recorded (`/api/gemini/status` -> `last_errors`) and logged as a warning.
- Every answer now carries `generator` (`gemini` / `bedrock` / `extractive_fallback`); the UI shows a "Fallback answer (LLM unavailable)" badge and `eval.run_eval` prints the fallback share with a warning. Fallback answers are never retried by the verification loop.
- 429 (quota) is NOT a code bug: check the key's quota/billing in Google AI Studio, or switch model/provider.
- Tests: `tests/test_gemini_retry.py` (fake HTTP client).
