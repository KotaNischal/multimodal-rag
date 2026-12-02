# RAG Studio (fixed)

## Run tests that need nothing installed
    cd backend
    python -m unittest tests.test_fixes_pure tests.test_quality_history -v   # auth, guardrails, cache, fusion, answer checker, chat history

## Run the full app (needs the packages in requirements.txt and your PDFs)
    cd backend
    python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp ../.env.example ../.env       # edit it; for a laptop set APP_ENV=dev and SEED_DEMO_ACCOUNTS=1
    # put your PDFs in backend/data/pdfs  (or set RAG_PDF_DIR)
    uvicorn app.main:app --port 8001
    # integration tests (need the PDFs): python -m unittest tests.test_app -v

## Docker
    cp .env.example .env     # edit
    docker compose up --build        # api on :8001 with Redis

Read CHANGES.md for what was fixed and what is still open.

## Evaluate quality (needs PDFs, packages and a key)
    cd backend
    python -m eval.run_eval                 # retrieval + answer quality + history + ACL leaks, per mode
    python tools/bench_latency.py --user alice --password acme123     # latency against a running server

New settings: AGENTIC_VERIFY (1), AGENTIC_MAX_RETRIES (2), QUALITY_LLM_JUDGE (0). See .env.example.
