"""Clean FastAPI app for Project 1 (rag-app) on port 8001 — Google Material 3 Multimodal RAG UI."""
import mimetypes
import os
import re
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth_rbac import can_upload, demo_accounts_enabled, directory, issue_token, resolve_user, sign_asset, verify_asset_sig
from .cache_queue import CacheAndQueue
from .config import MAX_BATCH_FILES, MAX_UPLOAD_MB
from .gemini_client import gemini_status, set_gemini_api_key
from .ingestion import parse_hierarchy
from .models import User
from .pdf_corpus import ASSETS_DIR
from .pipeline import RAGPipeline
from .sample_data import DOCS
from .worker import enqueue_upload_job

app = FastAPI(title="RAG Studio App (Unstructured Multimodal + Gemini)", version="2.0.0")
# Ensure .js ES modules and .css always get standard MIME types regardless of Windows registry settings.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")
_DEFAULT_ORIGINS = "http://127.0.0.1:8001,http://localhost:8001,http://127.0.0.1:8002,http://localhost:8002"
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", _DEFAULT_ORIGINS).split(",") if o.strip()],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-User"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


cache = CacheAndQueue(redis_url=os.getenv("REDIS_URL", ""))
pipeline = RAGPipeline(DOCS, cache=cache)
chats: dict[str, dict] = {}
messages: dict[str, list[dict]] = {}
uploads_dir = Path("./data/uploads")


MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


def _sign_urls(x):
    """Return a copy of a response payload where every /assets/ figure URL is replaced by a short-lived signed URL.
    (Cached results keep the raw URL; links are signed per request, after the cache.)"""
    if isinstance(x, dict):
        return {k: (sign_asset(Path(v).name) if k == "url" and isinstance(v, str) and v.startswith("/assets/") and "?" not in v else _sign_urls(v))
                for k, v in x.items()}
    if isinstance(x, list):
        return [_sign_urls(i) for i in x]
    return x


async def _read_limited(f: UploadFile) -> bytes:
    buf = bytearray()
    while chunk := await f.read(1024 * 1024):
        buf.extend(chunk)
        if len(buf) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_MB} MB limit")
    return bytes(buf)


def _require_uploader(u: User) -> None:
    if not can_upload(u):
        raise HTTPException(status_code=403, detail="Your role may not upload documents")


def _require_user(authorization: str | None, x_user: str | None) -> User:
    u = resolve_user(authorization, x_user)
    if not u:
        raise HTTPException(status_code=401, detail="Authentication required")
    return u


def _normalize_doc_roles(raw_roles: list[str], fallback: str) -> list[str]:
    roles = {r.strip().lower() for item in raw_roles for r in item.split(",") if r.strip()} or {fallback}
    if roles != {"admin"}:
        roles.update({"manager", "admin"})
    return sorted(roles)


class LoginReq(BaseModel):
    username_or_email: str
    password: str


class AskReq(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["vector", "vectorless", "routed"] = "routed"
    scan_type: Literal["hybrid_rrf", "vector_only", "mmr"] = "hybrid_rrf"
    chat_history: list[dict] | None = None


class ChatReq(BaseModel):
    title: str = "New Chat"


class GeminiKeyReq(BaseModel):
    api_key: str = Field(min_length=0, max_length=256)


@app.get("/health")
def health():
    return {"status": "ok", "docs": len(pipeline.docs), "gemini": gemini_status()}


@app.get("/api/gemini/status")
def api_gemini_status():
    return gemini_status()


@app.post("/api/gemini/key")
def api_gemini_set_key(req: GeminiKeyReq, authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    if u.primary_role != "admin":
        pipeline.record_audit("gemini_key_denied", u.id, u.company, ["not_admin"])
        raise HTTPException(status_code=403, detail="Admin only")
    set_gemini_api_key(req.api_key)
    cache.bump_version()
    return gemini_status()


@app.get("/auth/demo-accounts")
def demo_accounts():
    return {"accounts": directory.demo_accounts() if demo_accounts_enabled() else []}


@app.post("/auth/login")
def login(req: LoginReq):
    u = directory.authenticate(req.username_or_email, req.password)
    if not u:
        pipeline.record_audit("login_failed", req.username_or_email, "unknown", ["bad_credentials"])
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"token": issue_token(u), "user": {"id": u.id, "display_name": u.display_name, "company": u.company, "primary_role": u.primary_role, "roles": sorted(u.roles)}}


@app.get("/auth/me")
def me(authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    return {"user": {"id": u.id, "display_name": u.display_name, "company": u.company, "primary_role": u.primary_role, "roles": sorted(u.roles)}}


@app.post("/ask")
def ask(req: AskReq, authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    if not cache.allow_request(u.id):
        pipeline.record_audit("rate_limited", u.id, u.company, ["rate_limit"])
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    return _sign_urls(pipeline.ask(req.question, u, mode=req.mode, scan_type=req.scan_type, chat_history=req.chat_history))


@app.get("/chats")
def list_chats(authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    return {"chats": sorted((c for c in chats.values() if c["user_id"] == u.id), key=lambda c: -c["updated_at"])}


@app.post("/chats")
def create_chat(req: ChatReq, authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    cid = uuid.uuid4().hex[:10]
    chats[cid] = {"id": cid, "user_id": u.id, "title": req.title[:60], "updated_at": time.time()}
    messages[cid] = []
    return chats[cid]


@app.get("/chats/{cid}")
def get_chat(cid: str, authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    c = chats.get(cid)
    if not c or c["user_id"] != u.id:
        raise HTTPException(status_code=404, detail="Not found")
    return _sign_urls({**c, "messages": messages[cid]})


@app.post("/chats/{cid}/messages")
def send_msg(cid: str, req: AskReq, authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    c = chats.get(cid)
    if not c or c["user_id"] != u.id:
        raise HTTPException(status_code=404, detail="Not found")
    if not cache.allow_request(u.id):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    history = [
        {"role": m["role"], "content": m["content"],
         "doc_ids": [c["doc_id"] for c in ((m.get("metadata") or {}).get("citations") or [])]}   # lets follow-ups favour the cited papers
        for m in messages[cid][-6:]
    ]
    messages[cid].append({"role": "user", "content": req.question})
    res = pipeline.ask(req.question, u, mode=req.mode, scan_type=req.scan_type, chat_history=history)
    messages[cid].append({"role": "assistant", "content": res["answer"], "metadata": res})
    c["updated_at"] = time.time()
    return _sign_urls(res)


@app.get("/library")
def get_library(authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    docs = [j for j in cache.list_jobs() if j["company"] == u.company and (j["user_id"] == u.id or set(j["allowed_roles"]) & u.roles)]
    return {"company": u.company, "documents": docs}


@app.get("/documents/{doc_id}")
def get_doc(doc_id: str, chunk_id: str | None = None, authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    d = pipeline.get_document_for_user(doc_id, u)
    if not d:
        raise HTTPException(status_code=404, detail="Not found or access denied")
    return _sign_urls({
        "id": d.id,
        "source": d.source,
        "partition": d.partition,
        "allowed_roles": sorted(d.allowed_roles),
        "highlighted_chunk_id": chunk_id,
        "chunks": [
            {
                "id": c.metadata["id"],
                "text": c.page_content,
                "chunker": c.metadata.get("chunker", "unstructured.chunk_by_title"),
                "element_type": c.metadata.get("element_type", "CompositeElement"),
                "content_types": c.metadata.get("content_types", ["text"]),
                "orig_element_categories": c.metadata.get("orig_element_categories", []),
                "tables_html": c.metadata.get("tables_html", []),
                "images": c.metadata.get("images", []),
            }
            for c in pipeline.chunks_by_doc[d.id]
        ],
    })


def _queue_one_upload(u: User, safe_name: str, raw: bytes, department: str, year: str, allowed_roles: list[str], pos: int) -> dict:
    _, inf_dep, inf_yr = parse_hierarchy(safe_name, u.company)
    dep = re.sub(r"[^a-z0-9_-]", "", (department or inf_dep).lower()) or "general"
    yr = re.sub(r"[^0-9]", "", year or inf_yr) or "2025"
    roles = _normalize_doc_roles(allowed_roles, u.primary_role)
    jid = uuid.uuid4().hex[:10]
    target = (uploads_dir / u.company / dep / yr / f"{jid}_{safe_name}").resolve()
    if not target.is_relative_to(uploads_dir.resolve()):
        raise HTTPException(status_code=400, detail="Invalid filename")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    job = cache.save_job({
        "id": jid,
        "user_id": u.id,
        "filename": safe_name,
        "company": u.company,
        "department": dep,
        "year": yr,
        "allowed_roles": roles,
        "file_size": len(raw),
        "queue_pos": pos,
        "status": "queued",
        "step": 1,
        "detail": f"Queued (#{pos}) for sequential FIFO ingestion",
        "created_at": time.time(),
    })
    enqueue_upload_job(jid, target, cache, pipeline)
    return job


@app.post("/documents/upload")
async def upload_doc(
    file: UploadFile = File(...),
    department: str = Form(default="hr"),
    year: str = Form(default="2025"),
    allowed_roles: list[str] = Form(default=["employee"]),
    authorization: str | None = Header(default=None),
    x_user: str | None = Header(default=None),
):
    u = _require_user(authorization, x_user)
    _require_uploader(u)
    raw = await _read_limited(file)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path((file.filename or "upload.txt").replace("\\", "/")).name)
    return _queue_one_upload(u, safe_name, raw, department, year, allowed_roles, 1)


@app.post("/documents/upload-batch")
async def upload_docs_batch(
    files: list[UploadFile] = File(...),
    department: str = Form(default="hr"),
    year: str = Form(default="2025"),
    allowed_roles: list[str] = Form(default=["employee"]),
    authorization: str | None = Header(default=None),
    x_user: str | None = Header(default=None),
):
    u = _require_user(authorization, x_user)
    _require_uploader(u)
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"At most {MAX_BATCH_FILES} files per batch")
    jobs: list[dict] = []
    for idx, f in enumerate(files, start=1):
        raw = await _read_limited(f)
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path((f.filename or f"upload_{idx}.txt").replace("\\", "/")).name)
        jobs.append(_queue_one_upload(u, safe_name, raw, department, year, allowed_roles, idx))
    return {"queued": len(jobs), "jobs": jobs}


@app.get("/jobs")
def list_user_jobs(authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    return {"jobs": [j for j in cache.list_jobs() if j["user_id"] == u.id][:25]}


@app.get("/jobs/{jid}")
def get_job(jid: str, authorization: str | None = Header(default=None), x_user: str | None = Header(default=None)):
    u = _require_user(authorization, x_user)
    j = cache.get_job(jid)
    if not j or j["user_id"] != u.id:
        raise HTTPException(status_code=404, detail="Job not found")
    return j


@app.get("/assets/{filename}", include_in_schema=False)
def serve_asset(filename: str, exp: int = 0, sig: str = ""):
    if not verify_asset_sig(Path(filename).name, exp, sig):
        raise HTTPException(status_code=403, detail="Invalid or expired asset link")
    target = (ASSETS_DIR / Path(filename).name).resolve()
    if not target.is_relative_to(ASSETS_DIR.resolve()) or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(target, media_type="image/png")


@app.get("/", include_in_schema=False)
def ui():
    """Serve the modular React 18 SPA entrypoint."""
    index_file = FRONTEND_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file, media_type="text/html")
    return HTMLResponse("<h1>RAG Studio</h1><p>Frontend not found.</p>", status_code=404)
