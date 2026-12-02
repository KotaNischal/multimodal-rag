"""
12. SEQUENTIAL FIFO QUEUE WORKER:
    Processes multi-file uploads strictly ONE BY ONE in FIFO order, skipping duplicates
    by inspecting document metadata (company, filename, file_size, sha256) before chunking/embedding.
"""
import hashlib
import queue
import threading
import uuid
from pathlib import Path

from .cache_queue import CacheAndQueue
from .guardrails import check_ingestion
from .ingestion import extract_multimodal, shred_to_lc_chunks, summarize_text
from .models import Doc
from .pipeline import RAGPipeline

_FIFO_QUEUE: queue.Queue[tuple[str, Path, CacheAndQueue, RAGPipeline]] = queue.Queue()
_WORKER_LOCK = threading.Lock()
_WORKER_STARTED = False


def run_upload_job(job_id: str, path: Path, cache: CacheAndQueue, pipeline: RAGPipeline) -> None:
    """Process one upload job cleanly: Metadata Dedup -> Guardrails/Unstructured -> Chunk -> Embed -> Store."""
    job = cache.get_job(job_id)
    if not job:
        return

    raw = path.read_bytes()
    file_size = len(raw)
    file_hash = hashlib.sha256(raw).hexdigest()
    cache.update_job(job_id, file_size=file_size, file_hash=file_hash)

    # Step 2a: Metadata Duplicate Check before expensive chunking/embedding
    dup, match_reason = pipeline.find_duplicate(job["company"], job["filename"], file_size, file_hash)
    if dup is not None:
        pipeline.record_audit("upload_duplicate_skipped", job["user_id"], job["company"], [match_reason, job["filename"]])
        cache.update_job(
            job_id,
            status="skipped",
            step=2,
            duplicate_of=dup.source,
            detail=f"Skipped duplicate ({match_reason}): already exists as {dup.source}",
        )
        return

    # Step 2b: Unstructured multimodal extraction + security guardrails
    cache.update_job(job_id, status="validating", step=2, detail="Unstructured partitioning + guardrail & secret scan")
    text, tables_html, images, _elements = extract_multimodal(job["filename"], raw)
    check = check_ingestion(job["filename"], raw, text, set(job["allowed_roles"]), has_media=bool(tables_html or images))
    if not check.allowed:
        pipeline.record_audit("upload_blocked", job["user_id"], job["company"], check.flags or [check.reason])
        cache.update_job(job_id, status="failed", step=2, detail=check.reason)
        return

    # Step 3: Unstructured chunk_by_title + orig_elements metadata extraction
    doc_id = f"{job['company']}_{job['department']}_{job['year']}_{uuid.uuid4().hex[:6]}"
    raw_html = raw.decode("utf-8", errors="replace") if job["filename"].lower().endswith((".html", ".htm")) else ""
    doc = Doc(
        id=doc_id,
        text=check.clean_text,
        allowed_roles=set(job["allowed_roles"]),
        source=f"{job['company']}/{job['department']}/{job['year']}/{job['filename']}",
        company=job["company"],
        department=job["department"],
        year=job["year"],
        summary=summarize_text(check.clean_text),
        raw_html=raw_html,
        filename=job["filename"],
        tables_html=tables_html,
        images=images,
        file_hash=file_hash,
        file_size=file_size,
    )
    preview = shred_to_lc_chunks(doc)
    cache.update_job(
        job_id,
        status="chunking",
        step=3,
        chunks_total=len(preview),
        tables_count=len(tables_html),
        images_count=len(images),
        detail=f"Unstructured chunk_by_title -> {len(preview)} chunks ({len(tables_html)} tables, {len(images)} images)",
    )

    # Step 4: Embedding conversion
    cache.update_job(job_id, status="embedding", step=4, vector_dim=512, detail=f"Embedding {len(preview)} chunks into shard {doc.partition}")

    # Step 5: Store in sharded Vector + BM25 stores
    indexed = pipeline.add_document(doc)
    cache.update_job(
        job_id,
        status="stored",
        step=5,
        doc_id=doc.id,
        chunks_indexed=len(indexed),
        detail=f"Indexed {len(indexed)} chunks into partition {doc.partition}",
    )


def _worker_loop() -> None:
    while True:
        job_id, path, cache, pipeline = _FIFO_QUEUE.get()
        try:
            run_upload_job(job_id, path, cache, pipeline)
        except Exception as exc:
            cache.update_job(job_id, status="failed", step=2, detail=f"Worker error: {exc}")
        finally:
            _FIFO_QUEUE.task_done()


def _ensure_worker_started() -> None:
    global _WORKER_STARTED
    with _WORKER_LOCK:
        if not _WORKER_STARTED:
            t = threading.Thread(target=_worker_loop, name="rag-upload-fifo-worker", daemon=True)
            t.start()
            _WORKER_STARTED = True


def enqueue_upload_job(job_id: str, path: Path, cache: CacheAndQueue, pipeline: RAGPipeline) -> int:
    """Enqueue an upload job onto the single sequential FIFO worker thread."""
    _ensure_worker_started()
    _FIFO_QUEUE.put((job_id, path, cache, pipeline))
    return _FIFO_QUEUE.qsize()
