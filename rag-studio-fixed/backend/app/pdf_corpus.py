"""
PDF CORPUS LOADER: Loads all PDFs in RAG_PDF_DIR using pdfplumber + Unstructured + RapidOCR via ingestion.py
and caches pre-chunked documents + extracted PNG assets on disk.
"""
import hashlib
import json
import os
import re
from pathlib import Path

from unstructured.documents.elements import Title

from .ingestion import build_unstructured_chunks, parse_pdf_multimodal
from .models import Doc

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PDF_DIR = Path(os.getenv("RAG_PDF_DIR", str(DATA_DIR / "pdfs")))
MAX_FIGS = int(os.getenv("MAX_FIGURES_PER_DOC", "15"))
ASSETS_DIR = DATA_DIR / "assets"
CACHE_FILE = DATA_DIR / "ragpratice_cache.json"
CACHE_VERSION = "v3"

# Tenant / Department / Year / RBAC mapping across the 12 PDFs in ragpratice
PDF_CATALOG: dict[str, tuple[str, str, str, str, list[str]]] = {
    "1-s2.0-S1877050925029461-main.pdf": ("acme_capsnet_2025", "acme", "research", "2025", ["employee", "engineering", "manager", "admin"]),
    "2510.26923v1.pdf": ("acme_yolov11_nodule_2025", "acme", "oncology", "2025", ["employee", "engineering", "manager", "admin"]),
    "AI-Powered Lung Cancer Detection- Assessing VGG16 and CNN Architectures for CT Scan Image Classification.pdf": ("acme_vgg16_ct_2025", "acme", "oncology", "2025", ["employee", "engineering", "manager", "admin"]),
    "Deep learning-based approach to diagnose lung cancer using CT-scan images.pdf": ("acme_dl_ct_diagnose_2025", "acme", "oncology", "2025", ["employee", "engineering", "manager", "admin"]),
    "fmed-12-1567119.pdf": ("acme_early_lung_fmed_2025", "acme", "oncology", "2025", ["employee", "engineering", "manager", "admin"]),
    "LungPaper.pdf": ("acme_lung_seg_2024", "acme", "oncology", "2024", ["engineering", "manager", "admin"]),
    "Classi cation of NSCLC subtypes using lung microbiome from resected tissue based on machine learning methods.pdf": ("acme_nsclc_microbiome_2025", "acme", "oncology", "2025", ["hr", "manager", "admin"]),
    "2602.10481v1.pdf": ("acme_prompt_security_2025", "acme", "security", "2025", ["it", "manager", "admin"]),
    "2404.03936v2.pdf": ("globex_sits_review_2024", "globex", "remote_sensing", "2024", ["employee", "engineering", "manager", "admin"]),
    "Assessment of Machine Learning Algorithms for Land Cover Classification in a Complex Mountainous Landscape.pdf": ("globex_ml_landcover_2024", "globex", "remote_sensing", "2024", ["employee", "engineering", "manager", "admin"]),
    "Land-Cover Classification Using Deep Learning with High-Resolution Remote-Sensing Imagery.pdf": ("globex_dl_landcover_2025", "globex", "remote_sensing", "2025", ["employee", "engineering", "manager", "admin"]),
    "Utilizing Sentinel-2 Satellite Imagery for LULC and NDVI Change Dynamics for Gelephu Bhutan.pdf": ("globex_sentinel2_bhutan_2025", "globex", "remote_sensing", "2025", ["manager", "admin"]),
}


def _ingest_single_pdf(pdf_path: Path) -> dict:
    meta = PDF_CATALOG.get(pdf_path.name)
    if meta:
        doc_id, company, dept, year, roles = meta
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", pdf_path.stem.lower()).strip("_")[:36]
        doc_id, company, dept, year, roles = f"acme_{slug}", "acme", "research", "2025", ["employee", "engineering", "manager", "admin"]

    full_text, all_tables, all_images, elements, img_by_tag = parse_pdf_multimodal(
        pdf_path,
        doc_id=doc_id,
        max_figs=MAX_FIGS,
        assets_dir=ASSETS_DIR,
        initial_elements=[Title(text=pdf_path.stem.replace("_", " "))],
    )
    source = f"{company}/{dept}/{year}/{pdf_path.name}"
    partition = f"{company}/{dept}/{year}"
    serialized_chunks = build_unstructured_chunks(
        elements, doc_id, source, company, dept, year, partition, roles, all_images, img_by_tag=img_by_tag,
        max_characters=1200, new_after_n_chars=950, combine_text_under_n_chars=240,
    )
    abs_m = re.search(r"Abstract[:.\s]+(.{120,600})", full_text, re.I | re.S)
    abstract_hint = " ".join(abs_m.group(1).split())[:350] if abs_m else " ".join(full_text.split()[:60])
    raw_bytes = pdf_path.read_bytes()
    return {
        "id": doc_id,
        "filename": pdf_path.name,
        "source": source,
        "company": company,
        "department": dept,
        "year": year,
        "allowed_roles": sorted(roles),
        "summary": f"{pdf_path.stem}. {abstract_hint}"[:450],
        "text": full_text[:25000],
        "tables_html": all_tables,
        "images": all_images,
        "precomputed_chunks": serialized_chunks,
        "file_hash": hashlib.sha256(raw_bytes).hexdigest(),
        "file_size": len(raw_bytes),
    }


def _doc_from_record(d: dict) -> Doc:
    fhash, fsize = d.get("file_hash", ""), int(d.get("file_size", 0))
    if not fhash and (p := PDF_DIR / d["filename"]).is_file():
        b = p.read_bytes()
        fhash, fsize = hashlib.sha256(b).hexdigest(), len(b)
    return Doc(
        id=d["id"], text=d["text"], allowed_roles=set(d["allowed_roles"]), source=d["source"],
        company=d["company"], department=d["department"], year=d["year"], summary=d["summary"],
        filename=d["filename"], tables_html=d["tables_html"], images=d["images"],
        precomputed_chunks=d["precomputed_chunks"], file_hash=fhash, file_size=fsize,
    )


def load_ragpratice_corpus() -> list[Doc]:
    """Load all PDFs from RAG_PDF_DIR using the disk cache + pdfplumber + Unstructured chunks."""
    pdfs = sorted(PDF_DIR.glob("*.pdf")) if PDF_DIR.exists() else []
    if not pdfs:
        return []
    fp = [{"name": p.name, "size": p.stat().st_size, "mtime": int(p.stat().st_mtime)} for p in pdfs]
    if CACHE_FILE.is_file():
        try:
            cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if cached.get("version") == CACHE_VERSION and cached.get("fingerprint") == fp:
                return [_doc_from_record(d) for d in cached["docs"]]
        except Exception:
            pass
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records = [_ingest_single_pdf(p) for p in pdfs]
    CACHE_FILE.write_text(json.dumps({"version": CACHE_VERSION, "fingerprint": fp, "docs": records}), encoding="utf-8")
    return [_doc_from_record(d) for d in records]
