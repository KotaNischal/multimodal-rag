"""Corpus entrypoint loading the research PDFs found in RAG_PDF_DIR (default backend/data/pdfs)."""
from .auth_rbac import directory
from .models import Doc
from .pdf_corpus import load_ragpratice_corpus

DOCS: list[Doc] = load_ragpratice_corpus()
USERS = {a["username"]: directory.get(a["username"]) for a in directory.demo_accounts()}
