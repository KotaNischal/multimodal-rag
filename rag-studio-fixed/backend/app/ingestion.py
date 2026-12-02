"""
1. INGESTION: Unstructured multimodal partitioning/chunking + pdfplumber tables + pypdfium2/RapidOCR for scanned PDFs.
"""
import base64
import csv
import html as html_lib
import io
import os
import re
import zipfile
from pathlib import Path

from langchain_core.documents import Document
from unstructured.chunking.title import chunk_by_title
from unstructured.documents.elements import Element, Image as UnstructuredImage, NarrativeText, Table, Title
from unstructured.partition.html import partition_html
from unstructured.partition.text import partition_text

from .gemini_client import caption_image_gemini
from .guardrails import sanitize_html_table
from .models import Doc

os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")
_OCR_ENGINE = None


def parse_hierarchy(file_path: str, default_company: str = "acme") -> tuple[str, str, str]:
    parts = [p for p in Path(file_path).as_posix().split("/") if p and p != "."]
    dirs = parts[:-1]
    year = next((d for d in reversed(dirs) if re.fullmatch(r"20\d{2}", d)), "2025")
    non_year = [d for d in dirs if d != year]
    if len(non_year) >= 2:
        return non_year[-2].lower(), non_year[-1].lower(), year
    if len(non_year) == 1:
        return default_company.lower(), non_year[0].lower(), year
    return default_company.lower(), "general", year


def _get_ocr():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            _OCR_ENGINE = RapidOCR()
        except Exception:
            _OCR_ENGINE = False
    return _OCR_ENGINE or None


def ocr_pil_image(pil_img) -> str:
    engine = _get_ocr()
    if engine is None:
        return ""
    try:
        if pil_img.mode not in ("RGB", "L"):
            pil_img = pil_img.convert("RGB")
        res, _ = engine(pil_img)
        return " ".join(str(row[1]).strip() for row in (res or []) if len(row) >= 2 and str(row[1]).strip())
    except Exception:
        return ""


def ocr_pdf_pages(source: Path | bytes, page_nos: list[int]) -> dict[int, str]:
    if not page_nos or _get_ocr() is None:
        return {}
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except ImportError:
        return {}
    out: dict[int, str] = {}
    try:
        pdf = pdfium.PdfDocument(bytes(source) if isinstance(source, (bytes, bytearray)) else str(source))
        for p_no in page_nos:
            if 1 <= p_no <= len(pdf):
                txt = ocr_pil_image(pdf[p_no - 1].render(scale=2.0).to_pil())
                if txt:
                    out[p_no] = txt
    except Exception:
        return out
    return out


def _plumber_tables_on_page(page, page_no: int) -> list[str]:
    found: list[str] = []
    strict = page.extract_tables() or []
    raw_tables = strict or page.extract_tables(
        {"vertical_strategy": "text", "horizontal_strategy": "lines", "min_words_vertical": 2}
    ) or []
    for tbl in raw_tables:
        rows = [[(c or "").strip() for c in row] for row in tbl if row and any(c for c in row)]
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue
        if not strict and not any(re.search(r"\d", c) for r in rows[1:] for c in r):
            continue
        head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in rows[0])
        body = "".join("<tr>" + "".join(f"<td>{html_lib.escape(c)}</td>" for c in r) + "</tr>" for r in rows[1:40])
        safe = sanitize_html_table(f"<table><caption>Table (Page {page_no})</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
        if safe:
            found.append(safe)
        if len(found) >= 2:
            break
    return found


def _resize_png(raw_img: bytes, max_w: int = 540, min_dim: int = 60) -> bytes | None:
    try:
        from PIL import Image as PILImage

        pil = PILImage.open(io.BytesIO(raw_img))
        w, h = pil.size
        if w < min_dim or h < min_dim:
            return None
        if w > max_w:
            pil = pil.resize((max_w, max(1, int(h * (max_w / w)))))
        if pil.mode not in ("RGB", "RGBA"):
            pil = pil.convert("RGB")
        buf = io.BytesIO()
        pil.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return None


def parse_pdf_multimodal(
    source: Path | bytes,
    doc_id: str = "doc",
    max_figs: int = 25,
    assets_dir: Path | None = None,
    initial_elements: list[Element] | None = None,
) -> tuple[str, list[str], list[dict], list[Element], dict[str, dict]]:
    """Unified PDF parser using pdfplumber (text + tables), pypdf (embedded images), RapidOCR (scanned pages), and Unstructured."""
    import pdfplumber  # type: ignore[import-not-found]
    from pypdf import PdfReader

    elements: list[Element] = list(initial_elements or [])
    tables_html: list[str] = []
    images: list[dict] = []
    img_by_tag: dict[str, dict] = {}
    page_texts: list[str] = []

    raw_bytes = source if isinstance(source, (bytes, bytearray)) else None
    reader = PdfReader(io.BytesIO(raw_bytes) if raw_bytes is not None else str(source))

    with pdfplumber.open(io.BytesIO(raw_bytes) if raw_bytes is not None else str(source)) as pdf:
        raw_texts = [(pg.extract_text(x_tolerance=1.5) or "").strip() for pg in pdf.pages]
        empty = [p_no for p_no, t in enumerate(raw_texts, start=1) if not t]
        ocr_map = ocr_pdf_pages(source, empty) if empty else {}

        for p_no, pl_page in enumerate(pdf.pages, start=1):
            txt = raw_texts[p_no - 1] or ocr_map.get(p_no, "")
            if not txt:
                continue
            page_texts.append(txt)
            for el in partition_text(text=txt):
                el.metadata.page_number = p_no
                elements.append(el)

            for tbl_html in _plumber_tables_on_page(pl_page, p_no):
                tables_html.append(tbl_html)
                t_el = Table(text=" ".join(re.sub(r"<[^>]+>", " ", tbl_html).split()))
                t_el.metadata.text_as_html = tbl_html
                t_el.metadata.page_number = p_no
                elements.append(t_el)

            if p_no <= len(reader.pages) and len(images) < max_figs:
                fig_caps = re.findall(r"(Fig(?:ure)?\.?\s*\d+[^\n]{0,120})", txt)
                for idx, img_obj in enumerate(getattr(reader.pages[p_no - 1], "images", [])):
                    if len(images) >= max_figs:
                        break
                    png = _resize_png(img_obj.data, min_dim=70 if assets_dir else 60)
                    if not png:
                        continue
                    cap = fig_caps[idx] if assets_dir and idx < len(fig_caps) else (
                        caption_image_gemini(base64.b64encode(png).decode(), "image/png", img_obj.name)
                        if not assets_dir else f"Extracted PDF Figure (Page {p_no})"
                    ) or f"PDF page {p_no} figure ({img_obj.name})"
                    fname = f"{doc_id}_p{p_no}_{idx}.png"
                    if assets_dir:
                        assets_dir.mkdir(parents=True, exist_ok=True)
                        (assets_dir / fname).write_bytes(png)
                        fig = {"alt": fname, "caption": cap, "url": f"/assets/{fname}", "page": p_no}
                    else:
                        b64 = base64.b64encode(png).decode()
                        fig = {"alt": img_obj.name or fname, "caption": cap, "data_uri": f"data:image/png;base64,{b64}", "page": p_no}
                    images.append(fig)
                    tag = f"[FIG:{fig['alt']}]"
                    img_by_tag[tag] = fig
                    i_el = UnstructuredImage(text=f"{tag} {cap}")
                    i_el.metadata.page_number = p_no
                    elements.append(i_el)

    return "\n".join(page_texts), tables_html, images, elements, img_by_tag


def build_unstructured_chunks(
    elements: list[Element],
    doc_id: str,
    source: str,
    company: str,
    department: str,
    year: str,
    partition: str,
    allowed_roles: list[str],
    doc_images: list[dict],
    img_by_tag: dict[str, dict] | None = None,
    max_characters: int = 900,
    new_after_n_chars: int = 700,
    combine_text_under_n_chars: int = 180,
) -> list[dict]:
    """Chunk Unstructured Elements with chunk_by_title and preserve table/image/page metadata."""
    raw_chunks = chunk_by_title(
        elements,
        include_orig_elements=True,
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        combine_text_under_n_chars=combine_text_under_n_chars,
        multipage_sections=True,
    )
    img_by_b64 = {img["data_uri"].split(";base64,", 1)[1]: img for img in doc_images if ";base64," in img.get("data_uri", "")}
    tag_map = img_by_tag or {}
    out: list[dict] = []

    for idx, ch in enumerate(raw_chunks):
        orig = getattr(ch.metadata, "orig_elements", None) or [ch]
        categories = sorted({getattr(o, "category", type(o).__name__) for o in orig})
        chunk_tables: list[str] = []
        for candidate in [ch, *orig]:
            raw_t = getattr(getattr(candidate, "metadata", None), "text_as_html", None)
            safe = sanitize_html_table(raw_t) if raw_t else ""
            if safe and safe not in chunk_tables:
                chunk_tables.append(safe)

        chunk_images: list[dict] = []
        for o in orig:
            ob64 = getattr(getattr(o, "metadata", None), "image_base64", None)
            if ob64 and ob64 in img_by_b64 and img_by_b64[ob64] not in chunk_images:
                chunk_images.append(img_by_b64[ob64])
        for tag, fig in tag_map.items():
            if tag in (ch.text or "") and fig not in chunk_images:
                chunk_images.append(fig)
        if not chunk_images and doc_images and (any(c in {"Image", "FigureCaption"} for c in categories) or idx == len(raw_chunks) - 1):
            chunk_images = list(doc_images)

        content_types = ["text"] + (["table"] if chunk_tables else []) + (["image"] if chunk_images else [])
        pages = sorted({getattr(o.metadata, "page_number", None) for o in orig if getattr(o.metadata, "page_number", None)})

        text_val = (ch.text or "").strip()
        for tag in tag_map:
            text_val = text_val.replace(tag, "").strip()
        if not text_val and chunk_tables:
            text_val = " ".join(re.sub(r"<[^>]+>", " ", " ".join(chunk_tables)).split())
        if not text_val and chunk_images:
            text_val = " ".join(i.get("caption", "") for i in chunk_images)
        if not text_val:
            continue

        out.append({
            "page_content": text_val,
            "metadata": {
                "id": f"{doc_id}#{idx}",
                "chunk_index": idx,
                "doc_id": doc_id,
                "source": source,
                "company": company,
                "department": department,
                "year": year,
                "partition": partition,
                "allowed_roles": sorted(allowed_roles),
                "chunker": "unstructured.chunk_by_title",
                "element_type": type(ch).__name__,
                "orig_element_categories": categories,
                "orig_element_count": len(orig),
                "content_types": content_types,
                "tables_html": chunk_tables,
                "images": chunk_images,
                "page_numbers": pages or [1],
            },
        })
    return out


def extract_multimodal(filename: str, raw_bytes: bytes) -> tuple[str, list[str], list[dict], list[Element]]:
    """Extract clean text, sanitized HTML tables, images, and Unstructured Elements."""
    ext = os.path.splitext(filename.lower())[1]
    tables_html: list[str] = []
    images: list[dict] = []
    elements: list[Element] = []

    if ext in {".png", ".jpg", ".jpeg"}:
        mime = "image/png" if ext == ".png" else "image/jpeg"
        b64 = base64.b64encode(raw_bytes).decode()
        from PIL import Image as PILImage

        ocr_txt = ocr_pil_image(PILImage.open(io.BytesIO(raw_bytes)))
        gem_cap = caption_image_gemini(b64, mime, filename)
        caption = " ".join(p for p in (gem_cap, ocr_txt) if p).strip() or f"Uploaded image asset {filename}."
        images.append({"alt": filename, "caption": caption, "data_uri": f"data:{mime};base64,{b64}"})
        return caption, [], images, [UnstructuredImage(text=caption)]

    if ext in {".html", ".htm"}:
        raw_html = raw_bytes.decode("utf-8", errors="replace")
        elements = partition_html(text=raw_html)
        for el in elements:
            if t := getattr(el.metadata, "text_as_html", None):
                if safe := sanitize_html_table(t):
                    tables_html.append(safe)
        for m in re.finditer(r"<img\b([^>]*)>", raw_html, re.I):
            attrs = m.group(1)
            src_m = re.search(r"src=['\"]([^'\"]+)['\"]", attrs, re.I)
            alt_m = re.search(r"alt=['\"]([^'\"]*)['\"]", attrs, re.I)
            if src_m and src_m.group(1).startswith("data:image/"):
                alt = (alt_m.group(1) if alt_m else "Embedded Diagram").strip()
                images.append({"alt": alt, "caption": alt, "data_uri": src_m.group(1)})
        return "\n".join(el.text for el in elements if el.text), tables_html, images, elements

    if ext == ".csv":
        raw_txt = raw_bytes.decode("utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(raw_txt.strip())))
        if rows:
            head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in rows[0])
            body = "".join("<tr>" + "".join(f"<td>{html_lib.escape(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
            if safe_tbl := sanitize_html_table(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"):
                tables_html.append(safe_tbl)
                t_el = Table(text=" ".join(raw_txt.splitlines()[:25]))
                t_el.metadata.text_as_html = safe_tbl
                elements = [Title(text=filename), t_el]
        return raw_txt, tables_html, images, elements

    if ext == ".pdf":
        try:
            text, tables_html, images, elements, _ = parse_pdf_multimodal(raw_bytes, doc_id=Path(filename).stem)
            if not text and images:
                text = " ".join(i["caption"] for i in images)
            return text, tables_html, images, elements
        except Exception as exc:  # do NOT fall through and index raw PDF bytes as text
            raise ValueError(f"Could not parse PDF: {exc}") from exc

    if ext == ".docx":
        try:
            from unstructured.partition.docx import partition_docx

            elements = partition_docx(file=io.BytesIO(raw_bytes))
        except Exception:
            elements = []
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                for name in zf.namelist():
                    if name.startswith("word/media/") and name.lower().endswith((".png", ".jpg", ".jpeg")):
                        mime = "image/png" if name.lower().endswith(".png") else "image/jpeg"
                        b64 = base64.b64encode(zf.read(name)).decode()
                        cap = caption_image_gemini(b64, mime, Path(name).name) or f"DOCX embedded image {Path(name).name}"
                        images.append({"alt": Path(name).name, "caption": cap, "data_uri": f"data:{mime};base64,{b64}"})
        except Exception:
            pass
        for el in elements:
            if t := getattr(el.metadata, "text_as_html", None):
                if safe := sanitize_html_table(t):
                    tables_html.append(safe)
        return "\n".join(el.text for el in elements if el.text), tables_html, images, elements

    raw_txt = raw_bytes.decode("utf-8", errors="replace")
    return raw_txt, tables_html, images, partition_text(text=raw_txt)


def summarize_text(text: str, max_chars: int = 320) -> str:
    sents = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return (" ".join(sents[:3]).strip() or text)[:max_chars]


def shred_to_lc_chunks(doc: Doc) -> list[Document]:
    """Shred a Doc via Unstructured chunk_by_title (or load pre-cached Unstructured PDF chunks)."""
    if doc.precomputed_chunks:
        return [Document(page_content=c["page_content"], metadata=c["metadata"]) for c in doc.precomputed_chunks]

    if doc.raw_html:
        elements = partition_html(text=doc.raw_html)
    else:
        elements = partition_text(text=doc.text)
        for i, tbl_html in enumerate(doc.tables_html):
            t_el = Table(text=" ".join(re.sub(r"<[^>]+>", " ", tbl_html).split()) or f"Structured table {i + 1}")
            t_el.metadata.text_as_html = sanitize_html_table(tbl_html)
            elements.append(t_el)
        for img in doc.images:
            i_el = UnstructuredImage(text=img.get("caption") or img.get("alt") or "Document figure")
            if ";base64," in img.get("data_uri", ""):
                i_el.metadata.image_base64 = img["data_uri"].split(";base64,", 1)[1]
            elements.append(i_el)
    if not elements:
        elements = [NarrativeText(text=doc.text)]

    records = build_unstructured_chunks(
        elements, doc.id, doc.source, doc.company, doc.department, doc.year, doc.partition, sorted(doc.allowed_roles), doc.images
    )
    return [Document(page_content=r["page_content"], metadata=r["metadata"]) for r in records]
