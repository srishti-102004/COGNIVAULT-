"""Document ingestion: PDF, DOCX, TXT/MD, CSV, XLSX -> located text sections.

Safety notes
------------
* Only an explicit extension allow-list is accepted; files are never executed.
* The original filename is used for display only (sanitised). Stored copies are named
  by content hash, so a hostile filename can never cause path traversal.
* XLSX is read with openpyxl (values only, no macros, no formula evaluation).
"""
from __future__ import annotations

import hashlib
import io
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .errors import IngestError
from .models import Section
from .textutil import clean_text

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx"}
ROWS_PER_BLOCK = 15
MAX_TABLE_ROWS = 100_000
MAX_CELL_CHARS = 500


@dataclass
class ExtractResult:
    sections: list[Section]
    n_pages: Optional[int] = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_display_name(name: str) -> str:
    base = os.path.basename(name.replace("\\", "/"))
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip()
    return base[:200] or "unnamed"


def extension_of(name: str) -> str:
    return Path(safe_display_name(name)).suffix.lower()


def validate_upload(name: str, size: int, max_mb: int) -> str:
    ext = extension_of(name)
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestError(
            f"Unsupported file type {ext or '(none)'!r}. Supported: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
        )
    if size <= 0:
        raise IngestError("The file is empty.")
    if size > max_mb * 1024 * 1024:
        raise IngestError(f"File is {size / 1048576:.1f} MB; the limit is {max_mb} MB (see Settings).")
    return ext


def extract(data: bytes, filename: str) -> ExtractResult:
    """Extract text sections from raw file bytes."""
    ext = extension_of(filename)
    try:
        if ext == ".pdf":
            res = _extract_pdf(data)
        elif ext == ".docx":
            res = _extract_docx(data)
        elif ext in (".txt", ".md"):
            res = _extract_text(data, markdown=(ext == ".md"))
        elif ext == ".csv":
            res = _extract_csv(data)
        elif ext == ".xlsx":
            res = _extract_xlsx(data)
        else:  # pragma: no cover - guarded by validate_upload
            raise IngestError(f"Unsupported file type {ext!r}")
    except IngestError:
        raise
    except Exception as exc:  # corrupt files raise many different library errors
        raise IngestError(f"Could not read {safe_display_name(filename)!r}: {exc}") from exc

    res.sections = [s for s in (Section(text=clean_text(s.text), page=s.page, label=s.label) for s in res.sections) if s.text]
    if not res.sections:
        hint = " It may be a scanned document; OCR is not included." if ext == ".pdf" else ""
        raise IngestError(f"No extractable text found in {safe_display_name(filename)!r}.{hint}")
    return res


# ----------------------------------------------------------------------------- PDF
def _extract_pdf(data: bytes) -> ExtractResult:
    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:  # older PyMuPDF
        import fitz  # type: ignore

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        if doc.needs_pass:
            raise IngestError("The PDF is password-protected.")
        sections = [
            Section(text=page.get_text("text"), page=i, label=f"Page {i}")
            for i, page in enumerate(doc, start=1)
        ]
        return ExtractResult(sections=sections, n_pages=len(sections))
    finally:
        doc.close()


# ---------------------------------------------------------------------------- DOCX
def _extract_docx(data: bytes) -> ExtractResult:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(io.BytesIO(data))
    sections: list[Section] = []
    heading: Optional[str] = None
    buf: list[str] = []

    def flush() -> None:
        if buf:
            sections.append(Section(text="\n".join(buf), label=heading))
            buf.clear()

    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            if style.startswith("Heading") or style == "Title":
                flush()
                heading = text
            buf.append(text)
        elif tag == "tbl":
            table = Table(child, doc)
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    buf.append(" | ".join(cells))
    flush()
    return ExtractResult(sections=sections)


# ------------------------------------------------------------------------ TXT / MD
def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(enc)
        except UnicodeError:
            continue
    return data.decode("cp1252", errors="replace")


def _extract_text(data: bytes, markdown: bool) -> ExtractResult:
    text = _decode(data)
    if not markdown:
        return ExtractResult(sections=[Section(text=text, label=None)])
    sections: list[Section] = []
    heading: Optional[str] = None
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*\S)\s*$", line)
        if m:
            if buf:
                sections.append(Section(text="\n".join(buf), label=heading))
                buf = []
            heading = m.group(1)
        buf.append(line)
    if buf:
        sections.append(Section(text="\n".join(buf), label=heading))
    return ExtractResult(sections=sections)


# ----------------------------------------------------------------- CSV / XLSX tables
def _table_sections(df, sheet: Optional[str]) -> list[Section]:
    df = df.fillna("").astype(str)
    cols = [str(c).strip() or f"column_{i + 1}" for i, c in enumerate(df.columns)]
    if len(df) > MAX_TABLE_ROWS:
        raise IngestError(f"Table has {len(df):,} rows; the limit is {MAX_TABLE_ROWS:,}.")
    out: list[Section] = []
    header = "Columns: " + ", ".join(cols)
    for start in range(0, len(df), ROWS_PER_BLOCK):
        block = df.iloc[start : start + ROWS_PER_BLOCK]
        lines = [header]
        for offset, (_, row) in enumerate(block.iterrows(), start=start + 1):
            cells = [
                f"{c}={v[:MAX_CELL_CHARS]}" for c, v in zip(cols, row.tolist()) if v.strip()
            ]
            if cells:
                lines.append(f"Row {offset}: " + "; ".join(cells))
        if len(lines) > 1:
            where = f"rows {start + 1}-{start + len(block)}"
            label = f"{sheet} {where}" if sheet else where.capitalize()
            out.append(Section(text="\n".join(lines), label=label))
    return out


def _extract_csv(data: bytes) -> ExtractResult:
    import pandas as pd

    text = _decode(data)
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, sep=None, engine="python")
    return ExtractResult(sections=_table_sections(df, None))


def _extract_xlsx(data: bytes) -> ExtractResult:
    import pandas as pd

    sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=str, keep_default_na=False, engine="openpyxl")
    sections: list[Section] = []
    for name, df in sheets.items():
        sections.extend(_table_sections(df, str(name)))
    return ExtractResult(sections=sections, n_pages=len(sheets))
