"""Export conversations and study material (Markdown, PDF, flashcard CSV).

Exports include the cited passages, so they can contain document text. Deleted sources are
exported as "(source deleted)" with no text, matching the retention policy.
"""
from __future__ import annotations

import csv
import html
import io
import re
from datetime import datetime, timezone
from typing import Iterable, Sequence

from .db import Database
from .errors import NotFound
from .models import Citation


def _where(c: Citation) -> str:
    return c.filename + (f", page {c.page}" if c.page else "") + (f", {c.section}" if c.section else "")


def conversation_to_markdown(db: Database, conv_id: int, workspace_name: str = "") -> str:
    rows = db._q("SELECT * FROM conversations WHERE id=?", (conv_id,))
    if not rows:
        raise NotFound(f"Conversation {conv_id} does not exist.")
    title = rows[0]["title"]
    msgs = db.get_messages(conv_id)
    out = [f"# {title}", "", f"*Exported from Cognivault on {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC" + (f" · workspace: {workspace_name}" if workspace_name else "") + "*", ""]
    sources: dict[tuple[int, int], Citation] = {}
    for m in msgs:
        who = "You" if m["role"] == "user" else "Cognivault"
        out += [f"## {who}", "", m["content"].strip(), ""]
        status = m["meta"].get("status")
        if m["role"] == "assistant" and status in ("abstained", "ungrounded"):
            out += [f"> Status: {status}. {m['meta'].get('reason') or ''}".strip(), ""]
        for w in m["meta"].get("warnings", []):
            out += [f"> Warning: {w}", ""]
        if m["citations"]:
            out.append("Sources: " + "; ".join(f"[{c.label}] {_where(c)}" for c in m["citations"]))
            out.append("")
        for c in m["citations"]:
            sources[(m["id"], c.chunk_id)] = c
    if sources:
        out += ["---", "", "## Cited passages", ""]
        for (mid, _), c in sources.items():
            out.append(f"**[{c.label}] {_where(c)}**")
            out.append("")
            if c.deleted:
                out.append("> (source deleted)")
            else:
                out += ["> " + line for line in c.excerpt.strip().splitlines() or [""]]
            out.append("")
    return "\n".join(out).rstrip() + "\n"


_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_ITAL = re.compile(r"(?<!\*)\*(?!\*)(.+?)\*(?!\*)")


def markdown_to_html(md: str) -> str:
    """Tiny converter for the Markdown subset this module produces."""
    parts: list[str] = []
    for block in re.split(r"\n{2,}", md.strip()):
        lines = block.splitlines()
        if not lines:
            continue
        first = lines[0]
        if block.strip() == "---":
            parts.append("<hr/>")
            continue
        esc = [html.escape(x) for x in lines]
        if first.startswith("# "):
            parts.append(f"<h1>{_inline(esc[0][2:])}</h1>")
        elif first.startswith("## "):
            parts.append(f"<h2>{_inline(esc[0][3:])}</h2>")
        elif first.startswith("&gt; "):
            parts.append("<blockquote>" + "<br/>".join(_inline(x[5:]) for x in esc) + "</blockquote>")
        else:
            parts.append("<p>" + "<br/>".join(_inline(x) for x in esc) + "</p>")
    return "\n".join(parts)


def _inline(s: str) -> str:
    return _MD_ITAL.sub(r"<i>\1</i>", _MD_BOLD.sub(r"<b>\1</b>", s))


_CSS = """
body { font-family: sans-serif; font-size: 10pt; color: #182338; }
h1 { font-size: 18pt; color: #101827; } h2 { font-size: 12pt; color: #3D63D1; margin-top: 10pt; }
blockquote { color: #3b475c; margin-left: 10pt; } hr { color: #8290A5; }
"""


def markdown_to_pdf(md: str) -> bytes:
    """Render Markdown (subset) to a multi-page A4 PDF using PyMuPDF (fully local)."""
    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:
        import fitz  # type: ignore

    story = fitz.Story(html=markdown_to_html(md), user_css=_CSS)
    buf = io.BytesIO()
    writer = fitz.DocumentWriter(buf)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (50, 50, -50, -50)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()


# ----------------------------------------------------------------- study exports
def flashcards_to_csv(cards: Iterable[dict]) -> str:
    """CSV with 'front,back' columns (importable into Anki as a basic deck)."""
    buf = io.StringIO()
    w = csv.writer(buf)
    for c in cards:
        src = ", ".join(sorted({f"{x.filename}" + (f" p.{x.page}" if x.page else "") for x in c.get("citations", [])}))
        w.writerow([c["question"], c["answer"] + (f"  (source: {src})" if src else "")])
    return buf.getvalue()


def citations_to_markdown(citations: Sequence[Citation]) -> str:
    out = ["## Sources", ""]
    for c in citations:
        out.append(f"- [{c.label}] {_where(c)}")
    return "\n".join(out) + "\n"
