"""Citation parsing and validation. Citations must map to chunks actually sent to the model."""
from __future__ import annotations

import re

from .models import Citation, Hit
from .textutil import normalize_for_match

_BRACKET = re.compile(r"\[([^\[\]]{1,40})\]")
_LABELS = re.compile(r"^\s*S\d+(?:\s*[,;/]\s*S\d+)*\s*$", re.I)
_QUOTE = re.compile(r"[\"“]([^\"”]{20,400})[\"”]")


def extract_labels(text: str) -> list[str]:
    """All source labels cited in ``text`` in order of first appearance (e.g. ['S2', 'S1'])."""
    seen: dict[str, None] = {}
    for m in _BRACKET.finditer(text):
        inner = m.group(1)
        if _LABELS.match(inner):
            for lab in re.findall(r"S\d+", inner, flags=re.I):
                seen.setdefault(lab.upper(), None)
    return list(seen)


def strip_invalid_labels(text: str, valid: set[str]) -> tuple[str, list[str]]:
    """Remove citation tags that reference labels we never provided."""
    invalid: list[str] = []

    def repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        if not _LABELS.match(inner):
            return m.group(0)
        labs = [x.upper() for x in re.findall(r"S\d+", inner, flags=re.I)]
        good = [x for x in labs if x in valid]
        invalid.extend(x for x in labs if x not in valid)
        return f"[{', '.join(good)}]" if good else ""

    cleaned = _BRACKET.sub(repl, text)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, sorted(set(invalid))


def build_citations(labels: list[str], context: dict[str, Hit], excerpt_chars: int = 1200) -> list[Citation]:
    out: list[Citation] = []
    for lab in labels:
        hit = context.get(lab)
        if hit is None:
            continue
        ch = hit.chunk
        out.append(
            Citation(
                label=lab,
                chunk_id=ch.id,
                document_id=ch.document_id,
                filename=hit.filename,
                page=ch.page,
                section=ch.section,
                excerpt=ch.text[:excerpt_chars],
            )
        )
    return out


def find_unverified_quotes(answer: str, context: dict[str, Hit]) -> list[str]:
    """Quoted spans (>=4 words) in the answer that do not appear in any provided source."""
    haystack = " ".join(normalize_for_match(h.chunk.text) for h in context.values())
    bad: list[str] = []
    for m in _QUOTE.finditer(answer):
        q = m.group(1)
        norm = normalize_for_match(q)
        if len(norm.split()) >= 4 and norm not in haystack:
            bad.append(q)
    return bad
