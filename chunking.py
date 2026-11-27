"""Sentence/paragraph-aware chunking that preserves page and section metadata."""
from __future__ import annotations

from .errors import CognivaultError
from .models import ChunkDraft, Section

_TAIL_TOLERANCE = 1.2  # a short tail is merged into the previous chunk (<= 1.2 x size)


def _find_break(text: str, lo: int, hi: int) -> int:
    """Best split point in text[lo:hi]: paragraph > line > sentence > space. -1 if none."""
    for sep, keep in (("\n\n", 2), ("\n", 1), (". ", 2), ("? ", 2), ("! ", 2), ("; ", 2), (" ", 1)):
        i = text.rfind(sep, lo, hi)
        if i != -1:
            return i + keep
    return -1


def chunk_text(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) character spans covering ``text`` with overlap."""
    if size < 50:
        raise CognivaultError("chunk size must be at least 50 characters")
    if not 0 <= overlap <= size // 2:
        raise CognivaultError("overlap must be between 0 and half the chunk size")
    n = len(text)
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < n:
        end = min(pos + size, n)
        if end < n:
            if n - end <= size * (_TAIL_TOLERANCE - 1):
                end = n  # absorb a tiny tail instead of emitting a near-duplicate chunk
            else:
                cut = _find_break(text, pos + int(size * 0.6), end)
                if cut > pos:
                    end = cut
        # trim whitespace but remember real offsets
        s, e = pos, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
        if end >= n:
            break
        nxt = max(end - overlap, pos + 1)
        # do not start mid-word
        while 0 < nxt < end and not text[nxt - 1].isspace():
            nxt += 1
        pos = nxt if nxt > pos else end
    return spans


def chunk_sections(sections: list[Section], size: int, overlap: int) -> list[ChunkDraft]:
    drafts: list[ChunkDraft] = []
    for sec in sections:
        for s, e in chunk_text(sec.text, size, overlap):
            drafts.append(
                ChunkDraft(
                    ordinal=len(drafts),
                    text=sec.text[s:e],
                    page=sec.page,
                    section=sec.label,
                    char_start=s,
                    char_end=e,
                )
            )
    return drafts
