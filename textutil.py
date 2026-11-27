"""Small, deterministic text helpers used by lexical retrieval and evidence checks."""
from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset(
    """a an and are as at be been being but by can could did do does for from had has have
    how i if in into is it its of on or our that the their there these they this those to was
    were what when where which who whom why will with would you your about than then so not no
    me my we us he she his her them also any all each other such""".split()
)


def stem(tok: str) -> str:
    """Very light, consistent suffix stripping (applied identically to docs and queries)."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str, *, remove_stopwords: bool = True, do_stem: bool = True) -> list[str]:
    out: list[str] = []
    for m in _WORD.finditer(text.lower()):
        tok = m.group(0)
        if remove_stopwords and tok in STOPWORDS:
            continue
        out.append(stem(tok) if do_stem else tok)
    return out


def content_terms(query: str) -> list[str]:
    """Distinct meaningful query terms (stopwords removed, stemmed, order preserved)."""
    seen: dict[str, None] = {}
    for t in tokenize(query):
        if len(t) >= 2:
            seen.setdefault(t, None)
    return list(seen)


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Normalise unicode, drop control characters, collapse runs of blanks."""
    text = unicodedata.normalize("NFKC", text)
    text = _CTRL.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_for_match(text: str) -> str:
    """Lowercase + collapse non-alphanumerics; used to verify quotes against sources."""
    return " ".join(_WORD.findall(unicodedata.normalize("NFKC", text).lower()))
