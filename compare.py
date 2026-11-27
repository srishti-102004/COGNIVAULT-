"""Document comparison: what changed between two documents (or versions), and where they
may contradict each other.

Method (deterministic, no LLM): split both documents into located sentences, match
identical sentences, pair the remaining sentences by token overlap (Jaccard), and treat
leftover sentences as added/removed. A paired sentence is flagged as a *potential
contradiction* when the numbers differ or one side is negated and the other is not.

This is a heuristic aid. It finds candidate conflicts for a human to check; it cannot
understand meaning, and every flagged item carries its source location.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from . import ingest
from .errors import CognivaultError
from .models import DocumentRecord
from .textutil import normalize_for_match, tokenize

MAX_UNITS = 6000
PAIR_THRESHOLD = 0.5

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[])|\n+")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_NEG = re.compile(r"\b(?:not|no|never|cannot|without|neither|nor|none|prohibited|forbidden)\b|n't\b", re.I)
_MIN_WORDS = 3


class Unit(BaseModel):
    text: str
    page: Optional[int] = None
    section: Optional[str] = None

    @property
    def loc(self) -> str:
        parts = []
        if self.page:
            parts.append(f"page {self.page}")
        if self.section:
            parts.append(self.section)
        return ", ".join(parts)


class Change(BaseModel):
    kind: Literal["added", "removed", "changed", "contradiction"]
    a: Optional[Unit] = None
    b: Optional[Unit] = None
    similarity: Optional[float] = None
    reason: str = ""


class Comparison(BaseModel):
    doc_a: str
    doc_b: str
    n_a: int
    n_b: int
    n_unchanged: int
    changes: list[Change] = Field(default_factory=list)
    truncated: bool = False

    def of_kind(self, kind: str) -> list[Change]:
        return [c for c in self.changes if c.kind == kind]

    @property
    def similarity(self) -> float:
        total = max(self.n_a, self.n_b)
        return 1.0 if total == 0 else self.n_unchanged / total


def split_units(sections) -> list[Unit]:
    units: list[Unit] = []
    for sec in sections:
        for piece in _SENT_SPLIT.split(sec.text):
            piece = piece.strip()
            if len(piece.split()) >= _MIN_WORDS:
                units.append(Unit(text=piece, page=sec.page, section=sec.label))
    return units


def load_units(doc: DocumentRecord) -> list[Unit]:
    path = Path(doc.stored_path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CognivaultError(f"The stored file for {doc.filename!r} is missing; re-import it to compare.") from exc
    return split_units(ingest.extract(data, doc.filename).sections)


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


def _negated(text: str) -> bool:
    return len(_NEG.findall(text)) % 2 == 1


def _explain(a: str, b: str) -> Optional[str]:
    na, nb = _numbers(a), _numbers(b)
    if na != nb:
        only_a, only_b = sorted(na - nb), sorted(nb - na)
        if only_a or only_b:
            return f"numbers differ ({', '.join(only_a) or '—'} vs {', '.join(only_b) or '—'})"
    if _negated(a) != _negated(b):
        return "one side is negated and the other is not"
    return None


def compare_units(a: list[Unit], b: list[Unit], name_a: str = "A", name_b: str = "B") -> Comparison:
    truncated = len(a) > MAX_UNITS or len(b) > MAX_UNITS
    a, b = a[:MAX_UNITS], b[:MAX_UNITS]
    norm_a = [normalize_for_match(u.text) for u in a]
    norm_b = [normalize_for_match(u.text) for u in b]

    # 1) identical sentences (multiset match, order-independent)
    pool_b: dict[str, list[int]] = defaultdict(list)
    for j, n in enumerate(norm_b):
        pool_b[n].append(j)
    used_b: set[int] = set()
    rem_a: list[int] = []
    unchanged = 0
    for i, n in enumerate(norm_a):
        if pool_b.get(n):
            used_b.add(pool_b[n].pop(0))
            unchanged += 1
        else:
            rem_a.append(i)
    rem_b = [j for j in range(len(b)) if j not in used_b]

    # 2) pair similar sentences using an inverted index to avoid an O(n*m) scan
    toks_b = {j: set(tokenize(b[j].text)) for j in rem_b}
    index: dict[str, list[int]] = defaultdict(list)
    for j, ts in toks_b.items():
        for t in ts:
            index[t].append(j)
    candidates: list[tuple[float, int, int]] = []
    for i in rem_a:
        ta = set(tokenize(a[i].text))
        if not ta:
            continue
        overlap: Counter[int] = Counter()
        for t in ta:
            if len(index.get(t, ())) <= 200:  # skip ultra-common tokens
                overlap.update(index.get(t, ()))
        for j, c in overlap.items():
            tb = toks_b[j]
            jac = c / (len(ta) + len(tb) - c)
            if jac >= PAIR_THRESHOLD:
                candidates.append((jac, i, j))
    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    paired_a: set[int] = set()
    paired_b: set[int] = set()
    changes: list[Change] = []
    for jac, i, j in candidates:
        if i in paired_a or j in paired_b:
            continue
        paired_a.add(i)
        paired_b.add(j)
        why = _explain(a[i].text, b[j].text)
        if why:
            changes.append(Change(kind="contradiction", a=a[i], b=b[j], similarity=round(jac, 3), reason=f"Potential contradiction: {why}."))
        else:
            changes.append(Change(kind="changed", a=a[i], b=b[j], similarity=round(jac, 3), reason="Wording changed."))

    for i in rem_a:
        if i not in paired_a:
            changes.append(Change(kind="removed", a=a[i], reason=f"Only in {name_a}."))
    for j in rem_b:
        if j not in paired_b:
            changes.append(Change(kind="added", b=b[j], reason=f"Only in {name_b}."))

    order = {"contradiction": 0, "changed": 1, "removed": 2, "added": 3}
    changes.sort(key=lambda c: (order[c.kind], (c.a or c.b).page or 0))
    return Comparison(doc_a=name_a, doc_b=name_b, n_a=len(a), n_b=len(b), n_unchanged=unchanged, changes=changes, truncated=truncated)


def compare_documents(doc_a: DocumentRecord, doc_b: DocumentRecord) -> Comparison:
    if doc_a.id == doc_b.id:
        raise CognivaultError("Choose two different documents to compare.")
    return compare_units(load_units(doc_a), load_units(doc_b), doc_a.filename, doc_b.filename)


def comparison_to_markdown(c: Comparison) -> str:
    out = [f"# Comparison: {c.doc_a} vs {c.doc_b}", "", f"Sentences: {c.n_a} vs {c.n_b} · unchanged {c.n_unchanged} · similarity {c.similarity:.0%}", "",
           "*Heuristic comparison: flagged items are candidates for human review.*", ""]
    titles = {"contradiction": "Potential contradictions", "changed": "Changed wording", "removed": f"Only in {c.doc_a}", "added": f"Only in {c.doc_b}"}
    for kind, title in titles.items():
        items = c.of_kind(kind)
        if not items:
            continue
        out += [f"## {title} ({len(items)})", ""]
        for ch in items:
            if ch.a:
                out.append(f"- **{c.doc_a}**{' (' + ch.a.loc + ')' if ch.a.loc else ''}: {ch.a.text}")
            if ch.b:
                out.append(f"- **{c.doc_b}**{' (' + ch.b.loc + ')' if ch.b.loc else ''}: {ch.b.text}")
            if kind in ("contradiction",):
                out.append(f"  - {ch.reason}")
            out.append("")
    return "\n".join(out).rstrip() + "\n"
