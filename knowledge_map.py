"""Knowledge Map: topics and relationships extracted from indexed passages.

Fully deterministic and local (no LLM): topics are frequent, distinctive words/phrases
(TF-IDF-style ranking); two topics are *related* when they occur in the same passage.
Every topic and relationship keeps the ids of the passages that support it, so the UI can
always show the evidence behind a node or an edge.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from .db import Database
from .models import ChunkRecord
from .textutil import STOPWORDS, stem

_WORD = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
_BREAK = re.compile(r"[.,;:!?()\[\]{}\"“”\n]")


class Topic(BaseModel):
    id: str
    label: str
    n_passages: int
    n_documents: int
    chunk_ids: list[int]
    score: float


class Edge(BaseModel):
    a: str
    b: str
    weight: int
    chunk_ids: list[int]


class KnowledgeMap(BaseModel):
    topics: list[Topic] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    n_passages: int = 0


def _phrases(text: str) -> list[tuple[str, str]]:
    """(key, surface) candidates: single words and adjacent word pairs, no stopwords inside."""
    out: list[tuple[str, str]] = []
    for seg in _BREAK.split(text.lower()):
        words = [w for w in _WORD.findall(seg)]
        prev: Optional[str] = None
        for w in words:
            if w in STOPWORDS:
                prev = None
                continue
            out.append((stem(w), w))
            if prev is not None:
                out.append((f"{stem(prev)} {stem(w)}", f"{prev} {w}"))
            prev = w
    return out


def build_map(db: Database, ws_id: int, doc_ids: Optional[list[int]] = None, max_topics: int = 25, min_passages: int = 2, max_edges_per_topic: int = 4) -> KnowledgeMap:
    chunks: list[ChunkRecord] = db.iter_workspace_chunks(ws_id, doc_ids)
    n = len(chunks)
    if n == 0:
        return KnowledgeMap()
    doc_of = {c.id: c.document_id for c in chunks}
    occurrences: dict[str, set[int]] = defaultdict(set)
    surfaces: dict[str, Counter] = defaultdict(Counter)
    for c in chunks:
        for key, surface in _phrases(c.text):
            occurrences[key].add(c.id)
            surfaces[key][surface] += 1

    floor = min(min_passages, n)
    cap = max(0.6 * n, 2)  # words that occur almost everywhere are not distinctive
    scored: list[tuple[float, str]] = []
    for key, ids in occurrences.items():
        df = len(ids)
        if df < floor or df > cap:
            continue
        idf = math.log(1 + n / df)
        phrase_bonus = 1.5 if " " in key else 1.0
        scored.append((df * idf * phrase_bonus, key))
    scored.sort(key=lambda t: (-t[0], t[1]))

    chosen: list[tuple[float, str]] = []
    for score, key in scored:
        if len(chosen) >= max_topics:
            break
        ids = occurrences[key]
        # drop a single word that is just a part of an already chosen phrase with (almost) the same evidence
        redundant = any(
            " " in other and key in other.split() and len(ids & occurrences[other]) >= 0.9 * len(ids)
            for _, other in chosen
        )
        if not redundant:
            chosen.append((score, key))

    topics = [
        Topic(
            id=key, label=surfaces[key].most_common(1)[0][0], n_passages=len(occurrences[key]),
            n_documents=len({doc_of[i] for i in occurrences[key]}), chunk_ids=sorted(occurrences[key]), score=round(score, 3),
        )
        for score, key in chosen
    ]
    keys = [t.id for t in topics]
    pair_ids: dict[tuple[str, str], list[int]] = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if a in b.split() or b in a.split():
                continue  # a word and the phrase containing it are not a "relationship"
            shared = occurrences[a] & occurrences[b]
            if shared:
                pair_ids[(a, b)] = sorted(shared)
    ranked = sorted(pair_ids.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    degree: Counter = Counter()
    edges: list[Edge] = []
    for (a, b), ids in ranked:
        if degree[a] >= max_edges_per_topic or degree[b] >= max_edges_per_topic:
            continue
        degree[a] += 1
        degree[b] += 1
        edges.append(Edge(a=a, b=b, weight=len(ids), chunk_ids=ids))
    return KnowledgeMap(topics=topics, edges=edges, n_passages=n)


def layout(km: KnowledgeMap, iterations: int = 200, seed: int = 7) -> dict[str, tuple[float, float]]:
    """Deterministic Fruchterman-Reingold layout in the unit square."""
    ids = [t.id for t in km.topics]
    n = len(ids)
    if n == 0:
        return {}
    if n == 1:
        return {ids[0]: (0.5, 0.5)}
    rng = np.random.default_rng(seed)
    pos = rng.random((n, 2))
    index = {k: i for i, k in enumerate(ids)}
    k_opt = math.sqrt(1.0 / n)
    temp = 0.1
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=-1) + 1e-9
        disp = (delta / dist[..., None] * (k_opt**2 / dist)[..., None]).sum(axis=1)
        for e in km.edges:
            i, j = index[e.a], index[e.b]
            d = pos[i] - pos[j]
            length = np.linalg.norm(d) + 1e-9
            pull = d / length * (length**2 / k_opt) * (1 + 0.2 * math.log(e.weight))
            disp[i] -= pull
            disp[j] += pull
        length = np.linalg.norm(disp, axis=1, keepdims=True) + 1e-9
        pos += disp / length * np.minimum(length, temp)
        temp *= 0.97
    pos -= pos.min(axis=0)
    span = pos.max(axis=0)
    span[span == 0] = 1
    pos = 0.05 + 0.9 * pos / span
    return {k: (float(pos[i, 0]), float(pos[i, 1])) for k, i in index.items()}


def passages(db: Database, chunk_ids: list[int]) -> list[tuple[ChunkRecord, str]]:
    """(chunk, filename) for supporting passages, in reading order."""
    chunks = db.get_chunks(chunk_ids)
    names: dict[int, str] = {}
    out = []
    for cid in chunk_ids:
        ch = chunks.get(cid)
        if ch is None:
            continue
        if ch.document_id not in names:
            names[ch.document_id] = db.get_document(ch.document_id).filename
        out.append((ch, names[ch.document_id]))
    return sorted(out, key=lambda t: (t[1], t[0].ordinal))
