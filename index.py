"""In-memory indexes per workspace: FAISS (dense) and BM25 (lexical).

Both support incremental add/remove, so importing or deleting one document never forces a
full rebuild. SQLite is the source of truth; indexes can always be rebuilt from it.

BM25 is implemented here (Okapi BM25 with the non-negative Lucene idf) rather than via a
library because libraries that rebuild from scratch cannot add/remove documents
incrementally, and the classic idf goes negative on tiny corpora.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Optional

import faiss
import numpy as np

from .textutil import tokenize


class LexicalIndex:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.postings: dict[str, dict[int, int]] = {}
        self.doc_len: dict[int, int] = {}
        self.doc_terms: dict[int, list[str]] = {}
        self._total_len = 0

    def __len__(self) -> int:
        return len(self.doc_len)

    def ids(self) -> set[int]:
        return set(self.doc_len)

    def add(self, cid: int, text: str) -> None:
        if cid in self.doc_len:
            self.remove(cid)
        toks = tokenize(text)
        tf = Counter(toks)
        for term, n in tf.items():
            self.postings.setdefault(term, {})[cid] = n
        self.doc_len[cid] = len(toks)
        self.doc_terms[cid] = list(tf)
        self._total_len += len(toks)

    def remove(self, cid: int) -> None:
        if cid not in self.doc_len:
            return
        for term in self.doc_terms.pop(cid):
            plist = self.postings.get(term)
            if plist is not None:
                plist.pop(cid, None)
                if not plist:
                    del self.postings[term]
        self._total_len -= self.doc_len.pop(cid)

    def search(self, query: str, k: int, allowed: Optional[set[int]] = None) -> list[tuple[int, float]]:
        n_docs = len(self.doc_len)
        if n_docs == 0:
            return []
        avgdl = self._total_len / n_docs or 1.0
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for cid, tf in plist.items():
                if allowed is not None and cid not in allowed:
                    continue
                dl = self.doc_len[cid]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / avgdl)
                scores[cid] = scores.get(cid, 0.0) + idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]


class VectorIndex:
    """FAISS inner-product index over L2-normalised vectors (= cosine similarity)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))

    def __len__(self) -> int:
        return int(self.index.ntotal)

    def ids(self) -> set[int]:
        if self.index.ntotal == 0:
            return set()
        return {int(i) for i in faiss.vector_to_array(self.index.id_map)}

    def add(self, ids: Iterable[int], vecs: np.ndarray) -> None:
        ids = list(ids)
        if not ids:
            return
        if vecs.shape != (len(ids), self.dim):
            raise ValueError(f"Expected vectors of shape {(len(ids), self.dim)}, got {vecs.shape}")
        existing = self.ids()
        dup = [i for i in ids if i in existing]
        if dup:
            self.remove(dup)
        self.index.add_with_ids(np.ascontiguousarray(vecs, dtype="float32"), np.asarray(ids, dtype="int64"))

    def remove(self, ids: Iterable[int]) -> None:
        arr = np.asarray(list(ids), dtype="int64")
        if arr.size:
            self.index.remove_ids(arr)

    def search(self, qvec: np.ndarray, k: int, allowed: Optional[set[int]] = None) -> list[tuple[int, float]]:
        total = len(self)
        if total == 0:
            return []
        fetch = total if allowed is not None else min(k, total)
        scores, ids = self.index.search(np.ascontiguousarray(qvec.reshape(1, -1), dtype="float32"), fetch)
        out: list[tuple[int, float]] = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            if allowed is not None and int(i) not in allowed:
                continue
            out.append((int(i), float(s)))
            if len(out) >= k:
                break
        return out


class WorkspaceIndex:
    """Both indexes for one workspace, tied to one embedder."""

    def __init__(self, workspace_id: int, embedder_id: str, dim: Optional[int]) -> None:
        self.workspace_id = workspace_id
        self.embedder_id = embedder_id
        self.lexical = LexicalIndex()
        self.vector: Optional[VectorIndex] = VectorIndex(dim) if dim else None

    def ensure_vector(self, dim: int) -> VectorIndex:
        if self.vector is None:
            self.vector = VectorIndex(dim)
        return self.vector
