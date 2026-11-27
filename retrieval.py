"""Semantic, BM25 and hybrid retrieval with a full trace for the RAG Inspector."""
from __future__ import annotations

import time
from typing import Callable, Literal, Optional, Protocol

from .config import Settings
from .db import Database
from .embeddings import Embedder
from .errors import ModelUnavailable
from .index import WorkspaceIndex
from .injection import scan_text
from .models import ChunkRecord, Hit, RetrievalTrace

Mode = Literal["semantic", "bm25", "hybrid"]


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class CrossEncoderReranker:
    """Optional local cross-encoder reranker (lazy, offline-only)."""

    def __init__(self, model: str) -> None:
        self.name = model
        self._model = None

    def _load(self):
        if self._model is None:
            import os

            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.name, device="cpu", local_files_only=True)
            except Exception as exc:
                raise ModelUnavailable(
                    f"Reranker model {self.name!r} is not available locally ({type(exc).__name__}: {exc}). "
                    "Disable reranking in Settings or install the model while online."
                ) from exc
        return self._model

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return hits
        scores = self._load().predict([(query, h.chunk.text) for h in hits])
        out = []
        for h, s in zip(hits, scores):
            out.append(h.model_copy(update={"rerank_score": float(s), "score": float(s)}))
        return sorted(out, key=lambda h: -h.score)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def _min_max(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [1.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def retrieve(
    *,
    db: Database,
    index: WorkspaceIndex,
    embedder: Optional[Embedder],
    settings: Settings,
    query: str,
    mode: Mode = "hybrid",
    k: Optional[int] = None,
    doc_ids: Optional[list[int]] = None,
    reranker: Optional[Reranker] = None,
    filenames: Optional[dict[int, str]] = None,
) -> RetrievalTrace:
    """Run retrieval and return every intermediate list (semantic, bm25, fused, final)."""
    k = k or settings.top_k
    cand = max(settings.candidate_k, k)
    timings: dict[str, float] = {}
    allowed = db.chunk_ids_for_docs(doc_ids) if doc_ids else None
    t_all = time.perf_counter()

    sem_pairs: list[tuple[int, float]] = []
    bm_pairs: list[tuple[int, float]] = []

    if mode in ("semantic", "hybrid"):
        if embedder is None:
            raise ModelUnavailable("Semantic retrieval needs an embedding model, but none is configured.")
        t0 = time.perf_counter()
        qvec = embedder.embed_query(query)
        timings["embed_query"] = _ms(t0)
        t0 = time.perf_counter()
        if index.vector is not None:
            sem_pairs = index.vector.search(qvec, cand, allowed)
        timings["semantic_search"] = _ms(t0)
    if mode in ("bm25", "hybrid"):
        t0 = time.perf_counter()
        bm_pairs = index.lexical.search(query, cand, allowed)
        timings["bm25_search"] = _ms(t0)

    t0 = time.perf_counter()
    chunk_map = db.get_chunks({cid for cid, _ in sem_pairs} | {cid for cid, _ in bm_pairs})
    if filenames is None:
        filenames = {}
    missing_docs = {c.document_id for c in chunk_map.values()} - set(filenames)
    for did in missing_docs:
        filenames[did] = db.get_document(did).filename

    def make_hit(cid: int, **kw) -> Optional[Hit]:
        ch: Optional[ChunkRecord] = chunk_map.get(cid)
        if ch is None:  # stale index entry; skip rather than crash (consistency check reports it)
            return None
        return Hit(chunk=ch, filename=filenames[ch.document_id], flags=scan_text(ch.text), **kw)

    sem_hits: list[Hit] = []
    for rank, (cid, s) in enumerate(sem_pairs, start=1):
        h = make_hit(cid, score=s, semantic_score=s, semantic_rank=rank)
        if h:
            sem_hits.append(h)
    bm_hits: list[Hit] = []
    for rank, (cid, s) in enumerate(bm_pairs, start=1):
        h = make_hit(cid, score=s, bm25_score=s, bm25_rank=rank)
        if h:
            bm_hits.append(h)

    if mode == "semantic":
        fused = list(sem_hits)
    elif mode == "bm25":
        fused = list(bm_hits)
    else:
        fused = _fuse(sem_hits, bm_hits, settings)
    timings["fusion"] = _ms(t0)

    final = fused[:k]
    reranked = False
    if reranker is not None and settings.use_reranker and final:
        t0 = time.perf_counter()
        pool = fused[: max(k * 3, k)]
        final = reranker.rerank(query, pool)[:k]
        reranked = True
        timings["rerank"] = _ms(t0)
    timings["total"] = _ms(t_all)

    return RetrievalTrace(
        query=query,
        mode=mode,
        k=k,
        semantic=sem_hits[:cand],
        bm25=bm_hits[:cand],
        fused=fused[:cand],
        final=final,
        reranked=reranked,
        doc_filter=doc_ids,
        timings_ms=timings,
        params={"fusion": settings.fusion, "rrf_k": settings.rrf_k, "semantic_weight": settings.semantic_weight, "candidate_k": cand},
    )


def _fuse(sem: list[Hit], bm: list[Hit], settings: Settings) -> list[Hit]:
    merged: dict[int, Hit] = {}
    for h in sem + bm:
        cur = merged.get(h.chunk.id)
        if cur is None:
            merged[h.chunk.id] = h.model_copy()
        else:
            cur.semantic_score = h.semantic_score if h.semantic_score is not None else cur.semantic_score
            cur.semantic_rank = h.semantic_rank if h.semantic_rank is not None else cur.semantic_rank
            cur.bm25_score = h.bm25_score if h.bm25_score is not None else cur.bm25_score
            cur.bm25_rank = h.bm25_rank if h.bm25_rank is not None else cur.bm25_rank

    if settings.fusion == "rrf":
        for h in merged.values():
            s = 0.0
            if h.semantic_rank is not None:
                s += 1.0 / (settings.rrf_k + h.semantic_rank)
            if h.bm25_rank is not None:
                s += 1.0 / (settings.rrf_k + h.bm25_rank)
            h.score = s
    else:
        sem_norm = dict(zip([h.chunk.id for h in sem], _min_max([h.semantic_score or 0.0 for h in sem])))
        bm_norm = dict(zip([h.chunk.id for h in bm], _min_max([h.bm25_score or 0.0 for h in bm])))
        w = settings.semantic_weight
        for cid, h in merged.items():
            h.score = w * sem_norm.get(cid, 0.0) + (1 - w) * bm_norm.get(cid, 0.0)

    return sorted(merged.values(), key=lambda h: (-h.score, h.chunk.id))
