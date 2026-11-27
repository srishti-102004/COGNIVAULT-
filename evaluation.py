"""Evaluation Lab: reproducible retrieval/abstention/citation metrics.

The evaluation builds a throw-away vault from a labelled dataset, so it never touches the
user's own documents. Nothing here is hard-coded: every number comes from running the
retrieval pipeline on the dataset.

Relevance rule: a retrieved passage is relevant to a question if it contains (after
normalisation) at least one of the question's ``expected`` evidence phrases.
"""
from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from .answering import assess_evidence, generate_answer
from .config import PROJECT_ROOT, AppPaths, Settings
from .embeddings import Embedder
from .errors import CognivaultError, ModelUnavailable
from .llm import LLM
from .textutil import normalize_for_match
from .vault import Vault

DEFAULT_DATASET = PROJECT_ROOT / "data" / "eval" / "synthetic.json"
MODES: tuple[str, ...] = ("bm25", "semantic", "hybrid")


class EvalQuestion(BaseModel):
    id: str
    question: str
    answerable: bool
    expected: list[str] = Field(default_factory=list)
    reference_answer: Optional[str] = None
    type: str = ""


class EvalDataset(BaseModel):
    description: str = ""
    documents: dict[str, str]
    questions: list[EvalQuestion]


class QuestionResult(BaseModel):
    id: str
    mode: str
    answerable: bool
    hit: Optional[bool] = None
    recall: Optional[float] = None
    reciprocal_rank: Optional[float] = None
    predicted_answerable: bool
    abstention_correct: bool
    latency_ms: float
    top_file: Optional[str] = None


class ModeSummary(BaseModel):
    mode: str
    available: bool = True
    note: str = ""
    n_answerable: int = 0
    hit_at_k: Optional[float] = None
    recall_at_k: Optional[float] = None
    mrr: Optional[float] = None
    n_abstention_cases: int = 0
    abstention_accuracy: Optional[float] = None
    mean_latency_ms: Optional[float] = None
    p95_latency_ms: Optional[float] = None


class CitationSummary(BaseModel):
    mode: str
    model: str
    n_answerable: int
    answered: int
    citation_correct: int
    citation_correctness: float
    n_unanswerable: int
    correctly_abstained: int
    end_to_end_abstention: float
    mean_generation_ms: float


class EvalReport(BaseModel):
    created_at: str
    k: int
    embedder_id: str
    semantic_embedder: bool
    chunk_size: int
    chunk_overlap: int
    fusion: str
    n_documents: int
    n_chunks: int
    n_questions: int
    modes: list[ModeSummary]
    citation: Optional[CitationSummary] = None
    citation_note: str = ""
    per_question: list[QuestionResult] = Field(default_factory=list)


def load_dataset(path: Path | str | None = None) -> EvalDataset:
    p = Path(path) if path else DEFAULT_DATASET
    try:
        return EvalDataset(**json.loads(p.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise CognivaultError(f"Evaluation dataset not found: {p}") from exc
    except (ValueError, TypeError) as exc:
        raise CognivaultError(f"Invalid evaluation dataset {p}: {exc}") from exc


def _contains_expected(text: str, expected: list[str]) -> bool:
    hay = normalize_for_match(text)
    return any(normalize_for_match(e) in hay for e in expected if e.strip())


def _rate(num: int, den: int) -> Optional[float]:
    return None if den == 0 else round(num / den, 4)


class _NoLLM:
    name = "none"

    def generate(self, system: str, user: str) -> str:  # pragma: no cover - never called
        raise CognivaultError("No LLM configured for evaluation.")


def run_evaluation(
    settings: Settings,
    embedder: Embedder,
    llm: Optional[LLM] = None,
    k: int = 3,
    dataset: Optional[EvalDataset] = None,
    modes: tuple[str, ...] = MODES,
    progress=None,
) -> EvalReport:
    """Run retrieval evaluation (and optional end-to-end citation evaluation)."""
    ds = dataset or load_dataset()
    ev_settings = settings.model_copy(update={"chunk_size": 250, "chunk_overlap": 40, "top_k": k, "use_reranker": False})
    step = (lambda f, m: progress(f, m)) if progress else (lambda f, m: None)

    with tempfile.TemporaryDirectory(prefix="cognivault-eval-") as tmp:
        vault = Vault(paths=AppPaths(home=Path(tmp)), settings=ev_settings, embedder=embedder, llm=llm or _NoLLM())
        try:
            ws = vault.create_workspace("evaluation")
            for i, (name, text) in enumerate(ds.documents.items()):
                step(0.05 + 0.15 * i / max(len(ds.documents), 1), f"Indexing {name}")
                res = vault.import_file(ws.id, name, text.encode("utf-8"))
                if res.status == "failed":
                    raise CognivaultError(f"Could not index evaluation document {name}: {res.message}")
            n_chunks = vault.db.stats()["chunks"]
            semantic_flag = bool(getattr(embedder, "is_semantic", True))
            try:
                embedder_id = embedder.embedder_id
            except ModelUnavailable:
                embedder_id = "unavailable"

            per_q: list[QuestionResult] = []
            summaries: list[ModeSummary] = []
            for mi, mode in enumerate(modes):
                step(0.2 + 0.6 * mi / len(modes), f"Evaluating {mode}")
                summ = ModeSummary(mode=mode)
                try:
                    vault.search(ws.id, ds.questions[0].question, mode=mode, k=k)  # warm-up, not measured
                except ModelUnavailable as exc:
                    summ.available, summ.note = False, str(exc).splitlines()[0]
                    summaries.append(summ)
                    continue
                if mode in ("semantic", "hybrid") and not semantic_flag:
                    summ.note = "Hashing embedder: 'semantic' scores reflect lexical similarity only."
                results: list[QuestionResult] = []
                for q in ds.questions:
                    trace = vault.search(ws.id, q.question, mode=mode, k=k)  # type: ignore[arg-type]
                    assess = assess_evidence(q.question, trace.final, ev_settings)
                    qr = QuestionResult(
                        id=q.id, mode=mode, answerable=q.answerable,
                        predicted_answerable=assess.sufficient,
                        abstention_correct=(assess.sufficient == q.answerable),
                        latency_ms=trace.timings_ms.get("total", 0.0),
                        top_file=trace.final[0].filename if trace.final else None,
                    )
                    if q.answerable:
                        rel = [_contains_expected(h.chunk.text, q.expected) for h in trace.final]
                        found = sum(1 for e in q.expected if any(normalize_for_match(e) in normalize_for_match(h.chunk.text) for h in trace.final))
                        qr.hit = any(rel)
                        qr.recall = found / max(len(q.expected), 1)
                        qr.reciprocal_rank = next((1.0 / (i + 1) for i, r in enumerate(rel) if r), 0.0)
                    results.append(qr)
                ans = [r for r in results if r.answerable]
                summ.n_answerable = len(ans)
                summ.hit_at_k = _rate(sum(1 for r in ans if r.hit), len(ans))
                summ.recall_at_k = round(float(np.mean([r.recall for r in ans])), 4) if ans else None
                summ.mrr = round(float(np.mean([r.reciprocal_rank for r in ans])), 4) if ans else None
                summ.n_abstention_cases = len(results)
                summ.abstention_accuracy = _rate(sum(1 for r in results if r.abstention_correct), len(results))
                lat = [r.latency_ms for r in results]
                summ.mean_latency_ms = round(float(np.mean(lat)), 2)
                summ.p95_latency_ms = round(float(np.percentile(lat, 95)), 2)
                summaries.append(summ)
                per_q.extend(results)

            citation, cnote = None, "Not run: no local LLM was provided."
            if llm is not None:
                step(0.85, "Generating answers with the local LLM")
                best = next((m.mode for m in reversed(summaries) if m.mode == "hybrid" and m.available), None) or next((m.mode for m in summaries if m.available), None)
                if best is None:
                    cnote = "Not run: no retrieval mode was available."
                else:
                    try:
                        citation = _evaluate_citations(vault, ws.id, ds, best, ev_settings, llm, k)
                        cnote = ""
                    except CognivaultError as exc:
                        cnote = f"Not run: {exc}"
            step(1.0, "Done")
            return EvalReport(
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                k=k, embedder_id=embedder_id, semantic_embedder=semantic_flag,
                chunk_size=ev_settings.chunk_size, chunk_overlap=ev_settings.chunk_overlap, fusion=ev_settings.fusion,
                n_documents=len(ds.documents), n_chunks=n_chunks, n_questions=len(ds.questions),
                modes=summaries, citation=citation, citation_note=cnote, per_question=per_q,
            )
        finally:
            vault.db.close()


def _evaluate_citations(vault: Vault, ws_id: int, ds: EvalDataset, mode: str, settings: Settings, llm: LLM, k: int) -> CitationSummary:
    answered = correct = 0
    abst_ok = 0
    gen_ms: list[float] = []
    n_ans = n_un = 0
    for q in ds.questions:
        trace = vault.search(ws_id, q.question, mode=mode, k=k)  # type: ignore[arg-type]
        a = generate_answer(q.question, trace, llm, settings)
        if a.status == "error":
            raise CognivaultError(a.text)
        if "generation" in a.timings_ms:
            gen_ms.append(a.timings_ms["generation"])
        if q.answerable:
            n_ans += 1
            if a.status == "answered":
                answered += 1
                if any(_contains_expected(c.excerpt, q.expected) for c in a.citations):
                    correct += 1
        else:
            n_un += 1
            if a.status == "abstained":
                abst_ok += 1
    return CitationSummary(
        mode=mode, model=getattr(llm, "name", "?"), n_answerable=n_ans, answered=answered, citation_correct=correct,
        citation_correctness=round(correct / max(n_ans, 1), 4), n_unanswerable=n_un, correctly_abstained=abst_ok,
        end_to_end_abstention=round(abst_ok / max(n_un, 1), 4), mean_generation_ms=round(float(np.mean(gen_ms)), 1) if gen_ms else 0.0,
    )


def report_to_markdown(r: EvalReport) -> str:
    def f(x: Optional[float], pct: bool = True) -> str:
        return "n/a" if x is None else (f"{x * 100:.1f}%" if pct else f"{x:.3f}")

    lines = [
        "# Cognivault evaluation report", "",
        f"- Run: {r.created_at}", f"- Embedder: `{r.embedder_id}` ({'semantic' if r.semantic_embedder else 'lexical hashing, not semantic'})",
        f"- Dataset: {r.n_documents} documents, {r.n_chunks} passages, {r.n_questions} questions · chunk {r.chunk_size}/{r.chunk_overlap} · fusion {r.fusion} · K={r.k}", "",
        f"| Mode | Hit@{r.k} | Recall@{r.k} | MRR | Abstention acc. | Mean ms | p95 ms |", "|---|---|---|---|---|---|---|",
    ]
    for m in r.modes:
        if not m.available:
            lines.append(f"| {m.mode} | unavailable | | | | | |")
        else:
            lines.append(f"| {m.mode} | {f(m.hit_at_k)} | {f(m.recall_at_k)} | {f(m.mrr, False)} | {f(m.abstention_accuracy)} | {m.mean_latency_ms} | {m.p95_latency_ms} |")
    if r.citation:
        c = r.citation
        lines += ["", f"Citation correctness ({c.mode}, model `{c.model}`): {c.citation_correct}/{c.n_answerable} answerable questions ({f(c.citation_correctness)}); "
                  f"end-to-end abstention {c.correctly_abstained}/{c.n_unanswerable} ({f(c.end_to_end_abstention)})."]
    elif r.citation_note:
        lines += ["", f"Citation correctness: {r.citation_note}"]
    notes = [f"- {m.mode}: {m.note}" for m in r.modes if m.note]
    return "\n".join(lines + (["", "Notes:"] + notes if notes else [])) + "\n"
