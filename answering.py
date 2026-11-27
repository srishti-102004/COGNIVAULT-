"""Evidence assessment, grounded generation and citation validation."""
from __future__ import annotations

import time
from typing import Callable, Optional

from .citations import build_citations, extract_labels, find_unverified_quotes, strip_invalid_labels
from .config import Settings
from .errors import LLMUnavailable
from .llm import LLM
from .models import Answer, EvidenceAssessment, Hit, RetrievalTrace
from .prompting import ABSTAIN_TOKEN, SYSTEM_PROMPT, build_context, build_user_prompt
from .textutil import content_terms, tokenize

ABSTAIN_MESSAGE = (
    "I couldn't find enough evidence in the selected documents to answer that. "
    "Try rephrasing, selecting different documents, or importing a document that covers this topic."
)
UNGROUNDED_MESSAGE = (
    "The local model replied without any verifiable citation, so Cognivault is withholding that answer. "
    "The passages it was given are listed below as retrieved evidence. (The raw reply is visible in the RAG Inspector.)"
)


def assess_evidence(query: str, hits: list[Hit], settings: Settings) -> EvidenceAssessment:
    """Decide whether retrieval found anything worth answering from (no LLM involved)."""
    terms = content_terms(query)
    if not hits:
        return EvidenceAssessment(sufficient=False, keyword_coverage=0.0, reason="No passages were retrieved.")
    if not terms:
        return EvidenceAssessment(sufficient=False, keyword_coverage=0.0, reason="The question has no searchable content words.")
    top_tokens: set[str] = set()
    for h in hits[:3]:
        top_tokens.update(tokenize(h.chunk.text))
    coverage = sum(1 for t in terms if t in top_tokens) / len(terms)
    sems = [h.semantic_score for h in hits if h.semantic_score is not None]
    top_sem = max(sems) if sems else None
    if coverage >= settings.min_keyword_coverage:
        return EvidenceAssessment(sufficient=True, keyword_coverage=coverage, top_semantic_score=top_sem, reason=f"{coverage:.0%} of the question's key terms appear in the top passages.")
    if top_sem is not None and top_sem >= settings.min_semantic_score:
        return EvidenceAssessment(sufficient=True, keyword_coverage=coverage, top_semantic_score=top_sem, reason=f"Top semantic similarity {top_sem:.2f} meets the threshold {settings.min_semantic_score:.2f}.")
    return EvidenceAssessment(
        sufficient=False,
        keyword_coverage=coverage,
        top_semantic_score=top_sem,
        reason=(
            f"Only {coverage:.0%} of key terms matched (needs {settings.min_keyword_coverage:.0%})"
            + (f" and top semantic similarity {top_sem:.2f} is below {settings.min_semantic_score:.2f}." if top_sem is not None else ".")
        ),
    )


def _run_llm(llm: LLM, system: str, user: str, on_token: Optional[Callable[[str], None]]) -> str:
    """Generate text; stream tokens to ``on_token`` when both sides support it."""
    stream = getattr(llm, "stream", None)
    if on_token is not None and stream is not None:
        parts: list[str] = []
        for piece in stream(system, user):
            parts.append(piece)
            on_token("".join(parts))
        return "".join(parts)
    text = llm.generate(system, user)
    if on_token is not None:
        on_token(text)
    return text


def generate_answer(question: str, trace: RetrievalTrace, llm: Optional[LLM], settings: Settings, on_token: Optional[Callable[[str], None]] = None) -> Answer:
    timings = dict(trace.timings_ms)
    hits = trace.final
    assessment = assess_evidence(question, hits, settings)
    base = dict(question=question, trace=trace, assessment=assessment, model=getattr(llm, "name", None))

    if not assessment.sufficient:
        return Answer(status="abstained", text=ABSTAIN_MESSAGE, reason=assessment.reason, timings_ms=timings, **base)

    if llm is None:
        return Answer(status="error", text="No local language model is configured.", reason="LLM not configured", timings_ms=timings, **base)

    used, context = build_context(hits, settings.max_context_chars)
    label_map = {lab: h for lab, h in used}
    warnings: list[str] = []
    if any(h.flags for _, h in used):
        names = sorted({f for _, h in used for f in h.flags})
        warnings.append("Some retrieved passages contain instruction-like text (" + ", ".join(names) + "). It was treated as data only.")

    t0 = time.perf_counter()
    try:
        raw = _run_llm(llm, SYSTEM_PROMPT, build_user_prompt(question, context), on_token)
    except LLMUnavailable as exc:
        return Answer(status="error", text=str(exc), reason="LLM unavailable", warnings=warnings, timings_ms=timings, **base)
    timings["generation"] = round((time.perf_counter() - t0) * 1000, 2)
    raw = (raw or "").strip()

    if raw.upper().startswith(ABSTAIN_TOKEN):
        return Answer(status="abstained", text=ABSTAIN_MESSAGE, reason="The model judged the sources insufficient.", warnings=warnings, timings_ms=timings, raw_text=raw, **base)

    cleaned, invalid = strip_invalid_labels(raw, set(label_map))
    valid_labels = [x for x in extract_labels(cleaned) if x in label_map]
    if invalid:
        warnings.append("Removed citation(s) that do not match any provided source: " + ", ".join(invalid) + ".")
    citations = build_citations(valid_labels, label_map)
    bad_quotes = find_unverified_quotes(cleaned, label_map)
    if bad_quotes:
        warnings.append(f"{len(bad_quotes)} quoted passage(s) could not be found verbatim in the sources; treat them with caution.")

    if not citations:
        if settings.strict_citations:
            return Answer(status="ungrounded", text=UNGROUNDED_MESSAGE, reason="No valid citations in the model reply.", invalid_labels=invalid, unverified_quotes=bad_quotes, warnings=warnings, timings_ms=timings, raw_text=raw, **base)
        warnings.append("This answer has no verifiable citations.")

    return Answer(
        status="answered",
        text=cleaned,
        citations=citations,
        invalid_labels=invalid,
        unverified_quotes=bad_quotes,
        warnings=warnings,
        timings_ms=timings,
        raw_text=raw,
        **base,
    )
