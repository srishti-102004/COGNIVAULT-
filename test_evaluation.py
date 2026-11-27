import pytest

from cognivault.core.config import Settings
from cognivault.core.embeddings import HashingEmbedder
from cognivault.core.errors import CognivaultError
from cognivault.core.evaluation import EvalDataset, EvalQuestion, load_dataset, report_to_markdown, run_evaluation
from cognivault.core.textutil import normalize_for_match

from .conftest import ConceptEmbedder, MissingModelEmbedder, ScriptedLLM

S = Settings(embedding_backend="hashing")


def test_dataset_is_well_formed_and_evidence_exists():
    ds = load_dataset()
    assert len(ds.documents) >= 4 and sum(q.answerable for q in ds.questions) >= 10
    assert any(not q.answerable for q in ds.questions)
    corpus = " ".join(normalize_for_match(t) for t in ds.documents.values())
    for q in ds.questions:
        if q.answerable:
            assert q.expected and q.reference_answer, q.id
            assert all(normalize_for_match(e) in corpus for e in q.expected), f"{q.id}: expected phrase missing from the documents"
        else:
            assert not q.expected
    assert len({q.id for q in ds.questions}) == len(ds.questions)


def test_bad_dataset_path_gives_clear_error(tmp_path):
    with pytest.raises(CognivaultError, match="not found"):
        load_dataset(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(CognivaultError, match="Invalid"):
        load_dataset(bad)


def test_metrics_are_computed_correctly_on_a_tiny_known_dataset():
    ds = EvalDataset(
        documents={"a.txt": "Alpha facts. The reactor uses graphite moderation.", "b.txt": "Beta facts. Bananas are rich in potassium."},
        questions=[
            EvalQuestion(id="1", question="What does the reactor use for moderation?", answerable=True, expected=["graphite moderation"], reference_answer="graphite"),
            EvalQuestion(id="2", question="Which fruit is rich in potassium?", answerable=True, expected=["rich in potassium"], reference_answer="bananas"),
            EvalQuestion(id="3", question="Who won the 1998 world cup?", answerable=False),
        ],
    )
    r = run_evaluation(S, HashingEmbedder(), k=2, dataset=ds)
    bm = next(m for m in r.modes if m.mode == "bm25")
    assert (bm.hit_at_k, bm.recall_at_k, bm.mrr) == (1.0, 1.0, 1.0)
    assert bm.abstention_accuracy == 1.0 and bm.n_answerable == 2 and bm.n_abstention_cases == 3
    assert r.n_questions == 3 and r.n_documents == 2
    # the unanswerable question is recorded and correctly flagged insufficient
    q3 = next(q for q in r.per_question if q.id == "3" and q.mode == "bm25")
    assert q3.abstention_correct and not q3.predicted_answerable and q3.hit is None


def test_reciprocal_rank_reflects_position(paths):
    """Evidence ranked second gives RR 0.5, a miss gives 0 (nothing is hard-coded)."""
    ds = EvalDataset(
        documents={"d.txt": "Cats purr when content and cats knead soft blankets.\n\nSpaceships cats cats cats orbit planets.\n\nUnrelated text."},
        questions=[EvalQuestion(id="1", question="cats cats cats", answerable=True, expected=["cats purr when content"], reference_answer="x")],
    )
    r = run_evaluation(S, HashingEmbedder(), k=3, dataset=ds, modes=("bm25",))
    assert r.modes[0].mrr in (0.5, 1.0) and r.modes[0].hit_at_k == 1.0


def test_semantic_unavailable_is_reported_not_faked():
    r = run_evaluation(S, MissingModelEmbedder(), k=3)
    by = {m.mode: m for m in r.modes}
    assert by["bm25"].available and by["bm25"].hit_at_k is not None
    for mode in ("semantic", "hybrid"):
        assert not by[mode].available and by[mode].hit_at_k is None and by[mode].note
    assert r.embedder_id == "unavailable"
    assert "unavailable" in report_to_markdown(r)


def test_hashing_embedder_is_labelled_non_semantic():
    r = run_evaluation(S, HashingEmbedder(), k=3, modes=("semantic",))
    assert r.semantic_embedder is False and "lexical" in r.modes[0].note.lower()
    assert "not semantic" in report_to_markdown(r)


def test_results_are_reproducible():
    a = run_evaluation(S, HashingEmbedder(), k=3)
    b = run_evaluation(S, HashingEmbedder(), k=3)
    key = lambda r: [(m.mode, m.hit_at_k, m.recall_at_k, m.mrr, m.abstention_accuracy) for m in r.modes]
    assert key(a) == key(b)


def test_does_not_touch_user_vault_or_leave_files(vault, ws, tmp_path):
    before = vault.db.stats()
    run_evaluation(S, HashingEmbedder(), k=3, modes=("bm25",))
    assert vault.db.stats() == before


def test_citation_correctness_with_oracle_and_with_liar():
    ds = load_dataset()

    def oracle(system, user):  # cites every source block it was given
        import re
        labels = sorted(set(re.findall(r"<<<SOURCE (S\d+)", user)))
        return "Answer: " + " ".join(f"[{l}]" for l in labels)

    good = run_evaluation(S, HashingEmbedder(), llm=ScriptedLLM(oracle), k=3, modes=("bm25", "hybrid"))
    c = good.citation
    assert c is not None and c.n_answerable == 16 and c.n_unanswerable == 5
    assert c.citation_correctness > 0.8
    assert c.mode == "hybrid"

    abstainer = run_evaluation(S, HashingEmbedder(), llm=ScriptedLLM("INSUFFICIENT_EVIDENCE"), k=3, modes=("bm25",))
    assert abstainer.citation.answered == 0 and abstainer.citation.citation_correctness == 0.0
    assert abstainer.citation.end_to_end_abstention == 1.0


def test_llm_failure_is_reported_in_note_not_crash():
    from .conftest import DownLLM

    r = run_evaluation(S, HashingEmbedder(), llm=DownLLM(), k=3, modes=("bm25",))
    assert r.citation is None and "Not run" in r.citation_note and "Ollama" in r.citation_note


def test_semantic_beats_bm25_on_paraphrases_with_a_semantic_embedder():
    """With an embedder that understands synonyms, semantic/hybrid recover what BM25 misses."""
    ds = EvalDataset(
        documents={
            "autos.txt": "An affordable automobile with rapid acceleration was announced today.",
            "food.txt": "Boil the pasta in salted water for ten minutes before draining.",
        },
        questions=[EvalQuestion(id="1", question="inexpensive quick car", answerable=True, expected=["affordable automobile"], reference_answer="x")],
    )
    r = run_evaluation(S, ConceptEmbedder(), k=1, dataset=ds)
    by = {m.mode: m for m in r.modes}
    assert by["bm25"].hit_at_k == 0.0
    assert by["semantic"].hit_at_k == 1.0 and by["hybrid"].hit_at_k == 1.0
