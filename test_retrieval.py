import numpy as np
import pytest

from cognivault.core.config import Settings
from cognivault.core.errors import CognivaultError, ModelUnavailable
from cognivault.core.index import LexicalIndex, VectorIndex
from cognivault.core.vault import Vault

from .conftest import CORPUS, ConceptEmbedder, MissingModelEmbedder, ScriptedLLM, make_txt


# ------------------------------------------------------------------ BM25 index
def test_bm25_ranks_matching_doc_first():
    lx = LexicalIndex()
    lx.add(1, "photosynthesis converts sunlight into energy in plants")
    lx.add(2, "tcp handshake uses syn and ack packets")
    lx.add(3, "quarterly revenue grew twelve percent")
    assert lx.search("tcp handshake", 3)[0][0] == 2
    assert lx.search("revenue", 3)[0][0] == 3


def test_bm25_scores_are_positive_even_on_tiny_corpus():
    lx = LexicalIndex()
    lx.add(1, "the cat sat on the mat")
    res = lx.search("cat", 5)
    assert res and res[0][1] > 0


def test_bm25_incremental_remove_and_readd():
    lx = LexicalIndex()
    lx.add(1, "alpha beta")
    lx.add(2, "beta gamma")
    lx.remove(1)
    assert lx.ids() == {2}
    assert lx.search("alpha", 5) == []
    lx.add(2, "delta")  # re-add replaces
    assert lx.search("gamma", 5) == [] and lx.search("delta", 5)[0][0] == 2


def test_bm25_allowed_filter():
    lx = LexicalIndex()
    lx.add(1, "shared term here")
    lx.add(2, "shared term there")
    assert [c for c, _ in lx.search("shared", 5, allowed={2})] == [2]


# ------------------------------------------------------------------ FAISS index
def test_faiss_add_search_remove():
    vi = VectorIndex(4)
    vecs = np.eye(4, dtype="float32")
    vi.add([10, 11, 12, 13], vecs)
    assert vi.search(vecs[2], 1)[0][0] == 12
    vi.remove([12])
    assert 12 not in vi.ids() and len(vi) == 3
    assert vi.search(vecs[2], 1)[0][0] != 12


def test_faiss_allowed_filter_and_shape_check():
    vi = VectorIndex(4)
    vi.add([1, 2], np.eye(4, dtype="float32")[:2])
    assert [i for i, _ in vi.search(np.array([1, 0, 0, 0], dtype="float32"), 5, allowed={2})] == [2]
    with pytest.raises(ValueError):
        vi.add([3], np.zeros((1, 7), dtype="float32"))


# --------------------------------------------------------------- vault retrieval
@pytest.mark.parametrize("mode", ["semantic", "bm25", "hybrid"])
def test_each_mode_finds_the_right_document(corpus_ws, vault, mode):
    trace = vault.search(corpus_ws.id, "How does the TCP handshake work?", mode=mode, k=3)
    assert trace.final[0].filename == "networking.txt"
    assert trace.timings_ms["total"] >= 0


def test_trace_exposes_all_stages(corpus_ws, vault):
    trace = vault.search(corpus_ws.id, "company revenue growth", mode="hybrid", k=2)
    assert trace.semantic and trace.bm25 and trace.fused
    top = trace.final[0]
    assert top.bm25_rank is not None and top.semantic_rank is not None
    assert top.chunk.page is None and top.filename == "finance.txt"
    assert {"embed_query", "semantic_search", "bm25_search", "fusion", "total"} <= set(trace.timings_ms)


def test_weighted_fusion_scores_in_unit_range(corpus_ws, vault):
    vault.update_settings(fusion="weighted", semantic_weight=0.6)
    trace = vault.search(corpus_ws.id, "photosynthesis sunlight", mode="hybrid", k=3)
    assert all(0.0 <= h.score <= 1.0 + 1e-9 for h in trace.fused)
    assert trace.final[0].filename == "photosynthesis.txt"


def test_document_filter_restricts_results(corpus_ws, vault):
    docs = {d.filename: d.id for d in vault.list_documents(corpus_ws.id)}
    trace = vault.search(corpus_ws.id, "revenue", mode="hybrid", doc_ids=[docs["networking.txt"]])
    assert all(h.filename == "networking.txt" for h in trace.final + trace.semantic + trace.bm25)


def test_empty_and_oversized_queries_rejected(corpus_ws, vault):
    with pytest.raises(CognivaultError):
        vault.search(corpus_ws.id, "   ")
    with pytest.raises(CognivaultError):
        vault.search(corpus_ws.id, "x" * 2001)


def test_hybrid_beats_bm25_when_query_shares_no_words(paths):
    """Semantic matching finds 'automobile' for 'car'; BM25 cannot."""
    s = Settings(embedding_backend="hashing", chunk_size=300, chunk_overlap=50, top_k=2)
    v = Vault(paths=paths, settings=s, embedder=ConceptEmbedder(), llm=ScriptedLLM("x"))
    w = v.create_workspace("syn")
    v.import_file(w.id, "autos.txt", make_txt("An affordable automobile with rapid acceleration was announced."))
    v.import_file(w.id, "cooking.txt", make_txt("Boil the pasta in salted water for ten minutes."))
    query = "inexpensive quick car"
    assert v.search(w.id, query, mode="bm25").final == []
    sem = v.search(w.id, query, mode="semantic")
    assert sem.final[0].filename == "autos.txt"
    assert v.search(w.id, query, mode="hybrid").final[0].filename == "autos.txt"


def test_bm25_mode_works_without_embedding_model(paths):
    """No silent fallback: BM25 is an explicit mode; hybrid/semantic raise clearly."""
    s = Settings(embedding_backend="hashing")
    v = Vault(paths=paths, settings=s, embedder=MissingModelEmbedder(), llm=ScriptedLLM("x"))
    w = v.create_workspace("nomodel")
    res = v.import_file(w.id, "a.txt", make_txt("Keyword search still works offline without a model."))
    assert res.status == "added" and "pending" in res.message
    assert v.search(w.id, "keyword search", mode="bm25").final
    with pytest.raises(ModelUnavailable):
        v.search(w.id, "keyword search", mode="hybrid")
    assert v.embedding_status()["ok"] is False
