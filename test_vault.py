from pathlib import Path

import pytest

from cognivault.core.config import Settings
from cognivault.core.embeddings import HashingEmbedder
from cognivault.core.errors import NotFound
from cognivault.core.vault import Vault

from .conftest import CORPUS, ScriptedLLM, make_csv, make_docx, make_pdf, make_txt, make_xlsx


# --------------------------------------------------------------- import formats
def test_all_supported_formats_import_and_are_searchable(vault, ws):
    files = {
        "a.pdf": make_pdf(["The reactor coolant pump failed on Tuesday.", "Maintenance logged the failure."]),
        "b.docx": make_docx([("Heading 1", "Safety"), ("Normal", "Wear a helmet in the warehouse.")]),
        "c.txt": make_txt("The warehouse closes at nine in the evening."),
        "d.csv": make_csv([["city", "population"], ["Chennai", "7000000"], ["Mumbai", "12000000"]]),
        "e.xlsx": make_xlsx({"Budget": [["item", "amount"], ["Servers", "5000"]]}),
    }
    for name, data in files.items():
        res = vault.import_file(ws.id, name, data)
        assert res.status == "added", (name, res.message)
    assert vault.search(ws.id, "reactor coolant pump", mode="bm25").final[0].chunk.page == 1
    assert vault.search(ws.id, "helmet warehouse", mode="bm25").final[0].chunk.section == "Safety"
    assert "Chennai" in vault.search(ws.id, "Chennai population", mode="bm25").final[0].chunk.text
    assert vault.search(ws.id, "Servers amount", mode="bm25").final[0].filename == "e.xlsx"


def test_pdf_citation_carries_page_number(vault, ws):
    vault.import_file(ws.id, "report.pdf", make_pdf(["Intro text about weather.", "Findings: the pump failed on Tuesday."]))
    vault.llm = ScriptedLLM("The pump failed on Tuesday [S1].")
    ans, _ = vault.ask(ws.id, "When did the pump fail?")
    assert ans.status == "answered"
    assert ans.citations[0].page == 2 and ans.citations[0].filename == "report.pdf"


def test_bad_files_fail_cleanly(vault, ws):
    for name, data in [("x.exe", b"MZ"), ("e.txt", b""), ("bad.pdf", b"nope"), ("huge.txt", b"a" * (51 * 1024 * 1024))]:
        res = vault.import_file(ws.id, name, data)
        assert res.status == "failed" and res.message
    assert vault.list_documents(ws.id) == []


# ------------------------------------------------------ duplicates & incremental
def test_duplicate_content_is_detected_even_with_new_name(vault, ws):
    data = make_txt(CORPUS["finance.txt"])
    assert vault.import_file(ws.id, "finance.txt", data).status == "added"
    dup = vault.import_file(ws.id, "copy_of_finance.txt", data)
    assert dup.status == "duplicate" and "finance.txt" in dup.message
    assert len(vault.list_documents(ws.id)) == 1
    assert vault.db.stats()["chunks"] == vault.list_documents(ws.id)[0].n_chunks


def test_same_content_allowed_in_different_workspaces(vault):
    a, b = vault.create_workspace("A"), vault.create_workspace("B")
    data = make_txt("Shared content about astronomy.")
    assert vault.import_file(a.id, "x.txt", data).status == "added"
    assert vault.import_file(b.id, "x.txt", data).status == "added"


def test_changed_file_replaces_old_version_and_reindexes_only_it(vault, ws):
    vault.import_file(ws.id, "policy.txt", make_txt("Refunds are allowed within 14 days of purchase."))
    vault.import_file(ws.id, "other.txt", make_txt("The office is located on the third floor."))
    other_ids = vault.db.chunk_ids_for_docs([vault.db.find_doc_by_name(ws.id, "other.txt").id])
    old_doc = vault.db.find_doc_by_name(ws.id, "policy.txt")

    res = vault.import_file(ws.id, "policy.txt", make_txt("Refunds are allowed within 30 days of purchase."))
    assert res.status == "updated" and res.replaced_document_id == old_doc.id
    docs = {d.filename for d in vault.list_documents(ws.id)}
    assert docs == {"policy.txt", "other.txt"}
    # untouched document keeps identical chunk ids -> it was not re-indexed
    assert vault.db.chunk_ids_for_docs([vault.db.find_doc_by_name(ws.id, "other.txt").id]) == other_ids
    hit = vault.search(ws.id, "refund days", mode="hybrid").final[0]
    assert "30 days" in hit.chunk.text and "14 days" not in hit.chunk.text
    assert vault.check_consistency(ws.id).ok


def test_incremental_import_does_not_recompute_existing_embeddings(paths, settings):
    class CountingEmbedder(HashingEmbedder):
        calls = 0

        def embed(self, texts, batch_size=32, progress=None):
            CountingEmbedder.calls += len(texts)
            return super().embed(texts, batch_size, progress)

    v = Vault(paths=paths, settings=settings, embedder=CountingEmbedder(), llm=ScriptedLLM("x"))
    w = v.create_workspace("inc")
    v.import_file(w.id, "a.txt", make_txt("alpha " * 200))
    first = CountingEmbedder.calls
    v.search(w.id, "alpha")  # builds index; must not re-embed stored chunks
    v.import_file(w.id, "b.txt", make_txt("beta " * 200))
    v.search(w.id, "beta")
    b_chunks = v.db.get_document(v.db.find_doc_by_name(w.id, "b.txt").id).n_chunks
    # queries embed 1 text each; only b's chunks were newly embedded for documents
    assert CountingEmbedder.calls == first + b_chunks + 2


# --------------------------------------------------------------------- deletion
def test_delete_document_removes_everything(vault, ws):
    vault.import_file(ws.id, "secret.txt", make_txt("The launch code is swordfish seven."))
    vault.import_file(ws.id, "keep.txt", make_txt("Public notes about gardening and soil."))
    doc = vault.db.find_doc_by_name(ws.id, "secret.txt")
    stored = Path(doc.stored_path)
    assert stored.exists()
    vault.search(ws.id, "swordfish")  # force vector index to be built
    vault.llm = ScriptedLLM("The code is swordfish seven [S1].")
    ans, conv = vault.ask(ws.id, "What is the launch code?")
    assert ans.citations

    summary = vault.delete_document(doc.id)
    assert summary["file_removed"] and summary["chunks_removed"] >= 1
    assert not stored.exists()
    assert vault.db.stats()["chunks"] == vault.db.get_document(vault.db.find_doc_by_name(ws.id, "keep.txt").id).n_chunks
    assert vault.db.stats()["chunk_vectors"] == vault.db.stats()["chunks"]
    for mode in ("bm25", "semantic", "hybrid"):
        assert all(h.filename != "secret.txt" for h in vault.search(ws.id, "swordfish launch code", mode=mode).final)
    report = vault.check_consistency(ws.id)
    assert report.ok, report
    # chat history no longer retains the deleted document's text in citations
    msgs = vault.db.get_messages(conv)
    cites = [c for m in msgs for c in m["citations"]]
    assert cites and all(c.deleted and c.excerpt == "" for c in cites)
    with pytest.raises(NotFound):
        vault.db.get_document(doc.id)


def test_delete_can_purge_conversations_that_cited_it(vault, ws):
    vault.import_file(ws.id, "s.txt", make_txt("The password rotation interval is ninety days."))
    vault.llm = ScriptedLLM("Ninety days [S1].")
    _, conv = vault.ask(ws.id, "What is the password rotation interval?")
    doc = vault.list_documents(ws.id)[0]
    out = vault.delete_document(doc.id, purge_conversations=True)
    assert out["conversations_deleted"] == 1
    assert vault.db.list_conversations(ws.id) == []


def test_shared_stored_file_survives_until_last_reference(vault):
    a, b = vault.create_workspace("A"), vault.create_workspace("B")
    data = make_txt("Identical file in two workspaces.")
    vault.import_file(a.id, "f.txt", data)
    vault.import_file(b.id, "f.txt", data)
    da, db_ = vault.list_documents(a.id)[0], vault.list_documents(b.id)[0]
    assert da.stored_path == db_.stored_path
    vault.delete_document(da.id)
    assert Path(db_.stored_path).exists()
    vault.delete_document(db_.id)
    assert not Path(db_.stored_path).exists()


def test_delete_workspace_removes_all_data(vault, ws, paths):
    vault.import_file(ws.id, "a.txt", make_txt("Some content to delete soon."))
    vault.ask(ws.id, "content delete")
    vault.delete_workspace(ws.id)
    stats = vault.db.stats()
    assert stats["documents"] == stats["chunks"] == stats["chunk_vectors"] == stats["conversations"] == stats["messages"] == 0
    assert list(paths.uploads_dir.iterdir()) == []


# --------------------------------------------------------- consistency & repair
def test_consistency_detects_and_repairs_drift(vault, ws):
    vault.import_file(ws.id, "a.txt", make_txt("First document about rivers and lakes."))
    vault.import_file(ws.id, "b.txt", make_txt("Second document about mountains and valleys."))
    vault.search(ws.id, "rivers")
    assert vault.check_consistency(ws.id).ok

    idx = vault._indexes[ws.id]
    victim = sorted(idx.lexical.ids())[0]
    idx.lexical.remove(victim)
    idx.vector.remove([victim])
    idx.lexical.add(99999, "ghost entry")
    report = vault.check_consistency(ws.id)
    assert not report.ok
    assert victim in report.missing_in_lexical_index and 99999 in report.orphan_in_lexical_index
    assert victim in report.missing_in_vector_index

    assert vault.reindex_workspace(ws.id).ok


def test_missing_upload_file_is_reported(vault, ws):
    vault.import_file(ws.id, "a.txt", make_txt("Some text for the file check."))
    doc = vault.list_documents(ws.id)[0]
    Path(doc.stored_path).unlink()
    assert doc.id in vault.check_consistency(ws.id).missing_upload_files


def test_switching_embedding_model_embeds_missing_vectors_only(vault, ws):
    vault.import_file(ws.id, "a.txt", make_txt("Alpha beta gamma delta epsilon."))
    n = vault.db.stats()["chunks"]
    assert vault.db.vector_counts(ws.id) == {"hashing:v1:512": n}
    vault.embedder = HashingEmbedder(dim=128)  # a different embedder id
    vault._embedder_override = None
    idx = vault._indexes[ws.id]
    idx.vector = None
    assert vault.search(ws.id, "alpha", mode="semantic").final
    assert vault.db.vector_counts(ws.id) == {"hashing:v1:512": n, "hashing:v1:128": n}
    assert vault.db.drop_vectors(ws.id, keep_embedder_id="hashing:v1:128") == n


# ------------------------------------------------------------------ persistence
def test_data_and_history_persist_across_restart(paths, settings):
    v1 = Vault(paths=paths, settings=settings, embedder=HashingEmbedder(), llm=ScriptedLLM("Rivers are long [S1]."))
    w = v1.create_workspace("Persist")
    v1.import_file(w.id, "geo.txt", make_txt("Rivers are long bodies of flowing water."))
    ans, conv = v1.ask(w.id, "What are rivers?")
    assert ans.status == "answered"
    v1.update_settings(top_k=3, theme="light")
    v1.db.close()

    v2 = Vault(paths=paths, embedder=HashingEmbedder(), llm=ScriptedLLM("x"))
    assert v2.settings.top_k == 3 and v2.settings.theme == "light"
    assert [x.name for x in v2.list_workspaces()] == ["Persist"]
    assert v2.list_documents(w.id)[0].filename == "geo.txt"
    msgs = v2.db.get_messages(conv)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["citations"][0].filename == "geo.txt"
    assert v2.search(w.id, "flowing water", mode="hybrid").final  # indexes rebuilt from SQLite
    assert v2.check_consistency(w.id).ok


# --------------------------------------------------------------------- settings
def test_settings_validation(vault):
    with pytest.raises(ValueError):
        vault.update_settings(chunk_size=300, chunk_overlap=250)
    with pytest.raises(ValueError):
        vault.update_settings(ollama_host="https://api.openai.com")
    assert vault.settings.chunk_overlap == 50  # unchanged after failed update


def test_workspace_name_rules(vault):
    vault.create_workspace("Alpha")
    with pytest.raises(ValueError):
        vault.create_workspace("Alpha")
    with pytest.raises(ValueError):
        vault.create_workspace("   ")
