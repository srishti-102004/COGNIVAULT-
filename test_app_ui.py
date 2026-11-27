"""Smoke tests: every page renders without exceptions, including with models missing."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from cognivault.core.config import AppPaths, Settings
from cognivault.core.embeddings import HashingEmbedder
from cognivault.core.vault import Vault

from .conftest import ScriptedLLM, make_txt

PAGES = ["Dashboard", "Knowledge Library", "Document Chat", "Search Explorer", "Compare Documents", "Learning Studio", "Knowledge Map", "Evaluation Lab", "Privacy & Offline", "Settings"]


@pytest.fixture
def seeded_home(tmp_path, monkeypatch):
    home = tmp_path / "ui_home"
    monkeypatch.setenv("COGNIVAULT_HOME", str(home))
    v = Vault(paths=AppPaths(home=home), settings=Settings(embedding_backend="hashing", llm_model="nonexistent:1b"), embedder=HashingEmbedder(), llm=ScriptedLLM("x"))
    w = v.create_workspace("Demo")
    v.import_file(w.id, "net.txt", make_txt("The TCP three-way handshake uses SYN, SYN-ACK and ACK packets."))
    v.db.close()
    return home


def _run(page=None):
    from streamlit.runtime.caching import cache_resource
    cache_resource.clear()
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=150)
    if page:
        at.session_state["page"] = page
    return at.run()


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(seeded_home, page):
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]


def test_empty_install_shows_onboarding(tmp_path, monkeypatch):
    monkeypatch.setenv("COGNIVAULT_HOME", str(tmp_path / "fresh"))
    for page in PAGES:
        at = _run(page)
        assert not at.exception, (page, [e.value for e in at.exception])
    at = _run("Dashboard")
    assert any("create a workspace" in i.value.lower() for i in at.info)


def test_chat_degrades_gracefully_when_ollama_is_down(seeded_home):
    at = _run("Document Chat")
    at.chat_input[0].set_value("How does the TCP handshake work?").run()
    assert not at.exception, [e.value for e in at.exception]
    # the real OllamaClient with a missing server: answer is an error message, not a crash
    texts = " ".join(m.value for m in at.markdown) + " ".join(e.value for e in at.error)
    assert "Ollama" in texts or "ollama" in texts


@pytest.fixture
def two_docs_home(tmp_path, monkeypatch):
    home = tmp_path / "ui_home2"
    monkeypatch.setenv("COGNIVAULT_HOME", str(home))
    v = Vault(paths=AppPaths(home=home), settings=Settings(embedding_backend="hashing", llm_model="nonexistent:1b"), embedder=HashingEmbedder(), llm=ScriptedLLM("x"))
    w = v.create_workspace("Demo")
    v.import_file(w.id, "policy_v1.txt", make_txt("Refunds are allowed within 14 days of purchase. Shipping is free for all orders. The office opens at nine."))
    v.import_file(w.id, "policy_v2.txt", make_txt("Refunds are allowed within 30 days of purchase. Shipping is free for all orders. The warranty lasts two years."))
    v.import_file(w.id, "net.txt", make_txt("The TCP handshake uses SYN and ACK packets. The handshake establishes a reliable connection. TCP handshake packets carry flags."))
    v.db.close()
    return home


def test_compare_page_finds_the_changed_number(two_docs_home):
    at = _run("Compare Documents")
    assert not at.exception, [e.value for e in at.exception]
    # choose policy_v1 (A) and policy_v2 (B) by label, then run
    names = [o for o in at.selectbox(key="cmp_a").options]
    at.selectbox(key="cmp_a").select(next(n for n in names if "policy_v1" in str(n)))
    at.selectbox(key="cmp_b").select(next(n for n in names if "policy_v2" in str(n)))
    at.button[[b.label for b in at.button].index("Compare")].click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "14 days" in text and "30 days" in text


def test_knowledge_map_page_lists_topics(two_docs_home):
    at = _run("Knowledge Map")
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox, "topic selector should be present when topics exist"


def test_evaluation_page_runs_and_reports_real_numbers(two_docs_home):
    at = _run("Evaluation Lab")
    assert not at.exception, [e.value for e in at.exception]
    at.button[[b.label for b in at.button].index("Run evaluation")].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    text = " ".join(m.value for m in at.markdown)
    assert "bm25" in text and "hybrid" in text and "MRR" in text


def test_learning_page_reports_llm_problem_without_crashing(two_docs_home):
    at = _run("Learning Studio")
    at.button[[b.label for b in at.button].index("Generate")].click().run()
    assert not at.exception, [e.value for e in at.exception]
    texts = " ".join(e.value for e in at.error) + " ".join(w.value for w in at.warning) + " ".join(m.value for m in at.markdown)
    assert "ollama" in texts.lower()


def test_chat_streams_and_shows_validated_citations(tmp_path, monkeypatch):
    """Full UI path: fake local Ollama streams an answer; the page ends with a validated citation."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"models": [{"name": "fake:1b"}]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
            for piece in ["The handshake uses ", "SYN, SYN-ACK and ACK ", "packets [S1]."]:
                self.wfile.write((json.dumps({"message": {"content": piece}, "done": False}) + "\n").encode())
            self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())

    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        home = tmp_path / "stream_home"
        monkeypatch.setenv("COGNIVAULT_HOME", str(home))
        host = f"http://127.0.0.1:{srv.server_address[1]}"
        v = Vault(paths=AppPaths(home=home), settings=Settings(embedding_backend="hashing", llm_model="fake:1b", ollama_host=host), embedder=HashingEmbedder(), llm=ScriptedLLM("x"))
        w = v.create_workspace("Demo")
        v.import_file(w.id, "net.txt", make_txt("The TCP three-way handshake uses SYN, SYN-ACK and ACK packets."))
        v.db.close()
        at = _run("Document Chat")
        at.chat_input[0].set_value("How does the TCP handshake work?").run()
        assert not at.exception, [e.value for e in at.exception]
        assert not at.error, [e.value for e in at.error]
        assert any("net.txt" in e.label for e in at.expander), "citation evidence panel for net.txt expected"
        assert any("SYN, SYN-ACK and ACK" in m.value for m in at.markdown)
        # the answer was persisted with its citation
        v2 = Vault(paths=AppPaths(home=home), embedder=HashingEmbedder(), llm=ScriptedLLM("x"))
        msgs = v2.db.get_messages(v2.db.list_conversations(w.id)[0]["id"])
        assert msgs[1]["citations"] and msgs[1]["citations"][0].filename == "net.txt"
        v2.db.close()
    finally:
        srv.shutdown()


def test_app_has_no_statements_streamlit_would_auto_display():
    """Streamlit 'magic' displays any bare expression (e.g. `st.a() if x else st.b()`), which crashed
    the Search page for a real user. Keep UI code to plain statements."""
    import ast

    src = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    bad = [
        n.lineno for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Expr) and not isinstance(n.value, (ast.Call, ast.Await))
        and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    assert bad == [], f"bare expression statements at lines {bad}"


def test_search_page_runs_a_real_search_and_shows_inspector(two_docs_home):
    at = _run("Search Explorer")
    assert not at.exception, [e.value for e in at.exception]
    at.text_input[0].set_value("TCP handshake").run()
    at.button[[b.label for b in at.button].index("Search")].click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "net.txt" in text, "result table should list the matching document"
    assert any("RAG Inspector" in e.label for e in at.expander)
    # a stage with no hits (tiny corpus) must render its empty message, not crash: switch to BM25 with a nonsense word
    at.text_input[0].set_value("zzzqqqxxx").run()
    at.button[[b.label for b in at.button].index("Search")].click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_library_index_health_check_runs(two_docs_home):
    at = _run("Knowledge Library")
    assert not at.exception, [e.value for e in at.exception]
    labels = [b.label for b in at.button]
    check = next(b for b in at.button if "check" in b.label.lower())
    check.click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("agree" in s.value for s in at.success)
