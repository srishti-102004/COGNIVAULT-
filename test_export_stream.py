import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cognivault.core.config import Settings
from cognivault.core.errors import LLMUnavailable
from cognivault.core.export import conversation_to_markdown, flashcards_to_csv, markdown_to_pdf
from cognivault.core.llm import OllamaClient

from .conftest import ScriptedLLM, make_pdf, make_txt


# --------------------------------------------------------------------- streaming
class StreamingOllama(BaseHTTPRequestHandler):
    mode = "ok"

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        assert body["stream"] is True
        if StreamingOllama.mode == "missing":
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        chunks = ["The handshake", " uses SYN", " [S1]."]
        for c in chunks:
            self.wfile.write((json.dumps({"message": {"content": c}, "done": False}) + "\n").encode())
        if StreamingOllama.mode == "error":
            self.wfile.write((json.dumps({"error": "out of memory"}) + "\n").encode())
            return
        self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())


@pytest.fixture
def stream_server():
    srv = HTTPServer(("127.0.0.1", 0), StreamingOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    StreamingOllama.mode = "ok"
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_ollama_stream_yields_pieces(stream_server):
    c = OllamaClient(Settings(ollama_host=stream_server, llm_model="x"))
    assert list(c.stream("s", "u")) == ["The handshake", " uses SYN", " [S1]."]


def test_ollama_stream_errors_are_clear(stream_server):
    c = OllamaClient(Settings(ollama_host=stream_server, llm_model="x"))
    StreamingOllama.mode = "missing"
    with pytest.raises(LLMUnavailable, match="ollama pull"):
        list(c.stream("s", "u"))
    StreamingOllama.mode = "error"
    with pytest.raises(LLMUnavailable, match="out of memory"):
        list(c.stream("s", "u"))


def test_ask_streams_draft_then_returns_validated_answer(corpus_ws, vault):
    class StreamingLLM(ScriptedLLM):
        def stream(self, system, user):
            for p in ["Handshake uses SYN ", "[S1]. Fake ", "[S77]."]:
                yield p

    vault.llm = StreamingLLM("")
    seen: list[str] = []
    ans, _ = vault.ask(corpus_ws.id, "How does the TCP handshake work?", on_token=seen.append)
    assert seen[0] == "Handshake uses SYN " and seen[-1] == "Handshake uses SYN [S1]. Fake [S77]."
    assert len(seen) == 3  # one callback per streamed piece, text-so-far each time
    # the final answer is validated even though the streamed draft contained [S77]
    assert ans.invalid_labels == ["S77"] and "S77" not in ans.text


def test_on_token_works_with_non_streaming_backend(corpus_ws, vault):
    vault.llm = ScriptedLLM("The handshake uses SYN [S1].")
    seen: list[str] = []
    ans, _ = vault.ask(corpus_ws.id, "How does the TCP handshake work?", on_token=seen.append)
    assert seen == ["The handshake uses SYN [S1]."] and ans.status == "answered"


def test_stream_interrupted_midway_returns_error_answer(corpus_ws, vault):
    class Broken(ScriptedLLM):
        def stream(self, system, user):
            yield "partial "
            raise LLMUnavailable("The connection to Ollama was interrupted.")

    vault.llm = Broken("")
    ans, _ = vault.ask(corpus_ws.id, "How does the TCP handshake work?", on_token=lambda t: None)
    assert ans.status == "error" and "interrupted" in ans.text


# ------------------------------------------------------------------------ export
def test_markdown_export_contains_citations_and_sources(vault, ws):
    vault.import_file(ws.id, "r.pdf", make_pdf(["Intro.", "The pump failed on Tuesday."]))
    vault.llm = ScriptedLLM("The pump failed on Tuesday [S1].")
    _, conv = vault.ask(ws.id, "When did the pump fail?")
    md = conversation_to_markdown(vault.db, conv, "Test")
    assert "## You" in md and "## Cognivault" in md
    assert "[S1] r.pdf, page 2" in md
    assert "## Cited passages" in md and "> The pump failed on Tuesday." in md


def test_export_omits_text_of_deleted_sources(vault, ws):
    vault.import_file(ws.id, "s.txt", make_txt("The vault passphrase rotates every ninety days."))
    vault.llm = ScriptedLLM("It rotates every ninety days [S1].")
    _, conv = vault.ask(ws.id, "How often does the passphrase rotate?")
    vault.delete_document(vault.list_documents(ws.id)[0].id)
    md = conversation_to_markdown(vault.db, conv)
    assert "(source deleted)" in md and "ninety days." not in md.split("## Cited passages")[1]


def test_pdf_export_is_a_real_pdf_with_the_text(vault, ws):
    vault.import_file(ws.id, "s.txt", make_txt("Backups run nightly at two in the morning."))
    vault.llm = ScriptedLLM("Backups run nightly [S1].")
    _, conv = vault.ask(ws.id, "When do backups run?")
    pdf = markdown_to_pdf(conversation_to_markdown(vault.db, conv, "Test"))
    assert pdf.startswith(b"%PDF")
    import pymupdf as fitz
    doc = fitz.open(stream=pdf, filetype="pdf")
    text = "".join(p.get_text() for p in doc)
    assert "Backups run nightly" in text and "Cited passages" in text


def test_pdf_export_paginates_long_content():
    md = "# Long\n\n" + "\n\n".join(f"## Section {i}\n\n" + ("word " * 200) for i in range(30))
    import pymupdf as fitz
    assert fitz.open(stream=markdown_to_pdf(md), filetype="pdf").page_count > 3


def test_flashcards_csv():
    out = flashcards_to_csv([{"question": "What is SYN?", "answer": "A, B; \"quoted\"", "citations": []}])
    assert out.strip() == 'What is SYN?,"A, B; ""quoted"""'
