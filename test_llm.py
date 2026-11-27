"""OllamaClient against a throwaway loopback HTTP server (no real Ollama needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cognivault.core.config import Settings
from cognivault.core.errors import LLMUnavailable
from cognivault.core.llm import OllamaClient


def _serve(handler_cls):
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class FakeOllama(BaseHTTPRequestHandler):
    last_body: dict = {}

    def log_message(self, *a):  # silence
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send(200, {"models": [{"name": "llama3.2:3b"}]})
        else:
            self._send(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        FakeOllama.last_body = body
        if body["model"] != "llama3.2:3b":
            self._send(404, {"error": "model not found"})
        else:
            self._send(200, {"message": {"role": "assistant", "content": "Hello from the local model [S1]."}})


@pytest.fixture
def server():
    srv, url = _serve(FakeOllama)
    yield url
    srv.shutdown()


def test_status_and_generate(server):
    client = OllamaClient(Settings(ollama_host=server, llm_model="llama3.2:3b", temperature=0.2))
    st = client.status()
    assert st["reachable"] and st["model_installed"] and st["models"] == ["llama3.2:3b"]
    assert client.generate("sys", "user") == "Hello from the local model [S1]."
    body = FakeOllama.last_body
    assert body["stream"] is False and body["options"]["temperature"] == 0.2
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_missing_model_gives_pull_command(server):
    client = OllamaClient(Settings(ollama_host=server, llm_model="mistral:7b"))
    assert not client.status()["model_installed"]
    with pytest.raises(LLMUnavailable, match="ollama pull mistral:7b"):
        client.generate("s", "u")


def test_server_down_is_reported_not_raised_by_status():
    client = OllamaClient(Settings(ollama_host="http://127.0.0.1:9"))  # nothing listens on port 9
    st = client.status()
    assert st["reachable"] is False and "ollama serve" in st["message"]
    with pytest.raises(LLMUnavailable, match="Cannot reach Ollama"):
        client.generate("s", "u")


def test_session_ignores_proxy_environment(monkeypatch, server):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:3128")
    client = OllamaClient(Settings(ollama_host=server))
    assert client._session.trust_env is False
    assert client.status()["reachable"]
