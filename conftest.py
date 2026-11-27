"""Shared fixtures. Tests never touch the network and never need a model download."""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from cognivault.core.config import AppPaths, Settings
from cognivault.core.embeddings import HashingEmbedder
from cognivault.core.errors import LLMUnavailable
from cognivault.core.vault import Vault


# ------------------------------------------------------------- offline guard
@pytest.fixture(autouse=True)
def only_loopback_network(monkeypatch):
    """Fail any test that tries to open a non-loopback connection (offline guarantee)."""
    import ipaddress
    import socket

    real_connect = socket.socket.connect

    def guarded(self, address, *a, **k):
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, bytes):
            host = host.decode()
        if self.family in (socket.AF_INET, socket.AF_INET6):
            try:
                ok = ipaddress.ip_address(host).is_loopback
            except ValueError:
                ok = host == "localhost"
            if not ok:
                raise AssertionError(f"Test attempted a non-local network connection to {host!r}")
        return real_connect(self, address, *a, **k)

    monkeypatch.setattr(socket.socket, "connect", guarded)


# ------------------------------------------------------------------ fake backends
class ConceptEmbedder:
    """Tiny 'semantic' embedder: synonyms map to the same concept axis.

    Lets us prove that semantic retrieval finds passages that share NO words with the query,
    and that hybrid retrieval beats BM25 on such queries - without any model download.
    """

    is_semantic = True
    name = "concept-test"
    CONCEPTS = {
        "car": 0, "automobile": 0, "vehicle": 0,
        "doctor": 1, "physician": 1, "clinician": 1,
        "cheap": 2, "inexpensive": 2, "affordable": 2,
        "fast": 3, "quick": 3, "rapid": 3,
    }
    DIM = 64

    @property
    def dim(self) -> int:
        return self.DIM

    @property
    def embedder_id(self) -> str:
        return "concept:test:64"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.DIM, dtype="float32")
        for w in re.findall(r"[a-z]+", text.lower()):
            if w in self.CONCEPTS:
                v[self.CONCEPTS[w]] += 3.0
            else:
                v[8 + (sum(map(ord, w)) % (self.DIM - 8))] += 0.3
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts, batch_size=32, progress=None):
        out = np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.DIM), dtype="float32")
        if progress:
            progress(len(texts), len(texts))
        return out.astype("float32")

    def embed_query(self, text):
        return self._vec(text)


class ScriptedLLM:
    """Returns a canned reply (or raises) so generation logic is testable offline."""

    name = "scripted-llm"

    def __init__(self, reply: str | Callable[[str, str], str] = "") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply(system, user) if callable(self.reply) else self.reply


class DownLLM:
    name = "down-llm"

    def generate(self, system, user):
        raise LLMUnavailable("Cannot reach Ollama at http://127.0.0.1:11434.")


class MissingModelEmbedder:
    """Simulates an uninstalled embedding model."""

    is_semantic = True
    name = "missing"

    @property
    def dim(self):
        from cognivault.core.errors import ModelUnavailable
        raise ModelUnavailable("model not installed")

    @property
    def embedder_id(self):
        return self.dim

    def embed(self, *a, **k):
        return self.dim

    def embed_query(self, *a, **k):
        return self.dim


# ------------------------------------------------------------------- file makers
def make_txt(text: str) -> bytes:
    return text.encode("utf-8")


def make_docx(paragraphs: list[tuple[str, str]]) -> bytes:
    """paragraphs: [(style, text)] where style is 'Heading 1' or 'Normal'."""
    from docx import Document

    doc = Document()
    for style, text in paragraphs:
        if style.startswith("Heading"):
            doc.add_heading(text, level=int(style.split()[-1]))
        else:
            doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def make_pdf(pages: list[str]) -> bytes:
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        y = 72
        for line in text.split("\n"):
            page.insert_text((72, y), line, fontsize=11)
            y += 16
    data = doc.tobytes()
    doc.close()
    return data


def make_csv(rows: list[list[str]]) -> bytes:
    import csv

    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return buf.getvalue().encode("utf-8")


def make_xlsx(sheets: dict[str, list[list[str]]]) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ----------------------------------------------------------------------- fixtures
@pytest.fixture
def paths(tmp_path: Path) -> AppPaths:
    return AppPaths(home=tmp_path / "home")


@pytest.fixture
def settings() -> Settings:
    return Settings(embedding_backend="hashing", chunk_size=300, chunk_overlap=50, top_k=4)


@pytest.fixture
def vault(paths, settings) -> Vault:
    v = Vault(paths=paths, settings=settings, embedder=HashingEmbedder(), llm=ScriptedLLM("Answer [S1]."))
    yield v
    v.db.close()


@pytest.fixture
def ws(vault):
    return vault.create_workspace("Test")


CORPUS = {
    "photosynthesis.txt": (
        "Photosynthesis is the process by which green plants convert sunlight into chemical energy. "
        "Chlorophyll in the chloroplasts absorbs light, and the plant produces glucose and oxygen "
        "from carbon dioxide and water."
    ),
    "networking.txt": (
        "The TCP three-way handshake establishes a reliable connection using SYN, SYN-ACK and ACK "
        "packets. UDP, by contrast, is connectionless and does not guarantee delivery."
    ),
    "finance.txt": (
        "The company reported quarterly revenue of 4.2 million dollars, up twelve percent year over "
        "year, driven by subscription growth in the enterprise segment."
    ),
}


@pytest.fixture
def corpus_ws(vault, ws):
    for name, text in CORPUS.items():
        res = vault.import_file(ws.id, name, make_txt(text))
        assert res.status == "added", res.message
    return ws
