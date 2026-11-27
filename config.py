"""Application settings and filesystem layout.

Settings are validated with Pydantic and persisted in SQLite (see ``db.py``).
Nothing in this module touches the network.
"""
from __future__ import annotations

import os
from ipaddress import ip_address
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator, model_validator

from .errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = PROJECT_ROOT / "assets"


class AppPaths(BaseModel):
    """Where Cognivault keeps data on disk. Shown on the Privacy page."""

    home: Path

    @classmethod
    def default(cls) -> "AppPaths":
        env = os.environ.get("COGNIVAULT_HOME")
        return cls(home=Path(env).expanduser() if env else PROJECT_ROOT / "vault_data")

    @property
    def db_path(self) -> Path:
        return self.home / "cognivault.sqlite3"

    @property
    def uploads_dir(self) -> Path:
        return self.home / "uploads"

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    def ensure(self) -> "AppPaths":
        for p in (self.home, self.uploads_dir, self.models_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self


def validate_local_host(url: str) -> str:
    """Only allow loopback hosts so a typo can never silently route to the cloud."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ConfigError(f"Invalid LLM host URL: {url!r}")
    host = parsed.hostname
    if host == "localhost":
        return url.rstrip("/")
    try:
        if ip_address(host).is_loopback:
            return url.rstrip("/")
    except ValueError:
        pass
    raise ConfigError(
        f"LLM host {host!r} is not a loopback address. Cognivault only talks to a local "
        "Ollama server (localhost / 127.0.0.1 / ::1)."
    )


class Settings(BaseModel):
    # Chunking
    chunk_size: int = Field(900, ge=100, le=4000)
    chunk_overlap: int = Field(150, ge=0)

    # Retrieval
    top_k: int = Field(6, ge=1, le=30)
    candidate_k: int = Field(30, ge=1, le=200)
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(60, ge=1, le=500)
    semantic_weight: float = Field(0.5, ge=0.0, le=1.0)
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Embeddings (local only; models are never downloaded automatically)
    embedding_backend: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(32, ge=1, le=256)

    # Local LLM (Ollama)
    ollama_host: str = "http://127.0.0.1:11434"
    llm_model: str = "llama3.2:3b"
    temperature: float = Field(0.1, ge=0.0, le=1.0)
    num_predict: int = Field(512, ge=32, le=4096)
    num_ctx: int = Field(4096, ge=1024, le=32768)
    request_timeout_s: int = Field(240, ge=10, le=1800)

    # Grounding
    max_context_chars: int = Field(6000, ge=500, le=40000)
    min_keyword_coverage: float = Field(0.34, ge=0.0, le=1.0)
    min_semantic_score: float = Field(0.35, ge=0.0, le=1.0)
    strict_citations: bool = True

    # Files
    max_file_mb: int = Field(50, ge=1, le=500)

    # UI
    theme: Literal["dark", "light"] = "dark"

    @field_validator("ollama_host")
    @classmethod
    def _local_only(cls, v: str) -> str:
        return validate_local_host(v)

    @model_validator(mode="after")
    def _overlap_ok(self) -> "Settings":
        if self.chunk_overlap > self.chunk_size // 2:
            raise ValueError("chunk_overlap must be at most half of chunk_size")
        return self
