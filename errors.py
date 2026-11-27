"""Typed errors so the UI can show clear, actionable messages."""
from __future__ import annotations


class CognivaultError(Exception):
    """Base class for all expected, user-facing errors."""


class IngestError(CognivaultError):
    """A file could not be read, validated, or converted to text."""


class ModelUnavailable(CognivaultError):
    """A required local model (embedding / reranker) is not installed locally."""


class LLMUnavailable(CognivaultError):
    """The local LLM server (Ollama) is not reachable or the model is not installed."""


class ConfigError(CognivaultError, ValueError):
    """Invalid configuration (for example a non-local LLM host)."""


class NotFound(CognivaultError):
    """A workspace, document or conversation does not exist."""
