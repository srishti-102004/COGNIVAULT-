"""Local embedding backends.

* ``SentenceTransformerEmbedder`` - the real semantic backend. It is loaded lazily and
  with ``local_files_only=True`` / ``HF_HUB_OFFLINE=1`` so it can *never* download a model
  on its own. If the model is missing, ``ModelUnavailable`` explains how to install it.
* ``HashingEmbedder`` - a deterministic feature-hashing embedder with no model files.
  It captures lexical overlap only (NOT semantics). It exists for tests, demos on
  machines without a model, and as an explicit user choice - never as a silent fallback.
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Callable, Optional, Protocol

import numpy as np

from .config import Settings
from .errors import ModelUnavailable
from .textutil import tokenize

# Hard offline switches, set at import time (before transformers / huggingface_hub are
# imported anywhere) so no code path can attempt a network lookup, even when online.
for _k, _v in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("HF_HUB_DISABLE_TELEMETRY", "1"),
               ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1"), ("TOKENIZERS_PARALLELISM", "false")):
    os.environ.setdefault(_k, _v)

ProgressFn = Callable[[int, int], None]


class Embedder(Protocol):
    name: str

    @property
    def dim(self) -> int: ...

    @property
    def embedder_id(self) -> str: ...

    def embed(self, texts: list[str], batch_size: int = 32, progress: Optional[ProgressFn] = None) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _l2_normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype("float32")


class HashingEmbedder:
    """Signed feature hashing over unigrams + bigrams. Deterministic and dependency-free."""

    is_semantic = False

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim
        self.name = "hashing-lexical"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def embedder_id(self) -> str:
        return f"hashing:v1:{self._dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype="float32")
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = hashlib.blake2b(f.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self._dim
            sign = 1.0 if h[4] & 1 else -1.0
            v[idx] += sign
        return np.sign(v) * np.sqrt(np.abs(v))  # sublinear tf

    def embed(self, texts: list[str], batch_size: int = 32, progress: Optional[ProgressFn] = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype="float32")
        out = np.vstack([self._vec(t) for t in texts])
        if progress:
            progress(len(texts), len(texts))
        return _l2_normalise(out)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class SentenceTransformerEmbedder:
    """Lazy, offline-only wrapper around sentence-transformers."""

    is_semantic = True

    def __init__(self, model: str, models_dir: Optional[Path] = None) -> None:
        self.model_name = model
        self.name = model
        self.models_dir = models_dir
        self._model = None
        self._dim: Optional[int] = None
        self._lock = threading.Lock()
        self._warm_thread: Optional[threading.Thread] = None

    def is_available(self) -> bool:
        """Cheap check (a few file-existence tests, no model load, no network)."""
        if self._model is not None:
            return True
        p = Path(self._resolve())
        if not p.is_dir():
            return False
        has_weights = (p / "model.safetensors").exists() or (p / "pytorch_model.bin").exists()
        return (p / "config.json").exists() and has_weights

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def warm(self) -> None:
        """Load the model in a background thread so the first search/answer is instant."""
        if self._model is not None or (self._warm_thread and self._warm_thread.is_alive()):
            return
        if not self.is_available():
            return

        def _run() -> None:
            try:
                self._load()
            except Exception:
                pass  # surfaced later with a clear message when the model is actually needed

        self._warm_thread = threading.Thread(target=_run, name="cognivault-embed-warm", daemon=True)
        self._warm_thread.start()

    def _resolve(self) -> str:
        """Accept a Hugging Face id (looked up in the local cache) or a local folder path."""
        p = Path(self.model_name).expanduser()
        if p.exists():
            return str(p)
        if self.models_dir is not None:
            local = self.models_dir / self.model_name.replace("/", "__")
            if local.exists():
                return str(local)
        return self.model_name

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            return self._load_locked()

    def _load_locked(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ModelUnavailable(
                "The 'sentence-transformers' package is not installed. Run: pip install sentence-transformers"
            ) from exc
        try:
            self._model = SentenceTransformer(self._resolve(), device="cpu", local_files_only=True)
        except Exception as exc:
            raise ModelUnavailable(
                f"Embedding model {self.model_name!r} is not available locally. Cognivault never downloads "
                "models automatically. While online once, run:\n"
                f"  python scripts/download_models.py --embedding {self.model_name}\n"
                f"Details: {type(exc).__name__}: {exc}"
            ) from exc
        self._dim = int(self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dim(self) -> int:
        self._load()
        assert self._dim is not None
        return self._dim

    @property
    def embedder_id(self) -> str:
        return f"st:{self.model_name}:{self.dim}"

    def embed(self, texts: list[str], batch_size: int = 32, progress: Optional[ProgressFn] = None) -> np.ndarray:
        model = self._load()
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        out: list[np.ndarray] = []
        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                out.append(model.encode(batch, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False))
                if progress:
                    progress(min(i + batch_size, len(texts)), len(texts))
        except MemoryError as exc:
            raise ModelUnavailable("Out of memory while embedding. Lower the embedding batch size in Settings.") from exc
        return np.vstack(out).astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text], batch_size=1)[0]


def build_embedder(settings: Settings, models_dir: Optional[Path] = None) -> Embedder:
    if settings.embedding_backend == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(settings.embedding_model, models_dir)
