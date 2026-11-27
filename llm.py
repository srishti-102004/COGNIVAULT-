"""Local LLM access through an Ollama server on the loopback interface.

* Only loopback hosts are accepted (see ``config.validate_local_host``).
* The HTTP session ignores proxy environment variables (``trust_env=False``) so requests
  can never be routed off-machine by an ambient proxy setting.
* Cognivault never pulls models. If the model is missing you get the exact command to run.
"""
from __future__ import annotations

import json
import time
from typing import Iterator, Optional, Protocol

import requests

from .config import Settings, validate_local_host
from .errors import LLMUnavailable


class LLM(Protocol):
    name: str

    def generate(self, system: str, user: str) -> str: ...


class OllamaClient:
    def __init__(self, settings: Settings) -> None:
        self.host = validate_local_host(settings.ollama_host)
        self.name = settings.llm_model
        self.temperature = settings.temperature
        self.num_predict = settings.num_predict
        self.num_ctx = settings.num_ctx
        self.timeout = settings.request_timeout_s
        self._session = requests.Session()
        self._session.trust_env = False
        self._status_cache: tuple[float, dict] | None = None

    # ------------------------------------------------------------------ status
    def status(self, max_age: float = 5.0) -> dict:
        """Reachability and installed models. Never raises. Cached briefly so UI reruns stay instant."""
        now = time.monotonic()
        if self._status_cache and now - self._status_cache[0] < max_age:
            return self._status_cache[1]
        res = self._status_uncached()
        self._status_cache = (now, res)
        return res

    def warm(self) -> None:
        """Ask the local Ollama to load the model into memory now (loopback only, best effort)."""
        import threading

        def _run() -> None:
            try:
                self._session.post(f"{self.host}/api/chat", json={"model": self.name, "messages": [], "keep_alive": "30m"}, timeout=120)
            except Exception:
                pass

        threading.Thread(target=_run, name="cognivault-llm-warm", daemon=True).start()

    def _status_uncached(self) -> dict:
        try:
            r = self._session.get(f"{self.host}/api/tags", timeout=3)
            r.raise_for_status()
            models = sorted(m.get("name", "") for m in r.json().get("models", []))
        except Exception as exc:
            return {
                "reachable": False,
                "models": [],
                "model_installed": False,
                "message": (
                    f"Ollama is not reachable at {self.host} ({type(exc).__name__}). "
                    "Install it from https://ollama.com (one-time, needs internet) and run `ollama serve`."
                ),
            }
        installed = any(m == self.name or m.split(":")[0] == self.name for m in models) or (
            ":" not in self.name and any(m.startswith(self.name + ":") for m in models)
        )
        msg = "Ready." if installed else f"Model {self.name!r} is not installed. Run: ollama pull {self.name}"
        return {"reachable": True, "models": models, "model_installed": installed, "message": msg}

    # --------------------------------------------------------------- generation
    def _payload(self, system: str, user: str, stream: bool) -> dict:
        return {
            "model": self.name,
            "stream": stream,
            "keep_alive": "30m",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
        }

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield text pieces as the local model produces them."""
        try:
            r = self._session.post(f"{self.host}/api/chat", json=self._payload(system, user, True), timeout=self.timeout, stream=True)
        except requests.ConnectionError as exc:
            raise LLMUnavailable(
                f"Cannot reach Ollama at {self.host}. Start it with `ollama serve` (installation needs internet once)."
            ) from exc
        except requests.Timeout as exc:
            raise LLMUnavailable(f"The local model did not answer within {self.timeout}s. Try a smaller model or raise the timeout in Settings.") from exc
        with r:
            if r.status_code == 404:
                raise LLMUnavailable(f"Model {self.name!r} is not installed. Run: ollama pull {self.name}")
            if r.status_code >= 400:
                raise LLMUnavailable(f"Ollama returned HTTP {r.status_code}: {r.text[:300]}")
            try:
                for line in r.iter_lines():
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("error"):
                        raise LLMUnavailable(f"Ollama error: {obj['error']}")
                    piece = obj.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if obj.get("done"):
                        break
            except requests.RequestException as exc:
                raise LLMUnavailable(f"The connection to Ollama was interrupted: {exc}") from exc
            except ValueError as exc:
                raise LLMUnavailable("Unexpected streaming response format from Ollama.") from exc

    def generate(self, system: str, user: str) -> str:
        payload = {
            "model": self.name,
            "stream": False,
            "keep_alive": "30m",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
        }
        try:
            r = self._session.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        except requests.ConnectionError as exc:
            raise LLMUnavailable(
                f"Cannot reach Ollama at {self.host}. Start it with `ollama serve` (installation needs internet once)."
            ) from exc
        except requests.Timeout as exc:
            raise LLMUnavailable(
                f"The local model did not answer within {self.timeout}s. Try a smaller model or raise the timeout in Settings."
            ) from exc
        if r.status_code == 404:
            raise LLMUnavailable(f"Model {self.name!r} is not installed. Run: ollama pull {self.name}")
        if r.status_code >= 400:
            raise LLMUnavailable(f"Ollama returned HTTP {r.status_code}: {r.text[:300]}")
        try:
            return str(r.json()["message"]["content"])
        except (KeyError, ValueError) as exc:
            raise LLMUnavailable("Unexpected response format from Ollama.") from exc
