"""Runtime network guard: refuse every non-loopback connection made by this process.

Why: "offline-first" should be enforced, not just promised. While the app runs, any attempt
by Cognivault or one of its libraries to reach a non-local address (or to resolve a public
host name) raises ``NetworkBlocked`` and is recorded so the Privacy page can show it.

Scope and limits (be honest about them):
* It protects *this Python process* only. It is not a firewall and does not stop other
  programs on your computer.
* Only IP sockets are checked; local (Unix/pipe) sockets are untouched.
* Traffic sent to a proxy that itself listens on localhost is allowed (the guard only sees
  the first hop). Cognivault's own Ollama client ignores proxy settings entirely.
* Set COGNIVAULT_ALLOW_NETWORK=1 to switch it off (not recommended).
"""
from __future__ import annotations

import ipaddress
import os
import socket
import threading
import time
from typing import Any

_LOCAL_NAMES = {"", "localhost", "localhost.localdomain", "0.0.0.0", "::"}


class NetworkBlocked(OSError):
    """Raised when something tries to reach a non-local address while the guard is on."""


_lock = threading.Lock()
_state: dict[str, Any] = {"enabled": False, "orig": None, "blocked": []}


def _is_local(host: Any) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    if host is None:
        return True
    host = str(host).strip().strip("[]").lower()
    if host in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _record(kind: str, target: str) -> None:
    with _lock:
        _state["blocked"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "target": target})
        del _state["blocked"][:-100]


def _refuse(kind: str, target: str) -> None:
    _record(kind, target)
    raise NetworkBlocked(f"Cognivault is running offline: blocked {kind} to {target!r}. Only localhost is allowed.")


def is_enabled() -> bool:
    return bool(_state["enabled"])


def blocked_attempts() -> list[dict]:
    with _lock:
        return list(_state["blocked"])


def enable() -> bool:
    """Install the guard. Returns False (and does nothing) if the user opted out."""
    if os.environ.get("COGNIVAULT_ALLOW_NETWORK") == "1":
        return False
    if _state["enabled"]:
        return True
    orig = {
        "connect": socket.socket.connect,
        "connect_ex": socket.socket.connect_ex,
        "getaddrinfo": socket.getaddrinfo,
        "gethostbyname": socket.gethostbyname,
    }

    def guarded_connect(self, address, *a, **k):
        if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and not _is_local(address[0]):
            _refuse("connection", f"{address[0]}:{address[1] if len(address) > 1 else ''}")
        return orig["connect"](self, address, *a, **k)

    def guarded_connect_ex(self, address, *a, **k):
        if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and not _is_local(address[0]):
            _refuse("connection", f"{address[0]}:{address[1] if len(address) > 1 else ''}")
        return orig["connect_ex"](self, address, *a, **k)

    def guarded_getaddrinfo(host, *a, **k):
        if not _is_local(host):
            _refuse("DNS lookup", str(host))
        return orig["getaddrinfo"](host, *a, **k)

    def guarded_gethostbyname(host):
        if not _is_local(host):
            _refuse("DNS lookup", str(host))
        return orig["gethostbyname"](host)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = guarded_gethostbyname  # type: ignore[assignment]
    _state.update(enabled=True, orig=orig)
    return True


def disable() -> None:
    """Remove the guard (used by tests)."""
    orig = _state.get("orig")
    if not orig:
        return
    socket.socket.connect = orig["connect"]  # type: ignore[method-assign]
    socket.socket.connect_ex = orig["connect_ex"]  # type: ignore[method-assign]
    socket.getaddrinfo = orig["getaddrinfo"]  # type: ignore[assignment]
    socket.gethostbyname = orig["gethostbyname"]  # type: ignore[assignment]
    _state.update(enabled=False, orig=None)
