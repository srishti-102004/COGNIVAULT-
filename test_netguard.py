import socket
import threading

import pytest

from cognivault.core import netguard
from cognivault.core.netguard import NetworkBlocked


@pytest.fixture
def guard():
    netguard._state["blocked"].clear()
    assert netguard.enable()
    yield netguard
    netguard.disable()


def test_external_connection_is_blocked_and_recorded(guard):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with pytest.raises(NetworkBlocked):
        s.connect(("93.184.216.34", 443))
    s.close()
    assert guard.blocked_attempts()[-1]["target"].startswith("93.184.216.34")


def test_connect_ex_and_dns_lookups_are_blocked(guard):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with pytest.raises(NetworkBlocked):
        s.connect_ex(("8.8.8.8", 53))
    s.close()
    with pytest.raises(NetworkBlocked):
        socket.getaddrinfo("huggingface.co", 443)
    with pytest.raises(NetworkBlocked):
        socket.gethostbyname("api.openai.com")
    kinds = {b["kind"] for b in guard.blocked_attempts()}
    assert kinds == {"connection", "DNS lookup"}


def test_requests_to_external_host_fail_before_any_traffic(guard, monkeypatch):
    import requests

    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(Exception) as exc:
        requests.get("https://example.com", timeout=3)
    assert "offline" in str(exc.value).lower() or "blocked" in str(exc.value).lower()


def test_loopback_still_works(guard):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    threading.Thread(target=lambda: srv.accept()[0].close(), daemon=True).start()
    c = socket.create_connection(("localhost", port), timeout=3)
    c.close()
    srv.close()
    assert guard.blocked_attempts() == []


def test_opt_out_environment_variable(monkeypatch):
    monkeypatch.setenv("COGNIVAULT_ALLOW_NETWORK", "1")
    assert netguard.enable() is False
    assert not netguard.is_enabled()


def test_disable_restores_original_functions():
    before = (socket.socket.connect, socket.getaddrinfo)
    netguard.enable()
    assert socket.socket.connect is not before[0]
    netguard.disable()
    assert (socket.socket.connect, socket.getaddrinfo) == before
