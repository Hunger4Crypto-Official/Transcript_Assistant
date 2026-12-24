import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import socket  # noqa: E402

import pytest  # noqa: E402

from _fixtures import build_sandbox  # noqa: E402


@pytest.fixture(autouse=True)
def no_outside_network(monkeypatch):
    """
    Loopback only, enforced rather than promised.

    The readiness checks ask a cloud provider for its model list whenever a key
    is set, so a test that sets a made-up key would otherwise send it to the
    real one. A proxy is refused for the same reason: it would look like loopback.
    """
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    real = socket.getaddrinfo

    def loopback_only(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name not in (None, "", "localhost", "::1", "0.0.0.0") and not name.startswith("127."):
            if name not in _own_addresses():
                raise socket.gaierror(socket.EAI_NONAME, f"tests may not reach {name}")
        return real(host, *args, **kwargs)

    def _own_addresses() -> set[str]:
        from plaud_bridge.desktop.launch import _lan_ip

        return {_lan_ip()}

    monkeypatch.setattr(socket, "getaddrinfo", loopback_only)


@pytest.fixture(autouse=True)
def a_large_computer(monkeypatch):
    """
    The same machine everywhere.

    What the readiness checks advise depends on how much memory there is, and a
    test that reads the real figure passes on one computer and fails on the next.
    """
    from plaud_bridge import hardware

    monkeypatch.setattr(hardware, "detect", lambda: hardware.Hardware(ram_gb=128.0))


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """The shipped config, redirected at a temp dir, with a stubbed LLM."""
    return build_sandbox(tmp_path, monkeypatch)
