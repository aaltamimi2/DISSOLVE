"""Keep every test off the network, its saved pathway data out of the user's home directory, and figure windows closed."""
import ipaddress
import socket

import pytest


def _is_this_machine(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode()
    if host in (None, "", "localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _no_network():
    """A test that reaches for another machine fails.

    Tests put stand-ins where a provider, an encoder or a web source would be. A stand-in left behind by moved code
    stops nothing, and the code would call the real service. pytest.fail is not an Exception, so neither a retry nor
    an `except Exception` hides it; an attempt lost in a thread is reported when the test ends."""
    attempts = []
    real_getaddrinfo = socket.getaddrinfo

    def check(host):
        if not _is_this_machine(host):
            attempts.append(host)
            pytest.fail(f"a test tried to reach {host!r}: is its stand-in still where the code looks it up?")

    def guarded(name):
        real = getattr(socket.socket, name)

        def call(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                check(address[0])
            return real(sock, address)
        return call

    def getaddrinfo(host, *args, **kwargs):
        check(host)
        return real_getaddrinfo(host, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:  # not the test's own, whose undo() would lift the guard
        for name in ("http_proxy", "https_proxy", "all_proxy"):  # a proxy on this machine would let a request out
            patch.delenv(name, raising=False)
            patch.delenv(name.upper(), raising=False)
        patch.setattr(socket.socket, "connect", guarded("connect"))
        patch.setattr(socket.socket, "connect_ex", guarded("connect_ex"))
        patch.setattr(socket, "getaddrinfo", getaddrinfo)
        yield
    if attempts:
        pytest.fail(f"this test tried to reach {', '.join(map(repr, attempts))}")


@pytest.fixture(autouse=True)
def _pathway_results_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DISSOLVE_PATHWAY_RESULTS_DIR", str(tmp_path / "pathway_results"))
    monkeypatch.setenv("DISSOLVE_NO_OPEN", "1")  # a test must never open a window
