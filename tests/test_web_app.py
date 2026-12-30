"""Tests for URL validation used by the local web interface."""

from __future__ import annotations

import http.client
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest

import web_app
from web_app import EnrichmentHandler, is_authorized_request, normalize_website_input


@pytest.fixture
def web_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), EnrichmentHandler)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server.server_address
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("https://www.example.org/about?ref=home", "example.org"),
        ("acme.io", "acme.io"),
    ],
)
def test_normalize_website_input_accepts_public_website_urls(value: str, expected: str) -> None:
    assert normalize_website_input(value) == expected


@pytest.mark.parametrize("value", ["", "not a url", "http://127.0.0.1", "ftp://example.org"])
def test_normalize_website_input_rejects_invalid_urls(value: str) -> None:
    with pytest.raises(ValueError):
        normalize_website_input(value)


def test_access_code_is_required_only_when_configured() -> None:
    assert is_authorized_request("", "")
    assert is_authorized_request("Bearer deploy-secret", "deploy-secret")
    assert not is_authorized_request("", "deploy-secret")
    assert not is_authorized_request("Bearer wrong", "deploy-secret")


@pytest.mark.parametrize("path", ["/", "/health"])
def test_head_returns_get_headers_without_a_body(web_server, path: str) -> None:
    host, port = web_server
    connection = http.client.HTTPConnection(host, port)
    try:
        connection.request("HEAD", path)
        response = connection.getresponse()
        assert response.status == 200
        assert int(response.getheader("Content-Length", "0")) > 0
        assert response.read() == b""
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("port", "configured_host", "expected_host"),
    [
        ("10000", None, "0.0.0.0"),
        ("8000", None, "0.0.0.0"),
        (None, None, "127.0.0.1"),
        ("10000", "127.0.0.1", "127.0.0.1"),
    ],
)
def test_main_uses_platform_host_and_port(
    monkeypatch: pytest.MonkeyPatch,
    port: str | None,
    configured_host: str | None,
    expected_host: str,
) -> None:
    class StopServer(Exception):
        pass

    class ServerStub:
        bound_address = None

        def __init__(self, address, handler) -> None:
            ServerStub.bound_address = address
            self.daemon_threads = False

        def serve_forever(self) -> None:
            raise StopServer

        def server_close(self) -> None:
            pass

    if port is None:
        monkeypatch.delenv("PORT", raising=False)
    else:
        monkeypatch.setenv("PORT", port)

    if configured_host is None:
        monkeypatch.delenv("HOST", raising=False)
    else:
        monkeypatch.setenv("HOST", configured_host)

    monkeypatch.setattr(web_app, "ThreadingHTTPServer", ServerStub)
    with pytest.raises(StopServer):
        web_app.main()

    assert ServerStub.bound_address == (expected_host, int(port or "8000"))
