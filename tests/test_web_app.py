"""Tests for URL validation used by the local web interface."""

from __future__ import annotations

import pytest

from web_app import is_authorized_request, normalize_website_input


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
