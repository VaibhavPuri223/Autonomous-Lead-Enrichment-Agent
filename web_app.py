"""Local browser UI for the company intelligence enrichment pipeline."""

from __future__ import annotations

import json
import logging
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlparse

from config.settings import Settings
from main import run_pipeline
from utils.validators import deduplicate_domains

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_ROOT = PROJECT_ROOT / "web"
MAX_REQUEST_BYTES = 4096
_pipeline_lock = Lock()

_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


def normalize_website_input(value: Any) -> str:
    """Validate a pasted website URL and return its normalized domain."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Paste a website URL to get started.")

    domains, invalid = deduplicate_domains([value])
    if invalid or not domains:
        raise ValueError("Enter a valid public website URL, such as https://example.com.")
    return domains[0]


def is_authorized_request(authorization: str, access_token: str) -> bool:
    """Allow local use without a configured token; otherwise require its bearer value."""
    if not access_token:
        return True
    return secrets.compare_digest(authorization, f"Bearer {access_token}")


class EnrichmentHandler(BaseHTTPRequestHandler):
    """Serve the static UI and a single-site JSON enrichment endpoint."""

    server_version = "LeadEnrichmentUI/1.0"

    def do_GET(self) -> None:
        self._serve_get(include_body=True)

    def do_HEAD(self) -> None:
        self._serve_get(include_body=False)

    def _serve_get(self, include_body: bool) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json({"status": "ok"}, include_body=include_body)
            return

        asset = _ASSETS.get(path)
        if asset is None:
            self._send_json({"error": "Not found."}, status=404, include_body=include_body)
            return

        filename, content_type = asset
        content = (WEB_ROOT / filename).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if include_body:
            self.wfile.write(content)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/enrich":
            self._send_json({"error": "Not found."}, status=404)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"error": "Invalid request size."}, status=400)
            return

        if content_length < 1 or content_length > MAX_REQUEST_BYTES:
            self._send_json({"error": "Request must contain a website URL."}, status=400)
            return

        try:
            payload = json.loads(self.rfile.read(content_length))
            domain = normalize_website_input(payload.get("url") if isinstance(payload, dict) else None)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            self._send_json({"error": str(exc) or "Request must be valid JSON."}, status=400)
            return

        access_token = os.getenv("WEB_ACCESS_TOKEN", "").strip()
        if not is_authorized_request(self.headers.get("Authorization", ""), access_token):
            self._send_json({"error": "Enter the access code configured for this deployment."}, status=401)
            return

        if not _pipeline_lock.acquire(blocking=False):
            self._send_json({"error": "An enrichment is already running. Please try again shortly."}, status=409)
            return

        try:
            report = run_pipeline(
                raw_domains=[domain],
                settings=Settings(),
            )
            self._send_json(report.model_dump(mode="json"))
        except Exception:
            logging.getLogger(__name__).exception("Web enrichment failed for %s", domain)
            self._send_json({"error": "The enrichment run failed unexpectedly. Check the server log for details."}, status=500)
        finally:
            _pipeline_lock.release()

    def _send_json(
        self,
        payload: dict[str, Any],
        status: int = 200,
        include_body: bool = True,
    ) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if include_body:
            self.wfile.write(encoded)


def main() -> None:
    """Start the browser interface on the configured host and port."""
    host = os.getenv("HOST") or ("0.0.0.0" if os.getenv("PORT") else "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), EnrichmentHandler)
    server.daemon_threads = True
    print(f"Lead Enrichment UI ready at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web UI.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
