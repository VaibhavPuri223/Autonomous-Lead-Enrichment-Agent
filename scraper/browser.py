"""Reusable headless Chromium browser wrapper built with Playwright."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from playwright.sync_api import (
    Browser,
    BrowserContext,
    Error as PlaywrightError,
    Page,
    Playwright,
    Route,
    TimeoutError as PlaywrightTimeoutError,
    sync_playwright,
)

from config.settings import ANTIBOT_BODY_INDICATORS, ANTIBOT_TITLE_INDICATORS
from utils.validators import normalize_url

# Heavy non-text resource types blocked to reduce bandwidth and speed up rendering.
_BLOCKED_RESOURCE_TYPES = {"image", "media", "font"}


@dataclass
class FetchedPage:
    """Result of loading a single URL in Playwright."""

    requested_url: str
    final_url: str
    status_code: int | None = None
    html: str = ""
    links: list[str] = field(default_factory=list)
    title: str = ""
    error: str | None = None
    error_type: str | None = None
    blocked_by_antibot: bool = False

    @property
    def ok(self) -> bool:
        """Return True when the page loaded cleanly with usable HTML and no anti-bot block."""
        return (
            self.error is None
            and not self.blocked_by_antibot
            and (self.status_code is None or self.status_code < 400)
            and bool(self.html.strip())
        )


def _detect_antibot(status_code: int | None, title: str, html: str) -> bool:
    """Heuristically detect CAPTCHA or anti-bot challenge pages without bypassing them."""
    title_low = (title or "").strip().lower()
    if any(indicator in title_low for indicator in ANTIBOT_TITLE_INDICATORS):
        return True

    # Only scan head/body snippet for challenge markers to avoid false positives on large docs pages.
    snippet = (html or "")[:15000].lower()
    if status_code in {403, 429, 503}:
        if any(indicator in snippet for indicator in ANTIBOT_BODY_INDICATORS):
            return True
        if "cloudflare" in snippet and ("ray id" in snippet or "challenge" in snippet):
            return True

    # Strong standalone challenge widget indicators on very small interstitial pages.
    if len(html or "") < 25000:
        if any(marker in snippet for marker in ("cf-challenge-running", "cf-turnstile", "px-captcha")):
            return True

    return False


def _classify_playwright_error(exc: Exception) -> tuple[str, str]:
    """Map Playwright exceptions into clean diagnostic error types and messages."""
    msg = str(exc).strip()
    low = msg.lower()
    if isinstance(exc, PlaywrightTimeoutError) or "timeout" in low:
        return "timeout", f"Page load timed out: {msg.splitlines()[0]}"
    if "err_name_not_resolved" in low or "nxdomain" in low:
        return "dns_error", f"DNS resolution failed: {msg.splitlines()[0]}"
    if any(k in low for k in ("err_connection_refused", "err_connection_reset", "err_connection_closed", "err_address_unreachable")):
        return "connection_error", f"Connection error: {msg.splitlines()[0]}"
    if "err_cert" in low or "ssl" in low:
        return "ssl_error", f"SSL/TLS error: {msg.splitlines()[0]}"
    if "err_too_many_redirects" in low:
        return "redirect_error", f"Too many redirects: {msg.splitlines()[0]}"
    return "browser_error", f"Browser error: {msg.splitlines()[0]}"


def _handle_route(route: Route) -> None:
    """Abort heavy non-text assets while allowing HTML, scripts, stylesheets, and API requests."""
    if route.request.resource_type in _BLOCKED_RESOURCE_TYPES:
        try:
            route.abort()
        except PlaywrightError:
            pass
    else:
        try:
            route.continue_()
        except PlaywrightError:
            pass


class BrowserManager:
    """Context manager managing a single reusable headless Chromium session."""

    def __init__(
        self,
        user_agent: str,
        timeout_ms: int = 25000,
        logger: logging.Logger | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.timeout_ms = timeout_ms
        self.logger = logger or logging.getLogger("lead_enrichment_agent")
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None

    def __enter__(self) -> "BrowserManager":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def start(self) -> None:
        """Launch headless Chromium and create an isolated browser context."""
        if self._browser is not None:
            return
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(
            headless=True,
            args=[
                "--disable-dev-shm-usage",
                "--no-sandbox",
            ],
        )
        self._context = self._browser.new_context(
            user_agent=self.user_agent,
            viewport={"width": 1366, "height": 900},
            locale="en-US",
            ignore_https_errors=False,
        )
        self._context.set_default_timeout(self.timeout_ms)
        self._context.route("**/*", _handle_route)

    def close(self) -> None:
        """Safely close context, browser, and Playwright driver."""
        for resource in (self._context, self._browser):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    pass
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
        self._context = None
        self._browser = None
        self._playwright = None

    def fetch_page(self, url: str) -> FetchedPage:
        """Navigate to a URL, allow JS rendering to settle, and return HTML plus discovered links."""
        if self._context is None:
            raise RuntimeError("BrowserManager is not started. Use it as a context manager or call start().")

        page: Page | None = None
        try:
            page = self._context.new_page()
            response = page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
            status_code = response.status if response is not None else None
            final_url = normalize_url(page.url) or url

            # Allow client-side JS frameworks (Next.js, React, etc.) a brief window to hydrate content.
            try:
                page.wait_for_load_state("networkidle", timeout=min(6000, self.timeout_ms // 2))
            except PlaywrightTimeoutError:
                # Analytics or streaming connections often keep network busy; proceed with hydrated DOM.
                pass

            # Brief scroll trigger for lazy-loaded sections and footers.
            try:
                page.evaluate("window.scrollTo(0, Math.min(document.body.scrollHeight, 3000))")
                page.wait_for_timeout(450)
                page.evaluate("window.scrollTo(0, 0)")
            except PlaywrightError:
                pass

            title = ""
            try:
                title = (page.title() or "").strip()
            except PlaywrightError:
                pass

            html = ""
            try:
                html = page.content()
            except PlaywrightError as exc:
                err_type, err_msg = _classify_playwright_error(exc)
                return FetchedPage(
                    requested_url=url,
                    final_url=final_url,
                    status_code=status_code,
                    title=title,
                    error=err_msg,
                    error_type=err_type,
                )

            if _detect_antibot(status_code, title, html):
                return FetchedPage(
                    requested_url=url,
                    final_url=final_url,
                    status_code=status_code,
                    title=title,
                    error="Access restricted by anti-bot or CAPTCHA protection (skipped without bypassing).",
                    error_type="antibot_blocked",
                    blocked_by_antibot=True,
                )

            if status_code is not None and status_code >= 400:
                return FetchedPage(
                    requested_url=url,
                    final_url=final_url,
                    status_code=status_code,
                    title=title,
                    error=f"HTTP {status_code} returned for {final_url}",
                    error_type=f"http_{status_code}",
                )

            # Check for visually empty body content.
            text_length = 0
            try:
                text_length = int(page.evaluate("(document.body && document.body.innerText || '').trim().length"))
            except PlaywrightError:
                text_length = len(re.sub(r"<[^>]+>", " ", html).strip())

            if text_length == 0:
                return FetchedPage(
                    requested_url=url,
                    final_url=final_url,
                    status_code=status_code,
                    html=html,
                    title=title,
                    error="Page rendered empty text content.",
                    error_type="empty_content",
                )

            # Extract raw anchor hrefs directly from the live DOM (captures JS-injected navigation links).
            links: list[str] = []
            try:
                raw_hrefs = page.evaluate(
                    "() => Array.from(document.querySelectorAll('a[href]')).map(a => a.href)"
                )
                if isinstance(raw_hrefs, list):
                    links = [str(href).strip() for href in raw_hrefs if href]
            except PlaywrightError:
                pass

            return FetchedPage(
                requested_url=url,
                final_url=final_url,
                status_code=status_code,
                html=html,
                links=links,
                title=title,
            )

        except Exception as exc:  # noqa: BLE001 - isolate all per-page browser failures
            err_type, err_msg = _classify_playwright_error(exc)
            return FetchedPage(
                requested_url=url,
                final_url=url,
                error=err_msg,
                error_type=err_type,
            )
        finally:
            if page is not None:
                try:
                    page.close()
                except Exception:
                    pass
