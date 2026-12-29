"""Polite internal-link crawler that respects robots.txt and prioritizes high-value company pages."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from config.settings import (
    EXCLUDED_EXTENSIONS,
    EXCLUDED_PATH_SEGMENTS,
    FALLBACK_PROBE_PATHS,
    PRIORITY_PATH_KEYWORDS,
    SECONDARY_PATH_KEYWORDS,
    Settings,
)
from scraper.browser import BrowserManager, FetchedPage
from utils.logger import log_event
from utils.validators import deduplicate_urls, is_internal_url, normalize_url


@dataclass
class CrawlResult:
    """Aggregated crawl output for a single company domain."""

    domain: str
    homepage_url: str | None = None
    pages: list[FetchedPage] = field(default_factory=list)
    discovered_urls: list[str] = field(default_factory=list)
    blocked_by_robots: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    blocked_by_antibot: bool = False
    robots_checked: bool = False

    @property
    def scraped_urls(self) -> list[str]:
        return [p.final_url for p in self.pages if p.ok]


def _score_candidate_url(url: str) -> int:
    """Rank internal URLs so about/company/team/contact/pricing/product/solutions pages are crawled first."""
    parsed = urlparse(url)
    path = (parsed.path or "/").lower()

    if path in {"", "/"}:
        return -1

    # Skip query-heavy URLs (often filters or paginated lists).
    if len(parsed.query) > 40:
        return -1

    if any(path.endswith(ext) for ext in EXCLUDED_EXTENSIONS):
        return -1

    padded_path = f"{path}/" if not path.endswith("/") else path
    if any(segment in padded_path for segment in EXCLUDED_PATH_SEGMENTS):
        return -1

    # Exact shallow match scores highest (e.g., /about > /about/press/2024).
    depth = len([seg for seg in path.split("/") if seg])
    score = 0

    for keyword in PRIORITY_PATH_KEYWORDS:
        kw_trimmed = keyword.rstrip("/")
        if path == kw_trimmed:
            score = max(score, 120)
        elif path.startswith(f"{kw_trimmed}/"):
            score = max(score, 95)
        elif kw_trimmed.lstrip("/") in path.split("/"):
            score = max(score, 85)
        elif kw_trimmed in path:
            score = max(score, 65)

    if score == 0:
        for keyword in SECONDARY_PATH_KEYWORDS:
            kw_trimmed = keyword.rstrip("/")
            if path == kw_trimmed:
                score = max(score, 55)
            elif path.startswith(f"{kw_trimmed}/"):
                score = max(score, 40)
            elif kw_trimmed.lstrip("/") in path.split("/"):
                score = max(score, 35)

    if score == 0:
        return -1

    # Favor concise, top-level company pages over deeply nested subpages.
    score -= max(0, depth - 1) * 12
    return score


def _url_category(url: str) -> str:
    """Return the top-level path category (e.g., 'about', 'product', 'solutions') for diverse crawling."""
    path = (urlparse(url).path or "/").lower().strip("/")
    if not path:
        return "home"
    first = path.split("/", 1)[0]
    if first in {"about", "about-us", "company", "who-we-are"}:
        return "about"
    if first in {"team", "leadership"}:
        return "leadership"
    if first in {"contact", "contact-us", "sales"}:
        return "contact"
    return first


def _diversify_candidates(scored_candidates: list[tuple[int, str]]) -> list[str]:
    """Order candidate URLs so each key category gets represented before crawling deep subpages."""
    if not scored_candidates:
        return []

    sorted_items = sorted(scored_candidates, key=lambda item: (-item[0], len(item[1]), item[1]))
    primary_pass: list[str] = []
    overflow_pass: list[str] = []
    seen_categories: set[str] = set()

    for _, url in sorted_items:
        cat = _url_category(url)
        if cat not in seen_categories:
            seen_categories.add(cat)
            primary_pass.append(url)
        else:
            overflow_pass.append(url)

    return primary_pass + overflow_pass


def _fetch_robots_parser(origin: str, user_agent: str, timeout_seconds: float, logger: logging.Logger) -> tuple[RobotFileParser | None, float | None]:
    """Fetch and parse robots.txt for ``origin``; returns ``(parser, crawl_delay)``."""
    robots_url = f"{origin.rstrip('/')}/robots.txt"
    try:
        with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
            response = client.get(robots_url, headers={"User-Agent": user_agent})
        if response.status_code == 200 and response.text.strip():
            parser = RobotFileParser()
            parser.set_url(robots_url)
            parser.parse(response.text.splitlines())
            delay = parser.crawl_delay(user_agent)
            if delay is None:
                delay = parser.crawl_delay("*")
            crawl_delay = float(delay) if delay is not None else None
            log_event(
                logger,
                logging.DEBUG,
                f"Loaded robots.txt for {origin}",
                event="robots_loaded",
                robots_url=robots_url,
                crawl_delay=crawl_delay,
            )
            return parser, crawl_delay
        log_event(
            logger,
            logging.DEBUG,
            f"No usable robots.txt at {robots_url} (HTTP {response.status_code})",
            event="robots_unavailable",
            robots_url=robots_url,
            status_code=response.status_code,
        )
        return None, None
    except Exception as exc:  # noqa: BLE001
        log_event(
            logger,
            logging.DEBUG,
            f"Could not fetch robots.txt at {robots_url}: {exc}",
            event="robots_error",
            robots_url=robots_url,
        )
        return None, None


class CompanyCrawler:
    """Discovers and politely scrapes relevant internal pages for a company domain."""

    def __init__(self, browser: BrowserManager, settings: Settings, logger: logging.Logger) -> None:
        self.browser = browser
        self.settings = settings
        self.logger = logger

    def _is_allowed(self, parser: RobotFileParser | None, url: str) -> bool:
        """Check whether ``url`` is permitted by robots.txt for our user-agent."""
        if parser is None:
            return True
        try:
            return bool(parser.can_fetch(self.settings.user_agent, url))
        except Exception:
            return True

    def _canonical_visit_key(self, url: str) -> str:
        norm = normalize_url(url)
        return norm.lower().replace("://www.", "://", 1)

    def crawl_domain(self, domain: str) -> CrawlResult:
        """Visit a company's homepage, discover relevant internal pages, and scrape up to the configured cap."""
        result = CrawlResult(domain=domain)
        origin = f"https://{domain}"
        homepage_candidates = [f"https://{domain}", f"https://www.{domain}", f"http://{domain}"]

        robots_parser, robots_delay = _fetch_robots_parser(
            origin=origin,
            user_agent=self.settings.user_agent,
            timeout_seconds=self.settings.robots_timeout_seconds,
            logger=self.logger,
        )
        result.robots_checked = robots_parser is not None
        delay_seconds = max(
            self.settings.request_delay_seconds,
            min(robots_delay, 5.0) if robots_delay is not None else 0.0,
        )

        # Check homepage permission before loading.
        if not self._is_allowed(robots_parser, f"{origin}/"):
            msg = f"Homepage disallowed by robots.txt for {domain}"
            result.blocked_by_robots.append(f"{origin}/")
            result.errors.append(msg)
            log_event(self.logger, logging.WARNING, msg, event="robots_blocked", domain=domain, url=f"{origin}/")
            return result

        # Load homepage with fallback to www./http only on connection/DNS failure.
        homepage: FetchedPage | None = None
        for candidate in homepage_candidates:
            page = self.browser.fetch_page(candidate)
            homepage = page
            if page.ok or page.blocked_by_antibot or (page.status_code is not None and page.status_code >= 400):
                break
            if page.error_type not in {"dns_error", "connection_error", "ssl_error"}:
                break

        if homepage is None or not homepage.ok:
            if homepage is not None:
                result.blocked_by_antibot = homepage.blocked_by_antibot
                result.errors.append(homepage.error or "Failed to load homepage")
                log_event(
                    self.logger,
                    logging.WARNING,
                    f"Homepage failed for {domain}: {homepage.error}",
                    event="homepage_failed",
                    domain=domain,
                    error_type=homepage.error_type,
                    status_code=homepage.status_code,
                )
            else:
                result.errors.append("Failed to initialize homepage request")
            return result

        result.homepage_url = homepage.final_url
        result.pages.append(homepage)
        visited: set[str] = {
            self._canonical_visit_key(homepage.requested_url),
            self._canonical_visit_key(homepage.final_url),
        }

        # Re-check robots.txt against the final redirected origin if domain redirected elsewhere.
        final_parsed = urlparse(homepage.final_url)
        final_origin = f"{final_parsed.scheme}://{final_parsed.netloc}"
        effective_domain = final_parsed.netloc.lower()
        if effective_domain.startswith("www."):
            effective_domain = effective_domain[4:]

        if final_origin.rstrip("/") != origin.rstrip("/") and effective_domain == domain:
            robots_parser, redirected_delay = _fetch_robots_parser(
                origin=final_origin,
                user_agent=self.settings.user_agent,
                timeout_seconds=self.settings.robots_timeout_seconds,
                logger=self.logger,
            )
            result.robots_checked = result.robots_checked or (robots_parser is not None)
            if redirected_delay is not None:
                delay_seconds = max(delay_seconds, min(redirected_delay, 5.0))

        # Discover, filter, and rank relevant internal links from the homepage.
        internal_links = [
            link for link in deduplicate_urls(homepage.links)
            if is_internal_url(link, domain)
        ]
        scored_candidates: list[tuple[int, str]] = []
        seen_candidates: set[str] = set()

        for link in internal_links:
            key = self._canonical_visit_key(link)
            if key in visited or key in seen_candidates:
                continue
            score = _score_candidate_url(link)
            if score > 0:
                scored_candidates.append((score, link))
                seen_candidates.add(key)

        ranked_urls = _diversify_candidates(scored_candidates)

        # Politely ensure missing core categories (about/contact) are considered even if a site
        # mainly linked product/solution subpages from the homepage.
        discovered_cats = {_url_category(u) for u in ranked_urls}
        if "about" not in discovered_cats or "contact" not in discovered_cats:
            fallback_head: list[str] = []
            for probe_path in FALLBACK_PROBE_PATHS:
                probe_url = normalize_url(f"{final_origin}{probe_path}")
                cat = _url_category(probe_url)
                key = self._canonical_visit_key(probe_url)
                if cat in {"about", "contact"} and cat not in discovered_cats and key not in visited and key not in seen_candidates:
                    fallback_head.append(probe_url)
                    seen_candidates.add(key)
                    discovered_cats.add(cat)
            if fallback_head:
                ranked_urls = fallback_head + ranked_urls
        elif len(ranked_urls) < 3:
            for probe_path in FALLBACK_PROBE_PATHS:
                probe_url = normalize_url(f"{final_origin}{probe_path}")
                key = self._canonical_visit_key(probe_url)
                if key not in visited and key not in seen_candidates:
                    ranked_urls.append(probe_url)
                    seen_candidates.add(key)

        result.discovered_urls = deduplicate_urls([homepage.final_url, *ranked_urls])
        log_event(
            self.logger,
            logging.INFO,
            f"Discovered {len(ranked_urls)} candidate internal page(s) on {domain}",
            event="pages_discovered",
            domain=domain,
            internal_links_total=len(internal_links),
            candidate_pages=len(ranked_urls),
        )

        # Crawl up to max_pages_per_domain total (including homepage).
        queue = list(ranked_urls)
        while queue and len(result.pages) < self.settings.max_pages_per_domain:
            next_url = queue.pop(0)
            visit_key = self._canonical_visit_key(next_url)
            if visit_key in visited:
                continue
            visited.add(visit_key)

            if not self._is_allowed(robots_parser, next_url):
                result.blocked_by_robots.append(next_url)
                log_event(
                    self.logger,
                    logging.DEBUG,
                    f"Skipping URL disallowed by robots.txt: {next_url}",
                    event="robots_blocked",
                    domain=domain,
                    url=next_url,
                )
                continue

            if delay_seconds > 0:
                time.sleep(delay_seconds)

            page = self.browser.fetch_page(next_url)
            visited.add(self._canonical_visit_key(page.final_url))

            if page.blocked_by_antibot:
                result.errors.append(f"{next_url}: {page.error}")
                log_event(
                    self.logger,
                    logging.WARNING,
                    f"Anti-bot protection encountered on {next_url}; skipping remaining probes.",
                    event="antibot_blocked",
                    domain=domain,
                    url=next_url,
                )
                break

            if not page.ok:
                result.errors.append(f"{next_url}: {page.error}")
                log_event(
                    self.logger,
                    logging.DEBUG,
                    f"Skipping failed page {next_url}: {page.error}",
                    event="page_failed",
                    domain=domain,
                    url=next_url,
                    error_type=page.error_type,
                    status_code=page.status_code,
                )
                continue

            # Skip duplicate content redirects back to homepage or already scraped URLs.
            if any(self._canonical_visit_key(existing.final_url) == self._canonical_visit_key(page.final_url) for existing in result.pages):
                continue

            result.pages.append(page)
            log_event(
                self.logger,
                logging.DEBUG,
                f"Scraped ({len(result.pages)}/{self.settings.max_pages_per_domain}): {page.final_url}",
                event="page_scraped",
                domain=domain,
                url=page.final_url,
                status_code=page.status_code,
            )

            # Second-hop discovery: if we still have room, pick newly found high-priority pages (e.g. /team, /leadership).
            if len(result.pages) < self.settings.max_pages_per_domain:
                new_links = [
                    link for link in deduplicate_urls(page.links)
                    if is_internal_url(link, domain)
                ]
                extra: list[tuple[int, str]] = []
                for link in new_links:
                    k = self._canonical_visit_key(link)
                    if k in visited or k in seen_candidates:
                        continue
                    score = _score_candidate_url(link)
                    if score >= 80:
                        extra.append((score, link))
                        seen_candidates.add(k)
                if extra:
                    extra.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
                    for _, extra_url in extra[:4]:
                        queue.append(extra_url)
                        result.discovered_urls.append(extra_url)

        result.discovered_urls = deduplicate_urls(result.discovered_urls)
        log_event(
            self.logger,
            logging.INFO,
            f"Scraped {len(result.pages)} page(s) successfully for {domain}",
            event="pages_scraped_summary",
            domain=domain,
            pages_discovered=len(result.discovered_urls),
            pages_scraped=len(result.pages),
            errors_count=len(result.errors),
            robots_blocked_count=len(result.blocked_by_robots),
        )
        return result
