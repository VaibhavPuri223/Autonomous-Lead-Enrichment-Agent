"""Groq LLM structured extractor with optional Tavily search, retries, and anti-hallucination verification."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    Groq,
    RateLimitError,
)
from pydantic import ValidationError

from agent.prompts import SYSTEM_PROMPT, build_extraction_prompt
from agent.schemas import CompanyIntelligenceLLM, ContactPoint, LeadershipMember
from config.settings import Settings
from scraper.content_extractor import CompanyContentBundle
from utils.logger import log_event
from utils.token_tracker import TokenTracker
from utils.validators import (
    deduplicate_urls,
    extract_linkedin_urls,
    is_valid_email,
    normalize_url,
)


class ExtractionError(RuntimeError):
    """Raised when structured LLM extraction fails after all configured retries."""


@dataclass
class SearchSupplement:
    """Optional external public search evidence gathered via Tavily."""

    context_text: str = ""
    source_urls: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)


class TavilySearcher:
    """Optional Tavily Search API client for publicly discoverable leadership/LinkedIn URLs."""

    API_URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str, logger: logging.Logger, timeout_seconds: float = 15.0) -> None:
        self.api_key = api_key
        self.logger = logger
        self.timeout_seconds = timeout_seconds

    def search_leadership(self, domain: str, company_hint: str | None = None) -> SearchSupplement:
        """Query Tavily for public leadership team / founder names and LinkedIn profile URLs."""
        target = f"{company_hint} ({domain})" if company_hint else domain
        query = f'"{target}" CEO OR founder OR leadership site:linkedin.com/in OR "about" team'

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(
                    self.API_URL,
                    json={
                        "api_key": self.api_key,
                        "query": query,
                        "search_depth": "basic",
                        "max_results": 5,
                        "include_answer": False,
                    },
                )
                response.raise_for_status()
                payload = response.json()
        except Exception as exc:  # noqa: BLE001
            log_event(
                self.logger,
                logging.WARNING,
                f"Optional Tavily search failed for {domain}: {exc}",
                event="tavily_error",
                domain=domain,
            )
            return SearchSupplement()

        results = payload.get("results") or []
        lines: list[str] = []
        urls: list[str] = []
        linkedin_urls: list[str] = []

        for item in results:
            url = normalize_url(str(item.get("url") or ""))
            title = " ".join(str(item.get("title") or "").split())
            content = " ".join(str(item.get("content") or "").split())[:350]
            if not url:
                continue
            urls.append(url)
            linkedin_urls.extend(extract_linkedin_urls([url, content]))
            lines.append(f"- Title: {title}\n  URL: {url}\n  Snippet: {content}")

        return SearchSupplement(
            context_text="\n".join(lines),
            source_urls=deduplicate_urls(urls),
            linkedin_urls=deduplicate_urls(linkedin_urls),
        )


def _strip_json_fences(raw_text: str) -> str:
    """Remove accidental Markdown code fences or leading/trailing prose around a JSON object."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return text.strip()


def _canonical_url_key(url: str) -> str:
    norm = normalize_url(url)
    return norm.lower().replace("://www.", "://", 1)


def _is_token_limit_error(exc: Exception) -> bool:
    """Detect prompt/context length errors returned by Groq."""
    msg = str(exc).lower()
    return any(
        phrase in msg
        for phrase in (
            "context length",
            "maximum context",
            "token limit",
            "tokens per minute",
            "request too large",
            "reduce the length",
            "prompt is too long",
        )
    )


def _ground_and_calibrate(
    extracted: CompanyIntelligenceLLM,
    bundle: CompanyContentBundle,
    supplement: SearchSupplement,
) -> CompanyIntelligenceLLM:
    """Cross-check LLM output against real scraped evidence to remove any hallucinated emails/URLs."""
    # Build evidence sets from actual crawled pages and optional Tavily snippets.
    allowed_emails: dict[str, str] = {}
    for item in bundle.emails:
        allowed_emails[item.email.lower()] = item.source_url

    allowed_linkedin_keys: set[str] = {
        _canonical_url_key(item.url) for item in bundle.linkedin_urls
    }
    for li in supplement.linkedin_urls:
        allowed_linkedin_keys.add(_canonical_url_key(li))

    allowed_source_map: dict[str, str] = {}
    for url in (*bundle.source_urls, *supplement.source_urls):
        allowed_source_map[_canonical_url_key(url)] = normalize_url(url)

    raw_text_lower = (bundle.combined_markdown + "\n" + supplement.context_text).lower()

    # Keep only verified contact emails that literally exist in our discovered list or scraped text.
    verified_contacts: list[ContactPoint] = []
    seen_contacts: set[str] = set()
    for cp in extracted.contact_points:
        email = cp.email.lower()
        if not is_valid_email(email) or email in seen_contacts:
            continue
        if email in allowed_emails:
            src = allowed_emails[email]
        elif email in raw_text_lower:
            src_key = _canonical_url_key(cp.source_url)
            src = allowed_source_map.get(src_key) or (bundle.source_urls[0] if bundle.source_urls else cp.source_url)
        else:
            # Drop hallucinated emails not supported by website evidence.
            continue
        seen_contacts.add(email)
        verified_contacts.append(ContactPoint(email=email, source_url=src))

    # Backfill directly discovered public emails if LLM omitted them.
    for discovered in bundle.emails:
        if discovered.email.lower() not in seen_contacts:
            seen_contacts.add(discovered.email.lower())
            verified_contacts.append(ContactPoint(email=discovered.email, source_url=discovered.source_url))

    # Keep LinkedIn URLs ONLY if explicitly discovered verbatim in website HTML/JSON-LD or Tavily search.
    verified_leadership: list[LeadershipMember] = []
    seen_leaders: set[str] = set()
    for member in extracted.leadership_team:
        name_key = " ".join(member.name.lower().split())
        if name_key in seen_leaders:
            continue
        seen_leaders.add(name_key)
        li_url = member.linkedin_url
        if li_url is not None and _canonical_url_key(li_url) not in allowed_linkedin_keys:
            li_url = None
        verified_leadership.append(LeadershipMember(name=member.name, role=member.role, linkedin_url=li_url))

    # Filter source_urls to actual crawled/search URLs only.
    verified_sources: list[str] = []
    seen_sources: set[str] = set()
    for src in extracted.source_urls:
        key = _canonical_url_key(src)
        if key in allowed_source_map and key not in seen_sources:
            seen_sources.add(key)
            verified_sources.append(allowed_source_map[key])
    for cp in verified_contacts:
        key = _canonical_url_key(cp.source_url)
        if key in allowed_source_map and key not in seen_sources:
            seen_sources.add(key)
            verified_sources.append(allowed_source_map[key])
    if not verified_sources and bundle.source_urls:
        verified_sources = list(bundle.source_urls[:3])

    # Deterministically reconcile missing_information.
    missing = list(extracted.missing_information)
    missing_lower = {m.lower() for m in missing}

    def mark_missing(field_name: str, is_empty: bool) -> None:
        nonlocal missing, missing_lower
        if is_empty and field_name not in missing_lower:
            missing.append(field_name)
            missing_lower.add(field_name)
        elif not is_empty and field_name in missing_lower:
            missing = [m for m in missing if m.lower() != field_name]
            missing_lower.discard(field_name)

    mark_missing("target_audience", len(extracted.target_audience) == 0)
    mark_missing("contact_points", len(verified_contacts) == 0)
    mark_missing("leadership_team", len(verified_leadership) == 0)

    # Bound confidence score transparently based on actual grounded evidence completeness.
    max_possible = 0.55
    if extracted.target_audience:
        max_possible += 0.10
    if verified_contacts:
        max_possible += 0.17
    if verified_leadership:
        max_possible += 0.18
        if any(m.linkedin_url for m in verified_leadership):
            max_possible = 1.0
    max_possible = min(1.0, round(max_possible, 2))
    calibrated_score = round(max(0.0, min(extracted.data_confidence_score, max_possible)), 2)

    return CompanyIntelligenceLLM(
        company_domain=bundle.domain,
        company_name=extracted.company_name,
        company_overview=extracted.company_overview,
        target_audience=extracted.target_audience,
        contact_points=verified_contacts,
        leadership_team=verified_leadership,
        data_confidence_score=calibrated_score,
        source_urls=verified_sources,
        missing_information=missing,
    )


class GroqLeadExtractor:
    """Calls Groq's chat completions API with JSON mode, Pydantic validation, and retry logic."""

    def __init__(
        self,
        settings: Settings,
        token_tracker: TokenTracker,
        logger: logging.Logger,
        client: Groq | None = None,
        tavily_searcher: TavilySearcher | None = None,
    ) -> None:
        self.settings = settings
        self.token_tracker = token_tracker
        self.logger = logger
        self._client = client
        self._tavily = tavily_searcher

        if self._client is None and settings.is_groq_configured:
            self._client = Groq(
                api_key=settings.groq_api_key,
                timeout=settings.groq_timeout_seconds,
                max_retries=0,  # Managed explicitly below so token tracking & fallback logs stay exact.
            )

        if self._tavily is None and settings.is_tavily_configured and settings.tavily_api_key:
            self._tavily = TavilySearcher(api_key=settings.tavily_api_key, logger=logger)

    @property
    def is_ready(self) -> bool:
        """Return True when a Groq client is initialized and ready for live API calls."""
        return self._client is not None

    def extract(self, bundle: CompanyContentBundle) -> CompanyIntelligenceLLM:
        """Extract and validate structured company intelligence from a cleaned content bundle."""
        if not self.is_ready or self._client is None:
            raise ExtractionError(
                "GROQ_API_KEY is not configured. Copy .env.example to .env and set a valid GROQ_API_KEY."
            )

        if not bundle.combined_markdown.strip():
            raise ExtractionError(f"No cleaned website content available for {bundle.domain}.")

        supplement = SearchSupplement()
        if self._tavily is not None:
            # Only query external search if official site lacks leadership LinkedIn profiles.
            has_person_linkedin = any("/in/" in item.url.lower() for item in bundle.linkedin_urls)
            if not has_person_linkedin:
                log_event(
                    self.logger,
                    logging.INFO,
                    f"Querying optional Tavily search for leadership data on {bundle.domain}...",
                    event="tavily_search",
                    domain=bundle.domain,
                )
                supplement = self._tavily.search_leadership(bundle.domain)

        allowed_urls = deduplicate_urls([*bundle.source_urls, *supplement.source_urls])
        working_markdown = bundle.combined_markdown
        feedback = ""
        last_error: str | None = None

        max_attempts = max(1, self.settings.groq_max_retries)
        for attempt in range(1, max_attempts + 1):
            user_prompt = build_extraction_prompt(
                domain=bundle.domain,
                website_markdown=working_markdown,
                allowed_source_urls=allowed_urls,
                external_search_context=supplement.context_text,
                validation_feedback=feedback,
            )

            try:
                response = self._client.chat.completions.create(
                    model=self.settings.groq_model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.settings.groq_temperature,
                    response_format={"type": "json_object"},
                )

                # Record real API token usage when provided by Groq.
                usage = getattr(response, "usage", None)
                if usage is not None:
                    self.token_tracker.record(
                        domain=bundle.domain,
                        model=self.settings.groq_model,
                        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                        output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                        total_tokens=(
                            int(getattr(usage, "total_tokens", 0))
                            if getattr(usage, "total_tokens", None) is not None
                            else None
                        ),
                    )

                raw_content = ""
                if response.choices and response.choices[0].message:
                    raw_content = response.choices[0].message.content or ""

                cleaned_json = _strip_json_fences(raw_content)
                parsed_dict: dict[str, Any] = json.loads(cleaned_json)
                validated = CompanyIntelligenceLLM.model_validate(parsed_dict)
                return _ground_and_calibrate(validated, bundle, supplement)

            except json.JSONDecodeError as exc:
                last_error = f"Invalid JSON response from LLM: {exc}"
                feedback = f"Your previous output was not valid JSON ({exc}). Return ONLY a valid JSON object."
                log_event(
                    self.logger,
                    logging.WARNING,
                    f"Attempt {attempt}/{max_attempts} returned invalid JSON for {bundle.domain}; retrying.",
                    event="llm_invalid_json",
                    domain=bundle.domain,
                    attempt=attempt,
                    error=str(exc),
                )

            except ValidationError as exc:
                last_error = f"Schema validation failed: {exc.errors()[0].get('msg', str(exc))}"
                feedback = (
                    "Your previous JSON failed Pydantic schema validation:\n"
                    f"{exc}\nFix every error (especially ensuring company_overview is EXACTLY 2 sentences)."
                )
                log_event(
                    self.logger,
                    logging.WARNING,
                    f"Attempt {attempt}/{max_attempts} failed schema validation for {bundle.domain}; retrying.",
                    event="llm_validation_error",
                    domain=bundle.domain,
                    attempt=attempt,
                    error=last_error,
                )

            except RateLimitError as exc:
                last_error = f"Groq API rate limit reached: {exc}"
                log_event(
                    self.logger,
                    logging.WARNING,
                    f"Groq rate limit hit for {bundle.domain} (attempt {attempt}/{max_attempts}).",
                    event="llm_rate_limit",
                    domain=bundle.domain,
                    attempt=attempt,
                )
                if attempt < max_attempts:
                    time.sleep(min(2.0 ** attempt, 12.0))

            except (BadRequestError, APIStatusError) as exc:
                last_error = f"Groq API error ({getattr(exc, 'status_code', 'unknown')}): {exc}"
                if _is_token_limit_error(exc) and len(working_markdown) > 3500:
                    # Shrink content aggressively and retry once within token limits.
                    working_markdown = working_markdown[: max(3000, int(len(working_markdown) * 0.55))].rsplit("\n", 1)[0]
                    log_event(
                        self.logger,
                        logging.WARNING,
                        f"Token limit error for {bundle.domain}; trimmed content to {len(working_markdown)} chars and retrying.",
                        event="llm_token_limit",
                        domain=bundle.domain,
                        attempt=attempt,
                        trimmed_chars=len(working_markdown),
                    )
                    continue
                log_event(
                    self.logger,
                    logging.ERROR,
                    f"Groq API status error for {bundle.domain}: {last_error}",
                    event="llm_api_error",
                    domain=bundle.domain,
                    attempt=attempt,
                )
                # Do not retry permanent 4xx errors other than 429/token-limit.
                status = getattr(exc, "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    break
                if attempt < max_attempts:
                    time.sleep(min(1.5 ** attempt, 8.0))

            except (APITimeoutError, APIConnectionError, APIError) as exc:
                last_error = f"Groq API connectivity/server error: {exc}"
                log_event(
                    self.logger,
                    logging.WARNING,
                    f"Transient Groq API error for {bundle.domain} (attempt {attempt}/{max_attempts}): {exc}",
                    event="llm_transient_error",
                    domain=bundle.domain,
                    attempt=attempt,
                )
                if attempt < max_attempts:
                    time.sleep(min(1.5 ** attempt, 8.0))

            except Exception as exc:  # noqa: BLE001
                last_error = f"Unexpected LLM extraction error: {exc}"
                log_event(
                    self.logger,
                    logging.ERROR,
                    f"Unexpected LLM error for {bundle.domain}: {exc}",
                    event="llm_unexpected_error",
                    domain=bundle.domain,
                    attempt=attempt,
                )
                break

        raise ExtractionError(last_error or f"LLM extraction failed for {bundle.domain}.")
