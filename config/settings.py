"""Centralized application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from project root without overriding explicitly set environment variables.
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Verified GroqCloud self-serve pricing in USD per 1M tokens.
# Models not listed here will report estimated_cost_usd as None (never invented).
# Reference: https://groq.com/pricing/ (checked for standard synchronous API tier).
GROQ_MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
    "openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
}

DEFAULT_TARGET_DOMAINS: tuple[str, ...] = (
    "postman.com",
    "supabase.com",
    "vapi.ai",
)

# High-priority URL path keywords aligned with company intelligence extraction.
PRIORITY_PATH_KEYWORDS: tuple[str, ...] = (
    "/about",
    "/about-us",
    "/company",
    "/team",
    "/leadership",
    "/contact",
    "/pricing",
    "/product",
    "/solutions",
)

# Secondary useful paths explored only when higher-priority pages do not fill the crawl budget.
SECONDARY_PATH_KEYWORDS: tuple[str, ...] = (
    "/platform",
    "/features",
    "/enterprise",
    "/customers",
    "/contact-us",
    "/who-we-are",
    "/security",
    "/privacy",
    "/terms",
    "/legal",
    "/support",
    "/sales",
)

# Fallback candidate paths probed politely only if homepage link discovery yields very few pages.
FALLBACK_PROBE_PATHS: tuple[str, ...] = (
    "/about",
    "/company",
    "/contact",
    "/pricing",
)

# Path fragments that are noisy or out of scope for company overview/leadership extraction.
EXCLUDED_PATH_SEGMENTS: tuple[str, ...] = (
    "/blog/",
    "/docs/",
    "/documentation/",
    "/changelog",
    "/release-notes",
    "/status",
    "/login",
    "/signin",
    "/sign-in",
    "/signup",
    "/sign-up",
    "/register",
    "/auth/",
    "/oauth/",
    "/api/",
    "/community/",
    "/forum/",
    "/careers/",
    "/jobs/",
    "/events/",
    "/webinars/",
    "/templates/",
    "/integrations/",
    "/downloads/",
    "/wp-content/",
    "/assets/",
    "/static/",
    "/cdn-cgi/",
)

# File extensions that should never be crawled by Playwright.
EXCLUDED_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".bmp",
    ".css",
    ".js",
    ".mjs",
    ".map",
    ".json",
    ".xml",
    ".rss",
    ".atom",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".mp4",
    ".webm",
    ".mp3",
    ".wav",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".otf",
    ".csv",
    ".xlsx",
    ".doc",
    ".docx",
)

# Anti-bot / CAPTCHA indicators used to stop politely instead of attempting to bypass protections.
ANTIBOT_TITLE_INDICATORS: tuple[str, ...] = (
    "just a moment...",
    "attention required",
    "verify you are human",
    "access denied",
    "bot verification",
    "security check",
    "checking your browser",
    "please verify",
    "ddos protection",
    "are you a robot",
)

ANTIBOT_BODY_INDICATORS: tuple[str, ...] = (
    "cf-turnstile",
    "cf-challenge-running",
    "g-recaptcha",
    "h-captcha",
    "verify you are human",
    "checking if the site connection is secure",
    "enable javascript and cookies to continue",
    "px-captcha",
    "akamai ghost",
)


def _get_env_int(name: str, default: int, minimum: int = 1) -> int:
    """Safely parse an integer environment variable with a lower bound."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _get_env_float(name: str, default: float, minimum: float = 0.0) -> float:
    """Safely parse a float environment variable with a lower bound."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


def _get_env_bool(name: str, default: bool = False) -> bool:
    """Safely parse a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the enrichment pipeline."""

    groq_api_key: str | None = field(default_factory=lambda: (os.getenv("GROQ_API_KEY") or "").strip() or None)
    groq_model: str = field(default_factory=lambda: (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip())
    groq_max_retries: int = field(default_factory=lambda: _get_env_int("GROQ_MAX_RETRIES", 3, minimum=1))
    groq_timeout_seconds: float = field(default_factory=lambda: _get_env_float("GROQ_TIMEOUT_SECONDS", 60.0, minimum=5.0))
    groq_temperature: float = 0.0

    enable_tavily_search: bool = field(default_factory=lambda: _get_env_bool("ENABLE_TAVILY_SEARCH", False))
    tavily_api_key: str | None = field(default_factory=lambda: (os.getenv("TAVILY_API_KEY") or "").strip() or None)

    max_pages_per_domain: int = field(default_factory=lambda: _get_env_int("MAX_PAGES_PER_DOMAIN", 8, minimum=1))
    page_timeout_ms: int = field(default_factory=lambda: _get_env_int("PAGE_TIMEOUT_MS", 25000, minimum=3000))
    request_delay_seconds: float = field(default_factory=lambda: _get_env_float("REQUEST_DELAY_SECONDS", 1.0, minimum=0.0))
    max_content_chars: int = field(default_factory=lambda: _get_env_int("MAX_CONTENT_CHARS", 18000, minimum=2000))
    max_chars_per_page: int = field(default_factory=lambda: _get_env_int("MAX_CHARS_PER_PAGE", 4000, minimum=500))
    robots_timeout_seconds: float = 8.0
    user_agent: str = field(
        default_factory=lambda: (
            os.getenv("USER_AGENT")
            or "AutonomousLeadEnrichmentAgent/1.0 (+polite-crawler)"
        ).strip()
    )

    log_level: str = field(default_factory=lambda: (os.getenv("LOG_LEVEL") or "INFO").strip().upper())
    output_path: Path = field(default_factory=lambda: PROJECT_ROOT / (os.getenv("OUTPUT_PATH") or "output/output.json"))
    log_file: Path | None = field(
        default_factory=lambda: (
            PROJECT_ROOT / os.getenv("LOG_FILE", "output/agent.log").strip()
            if (os.getenv("LOG_FILE", "output/agent.log") or "").strip()
            else None
        )
    )

    @property
    def is_groq_configured(self) -> bool:
        """Return True when a non-placeholder Groq API key is configured."""
        if not self.groq_api_key:
            return False
        lowered = self.groq_api_key.lower()
        return "your_groq_api_key" not in lowered and "your_api_key" not in lowered

    @property
    def is_tavily_configured(self) -> bool:
        """Return True when Tavily search is enabled and an API key is configured."""
        return bool(self.enable_tavily_search and self.tavily_api_key)
