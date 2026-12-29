"""Domain validation, URL normalization, deduplication, and text/email helpers."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

# Strict domain regex supporting multi-level domains and standard TLDs (>= 2 alpha chars).
_DOMAIN_PATTERN = re.compile(
    r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$"
)

# Public email regex.
_EMAIL_PATTERN = re.compile(
    r"\b([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,24})\b"
)

# Query parameters that commonly duplicate otherwise identical pages.
_TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "ref",
    "source",
    "gclid",
    "fbclid",
    "msclkid",
    "mc_cid",
    "mc_eid",
    "_hsenc",
    "_hsmi",
}

# Domains and file suffixes that frequently trigger false-positive email matches
# (RFC 2606 reserved example domains, UI mockup placeholders, error trackers).
_IGNORED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "example.edu",
    "acme.com",
    "acme.io",
    "acmecorp.com",
    "sentry.io",
    "sentry-next.wixpress.com",
    "wixpress.com",
    "domain.com",
    "email.com",
    "yourdomain.com",
    "company.com",
    "mywebsite.com",
    "test.com",
    "foo.com",
    "bar.com",
    "localhost",
}

_IGNORED_EMAIL_DOMAIN_SUFFIXES = (
    ".example.com",
    ".example.org",
    ".example.net",
    ".example",
    ".invalid",
    ".localhost",
    ".test",
    ".sentry.io",
    ".wixpress.com",
)

_PLACEHOLDER_EMAIL_LOCALS = {
    "you",
    "yourname",
    "your.name",
    "your-name",
    "your_email",
    "your.email",
    "name",
    "email",
    "username",
    "user",
    "someone",
    "janedoe",
    "johndoe",
    "jane.doe",
    "john.doe",
}

_IGNORED_EMAIL_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".css",
    ".js",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".map",
)

# Common abbreviations that should not split sentences prematurely.
_ABBREVIATION_PATTERN = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Inc|Ltd|LLC|Corp|Co|No|U\.S|U\.K|A\.I)\.",
    re.IGNORECASE,
)

# LinkedIn URL matcher for public profile and company pages.
_LINKEDIN_PATTERN = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?(?:www\.)?linkedin\.com/(?:in|company)/[a-zA-Z0-9\-_%]+/?",
    re.IGNORECASE,
)


def validate_and_normalize_domain(raw_input: str) -> str | None:
    """Validate and normalize a raw domain or URL string to a bare lowercase domain.

    Returns ``None`` when the input is empty, an IP address, localhost, or invalid.
    """
    if not isinstance(raw_input, str):
        return None

    candidate = raw_input.strip()
    if not candidate:
        return None

    # Handle mailto: or whitespace-containing invalid inputs.
    if candidate.lower().startswith(("mailto:", "javascript:", "tel:", "data:")):
        return None
    if any(ch.isspace() for ch in candidate):
        return None

    # Prepend scheme if absent so urlparse extracts netloc consistently.
    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"}:
        return None

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host == "localhost":
        return None

    # Strip leading www. for canonical domain deduplication.
    if host.startswith("www."):
        host = host[4:]

    # Reject raw IP addresses.
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass

    # Support internationalized domain names safely.
    try:
        ascii_host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return None

    if not _DOMAIN_PATTERN.match(ascii_host):
        return None

    return ascii_host


def deduplicate_domains(raw_domains: Iterable[str]) -> tuple[list[str], list[dict[str, str]]]:
    """Validate, normalize, and deduplicate domains while preserving input order.

    Returns a tuple of ``(valid_unique_domains, invalid_entries)``.
    """
    valid: list[str] = []
    seen: set[str] = set()
    invalid: list[dict[str, str]] = []

    for item in raw_domains:
        normalized = validate_and_normalize_domain(item)
        if not normalized:
            invalid.append({"input": str(item), "reason": "Invalid or unsupported domain format"})
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        valid.append(normalized)

    return valid, invalid


def normalize_url(url: str, base_url: str | None = None, default_scheme: str = "https") -> str:
    """Normalize a URL by resolving relative paths, stripping fragments/tracking params, and lowercasing host."""
    raw = (url or "").strip()
    if not raw:
        return ""

    if base_url:
        raw = urljoin(base_url, raw)
    elif "://" not in raw and not raw.startswith(("mailto:", "tel:", "javascript:")):
        raw = f"{default_scheme}://{raw}"

    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        return ""

    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return ""

    port = parsed.port
    if (scheme == "https" and port == 443) or (scheme == "http" and port == 80) or port is None:
        netloc = host
    else:
        netloc = f"{host}:{port}"

    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    # Filter tracking query parameters and sort remaining for canonical comparison.
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_QUERY_PARAMS
    ]
    query_pairs.sort()
    query = urlencode(query_pairs)

    return urlunparse((scheme, netloc, path, "", query, ""))


def deduplicate_urls(urls: Iterable[str]) -> list[str]:
    """Normalize and deduplicate a sequence of URLs while preserving first-seen order."""
    result: list[str] = []
    seen: set[str] = set()

    for url in urls:
        norm = normalize_url(url)
        if not norm:
            continue
        key = norm.replace("://www.", "://", 1)
        if key in seen:
            continue
        seen.add(key)
        result.append(norm)

    return result


def is_internal_url(url: str, base_domain: str) -> bool:
    """Return True if ``url`` belongs to ``base_domain`` (including ``www.`` alias)."""
    norm = normalize_url(url)
    if not norm:
        return False

    base = validate_and_normalize_domain(base_domain)
    if not base:
        return False

    host = (urlparse(norm).hostname or "").lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]

    return host == base


def is_valid_email(email: str) -> bool:
    """Validate a candidate public business email address and reject asset false positives."""
    if not isinstance(email, str):
        return False

    cleaned = email.strip().lower()
    if not cleaned or len(cleaned) > 254:
        return False

    if not re.fullmatch(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,24}", cleaned):
        return False

    if ".." in cleaned:
        return False

    local_part, domain = cleaned.split("@", 1)
    if not local_part or local_part.startswith(".") or local_part.endswith("."):
        return False

    if domain in _IGNORED_EMAIL_DOMAINS or domain.endswith(_IGNORED_EMAIL_DOMAIN_SUFFIXES):
        return False

    if local_part in _PLACEHOLDER_EMAIL_LOCALS:
        return False

    if any(cleaned.endswith(ext) for ext in _IGNORED_EMAIL_EXTENSIONS):
        return False

    # Reject retina image strings such as hero@2x.png or icon@3x.webp.
    if re.search(r"@[1-4]x\.", cleaned):
        return False

    # Require valid domain structure on the right-hand side.
    return validate_and_normalize_domain(domain) is not None


def extract_emails(text: str) -> list[str]:
    """Extract, validate, normalize, and deduplicate email addresses from arbitrary text."""
    if not text:
        return []

    found: list[str] = []
    seen: set[str] = set()

    for match in _EMAIL_PATTERN.finditer(text):
        candidate = match.group(1).strip(".,;:!?\"'()[]<>").lower()
        if candidate.startswith("u003e"):
            candidate = candidate[5:]
        if not is_valid_email(candidate):
            continue
        if candidate in seen:
            continue
        seen.add(candidate)
        found.append(candidate)

    return found


def extract_linkedin_urls(urls: Iterable[str]) -> list[str]:
    """Extract and deduplicate valid public LinkedIn profile or company URLs."""
    found: list[str] = []
    seen: set[str] = set()

    for raw in urls:
        if not raw:
            continue
        for match in _LINKEDIN_PATTERN.finditer(raw):
            norm = normalize_url(match.group(0))
            if not norm:
                continue
            key = norm.lower().replace("://www.", "://", 1)
            # Normalize regional subdomains like uk.linkedin.com -> keep original or canonical key
            key = re.sub(r"^https?://[a-z]{2,3}\.linkedin\.com", "https://linkedin.com", key)
            if key in seen:
                continue
            seen.add(key)
            found.append(norm)

    return found


def count_sentences(text: str) -> int:
    """Estimate sentence count while avoiding splits on common abbreviations and decimals."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return 0

    protected = _ABBREVIATION_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), cleaned)
    # Protect decimal numbers such as 2.5 or v1.0.
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    # Protect domain names such as postman.com or vapi.ai inside prose.
    protected = re.sub(r"\b([a-zA-Z0-9\-]+)\.(com|ai|io|org|net|co|dev|app)\b", r"\1<DOT>\2", protected, flags=re.IGNORECASE)

    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", protected) if p.strip()]
    return len([p for p in parts if re.search(r"[a-zA-Z0-9]", p)])


def clean_whitespace(text: str) -> str:
    """Collapse repeated spaces/tabs while preserving intentional paragraph breaks."""
    if not text:
        return ""
    lines = [re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in text.splitlines()]
    collapsed: list[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                collapsed.append("")
        else:
            blank_count = 0
            collapsed.append(line)
    return "\n".join(collapsed).strip()
