"""HTML cleaning, Markdown conversion, deduplication, and token-aware content optimization."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Comment, Tag

from scraper.browser import FetchedPage
from utils.validators import (
    clean_whitespace,
    deduplicate_urls,
    extract_emails,
    extract_linkedin_urls,
    is_valid_email,
    normalize_url,
)

# Tags always stripped before converting HTML into Markdown text.
_ALWAYS_REMOVE_TAGS = (
    "script",
    "style",
    "svg",
    "noscript",
    "iframe",
    "canvas",
    "template",
    "object",
    "embed",
    "video",
    "audio",
    "picture",
    "source",
    "map",
    "area",
    "input",
    "button",
    "select",
    "option",
    "textarea",
)

# Boilerplate navigation/ad/cookie containers matched by id/class/role/aria-label.
_BOILERPLATE_ATTR_PATTERN = re.compile(
    r"(?:cookie|gdpr|consent|onetrust|banner-cookie|privacy-banner|ad-container|adsbox|advert|"
    r"popup|modal-overlay|newsletter-modal|social-share|breadcrumb|skip-link)",
    re.IGNORECASE,
)

_PRIORITY_RELEVANCE_TERMS = (
    "about",
    "company",
    "team",
    "leadership",
    "founder",
    "ceo",
    "cto",
    "contact",
    "pricing",
    "product",
    "solution",
)


@dataclass
class DiscoveredEmail:
    """Public email extracted directly from website HTML or metadata."""

    email: str
    source_url: str


@dataclass
class DiscoveredLinkedIn:
    """Public LinkedIn URL extracted directly from website HTML or structured metadata."""

    url: str
    source_url: str
    anchor_text: str = ""


@dataclass
class CleanedPage:
    """Cleaned, deduplicated content representation for a single scraped page."""

    url: str
    title: str = ""
    meta_description: str = ""
    og_site_name: str = ""
    main_heading: str = ""
    subheadings: list[str] = field(default_factory=list)
    markdown: str = ""
    emails: list[DiscoveredEmail] = field(default_factory=list)
    linkedin_urls: list[DiscoveredLinkedIn] = field(default_factory=list)
    structured_data: list[str] = field(default_factory=list)
    relevance_score: int = 0


@dataclass
class CompanyContentBundle:
    """Token-optimized multi-page website digest prepared for LLM extraction."""

    domain: str
    pages: list[CleanedPage] = field(default_factory=list)
    combined_markdown: str = ""
    source_urls: list[str] = field(default_factory=list)
    emails: list[DiscoveredEmail] = field(default_factory=list)
    linkedin_urls: list[DiscoveredLinkedIn] = field(default_factory=list)
    structured_data: list[str] = field(default_factory=list)
    total_chars: int = 0


def _compute_page_relevance(url: str) -> int:
    """Score scraped pages so about/team/contact/company pages receive the highest LLM token budget."""
    path = (urlparse(url).path or "/").lower()
    if path in {"", "/"}:
        return 100
    for term in ("about", "company", "team", "leadership", "founder"):
        if term in path:
            return 95
    if "contact" in path:
        return 90
    if "product" in path or "solution" in path or "platform" in path:
        return 80
    if "pricing" in path or "enterprise" in path or "customer" in path:
        return 75
    return 50


def _extract_json_ld_signals(soup: BeautifulSoup, page_url: str) -> tuple[list[str], list[DiscoveredEmail], list[DiscoveredLinkedIn]]:
    """Extract high-signal Organization/Person facts, emails, and LinkedIn links from JSON-LD before removing scripts."""
    snippets: list[str] = []
    emails: list[DiscoveredEmail] = []
    linkedin_items: list[DiscoveredLinkedIn] = []
    seen_emails: set[str] = set()
    seen_li: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return

        node_type = node.get("@type")
        type_str = ", ".join(node_type) if isinstance(node_type, list) else str(node_type or "")

        if any(t in type_str for t in ("Organization", "Corporation", "SoftwareApplication", "WebSite")):
            name = node.get("name")
            desc = node.get("description")
            email = node.get("email")
            same_as = node.get("sameAs")
            founder = node.get("founder")

            parts: list[str] = []
            if name and isinstance(name, str):
                parts.append(f"Name: {name.strip()}")
            if desc and isinstance(desc, str):
                parts.append(f"Description: {clean_whitespace(desc)[:350]}")
            if email and isinstance(email, str):
                cand = email.replace("mailto:", "").strip().lower()
                if is_valid_email(cand) and cand not in seen_emails:
                    seen_emails.add(cand)
                    emails.append(DiscoveredEmail(email=cand, source_url=page_url))
                    parts.append(f"Email: {cand}")
            if same_as:
                urls = same_as if isinstance(same_as, list) else [same_as]
                for li in extract_linkedin_urls([str(u) for u in urls if u]):
                    if li not in seen_li:
                        seen_li.add(li)
                        linkedin_items.append(DiscoveredLinkedIn(url=li, source_url=page_url, anchor_text=str(name or "")))
            if founder:
                walk(founder)
            if parts:
                snippets.append(f"[{type_str}] " + " | ".join(parts))

        elif "Person" in type_str:
            name = node.get("name")
            role = node.get("jobTitle") or node.get("roleName")
            same_as = node.get("sameAs")
            if name and isinstance(name, str):
                role_txt = f" - {role.strip()}" if isinstance(role, str) and role.strip() else ""
                snippets.append(f"[Person] {name.strip()}{role_txt}")
            if same_as:
                urls = same_as if isinstance(same_as, list) else [same_as]
                for li in extract_linkedin_urls([str(u) for u in urls if u]):
                    if li not in seen_li:
                        seen_li.add(li)
                        linkedin_items.append(DiscoveredLinkedIn(url=li, source_url=page_url, anchor_text=str(name or "")))

        # Check contactPoint entries inside Organization schemas.
        contact_points = node.get("contactPoint")
        if contact_points:
            walk(contact_points)
        if "ContactPoint" in type_str:
            email = node.get("email")
            if isinstance(email, str):
                cand = email.replace("mailto:", "").strip().lower()
                if is_valid_email(cand) and cand not in seen_emails:
                    seen_emails.add(cand)
                    emails.append(DiscoveredEmail(email=cand, source_url=page_url))

        graph = node.get("@graph")
        if graph:
            walk(graph)

    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.IGNORECASE)}):
        raw = (script.string or script.get_text() or "").strip()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        walk(data)

    return snippets, emails, linkedin_items


def _harvest_contacts_and_social(soup: BeautifulSoup, page_url: str) -> tuple[list[DiscoveredEmail], list[DiscoveredLinkedIn]]:
    """Harvest mailto links, visible emails, and LinkedIn links across the full page BEFORE removing footers/nav."""
    emails: list[DiscoveredEmail] = []
    seen_emails: set[str] = set()
    linkedin_items: list[DiscoveredLinkedIn] = []
    seen_li: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href") or "").strip()
        if href.lower().startswith("mailto:"):
            raw_addr = href[7:].split("?", 1)[0].strip().lower()
            if is_valid_email(raw_addr) and raw_addr not in seen_emails:
                seen_emails.add(raw_addr)
                emails.append(DiscoveredEmail(email=raw_addr, source_url=page_url))
        elif "linkedin.com/" in href.lower():
            for li_url in extract_linkedin_urls([href]):
                if li_url not in seen_li:
                    seen_li.add(li_url)
                    anchor_txt = clean_whitespace(anchor.get_text(" ", strip=True))[:80]
                    linkedin_items.append(DiscoveredLinkedIn(url=li_url, source_url=page_url, anchor_text=anchor_txt))

    # Also scan visible text (excluding script/style tags) for plain-text email addresses.
    text_nodes: list[str] = []
    for text_el in soup.find_all(string=True):
        parent = text_el.parent
        if parent and parent.name in {"script", "style", "noscript", "svg"}:
            continue
        chunk = str(text_el)
        if "@" in chunk:
            text_nodes.append(chunk)

    for found_email in extract_emails(" ".join(text_nodes)):
        if found_email not in seen_emails:
            seen_emails.add(found_email)
            emails.append(DiscoveredEmail(email=found_email, source_url=page_url))

    return emails, linkedin_items


def _remove_boilerplate(soup: BeautifulSoup) -> None:
    """Strip scripts, styles, SVGs, navigation menus, footers, cookie banners, and ads."""
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    for tag_name in _ALWAYS_REMOVE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Remove navigation menus, footers, sidebars, and ad/cookie banners.
    for tag in list(soup.find_all(True)):
        if tag.attrs is None:
            continue
        name = (tag.name or "").lower()
        if name in {"nav", "footer", "aside"}:
            tag.decompose()
            continue

        role = str(tag.get("role") or "").lower()
        if role in {"navigation", "banner", "contentinfo", "complementary", "dialog"}:
            # Keep <header> or main container if it contains the sole <h1>.
            if tag.find("h1") is None:
                tag.decompose()
                continue

        # Check aria-label, id, and class tokens for cookie/consent/ad overlays.
        classes = " ".join(tag.get("class") or [])
        ident = str(tag.get("id") or "")
        aria = str(tag.get("aria-label") or "")
        combined_attrs = f"{ident} {classes} {aria}"
        if name not in {"html", "body", "main", "article"} and _BOILERPLATE_ATTR_PATTERN.search(combined_attrs):
            # Do not accidentally remove large main content wrappers.
            text_len = len(tag.get_text(" ", strip=True))
            if text_len < 1200 and tag.find("h1") is None:
                tag.decompose()
                continue

        # Strip noisy HTML attributes once boilerplate checks are done.
        tag.attrs = {}


def _element_to_markdown_lines(root: Tag) -> tuple[str, list[str], list[str]]:
    """Convert cleaned DOM elements into deduplicated Markdown headings, paragraphs, and bullet lists."""
    main_heading = ""
    subheadings: list[str] = []
    lines: list[str] = []
    seen_lines: set[str] = set()

    def add_line(prefix: str, raw_text: str, min_len: int = 2) -> None:
        cleaned = re.sub(r"\s+", " ", raw_text or "").strip()
        if len(cleaned) < min_len:
            return
        dedupe_key = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
        if not dedupe_key or dedupe_key in seen_lines:
            return
        seen_lines.add(dedupe_key)
        lines.append(f"{prefix}{cleaned}")

    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote"]):
        # Avoid emitting duplicate text from nested <p> inside <li> or nested containers.
        if el.name == "p" and el.find_parent("li") is not None:
            continue
        if el.name == "li" and el.find(["h2", "h3", "p"]) is not None and len(el.get_text(" ", strip=True)) > 400:
            continue

        text = el.get_text(" ", strip=True)
        if not text:
            continue

        if el.name == "h1":
            if not main_heading:
                main_heading = re.sub(r"\s+", " ", text).strip()
            add_line("# ", text, min_len=2)
        elif el.name == "h2":
            sh = re.sub(r"\s+", " ", text).strip()
            if sh and sh not in subheadings:
                subheadings.append(sh)
            add_line("## ", text, min_len=2)
        elif el.name in {"h3", "h4"}:
            sh = re.sub(r"\s+", " ", text).strip()
            if sh and sh not in subheadings and len(subheadings) < 25:
                subheadings.append(sh)
            add_line("### ", text, min_len=2)
        elif el.name == "li":
            add_line("- ", text, min_len=4)
        elif el.name == "blockquote":
            add_line("> ", text, min_len=10)
        else:
            add_line("", text, min_len=12)

    # Fallback if modern SPA rendered content primarily inside <div>/<span> rather than <p>.
    if len("\n".join(lines)) < 150:
        for block_text in root.stripped_strings:
            cleaned = re.sub(r"\s+", " ", block_text).strip()
            if len(cleaned) >= 25:
                add_line("", cleaned, min_len=25)

    markdown = clean_whitespace("\n".join(lines))
    return main_heading, subheadings, markdown


def extract_page_content(page: FetchedPage, max_chars: int = 4000) -> CleanedPage:
    """Parse raw HTML from a ``FetchedPage`` into a clean, deduplicated Markdown ``CleanedPage``."""
    soup = BeautifulSoup(page.html or "", "html.parser")

    title = (page.title or "").strip()
    if not title and soup.title and soup.title.string:
        title = clean_whitespace(soup.title.string)

    meta_description = ""
    meta_desc_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.IGNORECASE)})
    if meta_desc_tag and meta_desc_tag.get("content"):
        meta_description = clean_whitespace(str(meta_desc_tag["content"]))
    if not meta_description:
        og_desc = soup.find("meta", attrs={"property": re.compile(r"^og:description$", re.IGNORECASE)})
        if og_desc and og_desc.get("content"):
            meta_description = clean_whitespace(str(og_desc["content"]))

    og_site_name = ""
    og_site = soup.find("meta", attrs={"property": re.compile(r"^og:site_name$", re.IGNORECASE)})
    if og_site and og_site.get("content"):
        og_site_name = clean_whitespace(str(og_site["content"]))

    # Harvest high-value structured metadata and contact/social links BEFORE removing scripts/footer.
    json_ld_snippets, json_ld_emails, json_ld_li = _extract_json_ld_signals(soup, page.final_url)
    html_emails, html_li = _harvest_contacts_and_social(soup, page.final_url)

    # Deduplicate discovered emails and LinkedIn URLs.
    emails: list[DiscoveredEmail] = []
    seen_e: set[str] = set()
    for item in (*json_ld_emails, *html_emails):
        if item.email not in seen_e:
            seen_e.add(item.email)
            emails.append(item)

    linkedin_urls: list[DiscoveredLinkedIn] = []
    seen_l: set[str] = set()
    for item in (*json_ld_li, *html_li):
        key = item.url.lower().replace("://www.", "://", 1)
        if key not in seen_l:
            seen_l.add(key)
            linkedin_urls.append(item)

    _remove_boilerplate(soup)

    body_root: Tag | None = soup.find("main") or soup.body or soup
    main_heading, subheadings, markdown = _element_to_markdown_lines(body_root)

    # If <main> was unexpectedly tiny (e.g., content outside <main>), fall back to <body>.
    if body_root is not soup.body and soup.body is not None and len(markdown) < 200:
        main_heading, subheadings, markdown = _element_to_markdown_lines(soup.body)

    if len(markdown) > max_chars:
        markdown = markdown[:max_chars].rsplit("\n", 1)[0].strip() + "\n[...truncated for token budget...]"

    return CleanedPage(
        url=normalize_url(page.final_url) or page.final_url,
        title=title,
        meta_description=meta_description,
        og_site_name=og_site_name,
        main_heading=main_heading,
        subheadings=subheadings[:15],
        markdown=markdown,
        emails=emails,
        linkedin_urls=linkedin_urls,
        structured_data=json_ld_snippets[:12],
        relevance_score=_compute_page_relevance(page.final_url),
    )


def build_company_content_bundle(
    domain: str,
    pages: list[FetchedPage],
    max_chars_per_page: int = 4000,
    max_total_chars: int = 18000,
) -> CompanyContentBundle:
    """Clean all scraped pages for a company and assemble a deduplicated, token-optimized Markdown digest."""
    cleaned_pages = [extract_page_content(page, max_chars=max_chars_per_page) for page in pages if page.ok]
    cleaned_pages.sort(key=lambda p: (-p.relevance_score, len(p.url)))

    all_emails: list[DiscoveredEmail] = []
    seen_emails: set[str] = set()
    all_linkedin: list[DiscoveredLinkedIn] = []
    seen_li: set[str] = set()
    all_structured: list[str] = []
    seen_structured: set[str] = set()

    for page in cleaned_pages:
        for email_item in page.emails:
            if email_item.email not in seen_emails:
                seen_emails.add(email_item.email)
                all_emails.append(email_item)
        for li_item in page.linkedin_urls:
            key = li_item.url.lower().replace("://www.", "://", 1)
            if key not in seen_li:
                seen_li.add(key)
                all_linkedin.append(li_item)
        for snippet in page.structured_data:
            if snippet not in seen_structured:
                seen_structured.add(snippet)
                all_structured.append(snippet)

    # Cross-page duplicate paragraph removal to maximize unique information per token.
    seen_paragraphs: set[str] = set()
    sections: list[str] = []
    remaining_budget = max_total_chars

    if all_structured:
        ld_section = "### Structured Schema.org Metadata (JSON-LD)\n" + "\n".join(f"- {s}" for s in all_structured[:15])
        sections.append(ld_section)
        remaining_budget -= len(ld_section)

    if all_emails:
        email_section = "### Public Emails Discovered Directly on Website\n" + "\n".join(
            f"- {e.email} (source: {e.source_url})" for e in all_emails[:20]
        )
        sections.append(email_section)
        remaining_budget -= len(email_section)

    if all_linkedin:
        li_section = "### Public LinkedIn URLs Discovered Directly on Website\n" + "\n".join(
            f"- {li.url}" + (f" [anchor: {li.anchor_text}]" if li.anchor_text else "") + f" (source: {li.source_url})"
            for li in all_linkedin[:20]
        )
        sections.append(li_section)
        remaining_budget -= len(li_section)

    for page in cleaned_pages:
        if remaining_budget <= 250:
            break

        header_lines = [f"### Page: {page.url}"]
        if page.title:
            header_lines.append(f"Title: {page.title}")
        if page.og_site_name:
            header_lines.append(f"Site Name: {page.og_site_name}")
        if page.meta_description:
            header_lines.append(f"Meta Description: {page.meta_description}")

        deduped_body_lines: list[str] = []
        for line in page.markdown.splitlines():
            key = re.sub(r"[^a-z0-9]+", " ", line.lower()).strip()
            # Always keep short headings for context; deduplicate longer prose across pages.
            if len(key) >= 35:
                if key in seen_paragraphs:
                    continue
                seen_paragraphs.add(key)
            deduped_body_lines.append(line)

        page_body = "\n".join(deduped_body_lines).strip()
        if not page_body and not page.meta_description:
            continue

        section_text = "\n".join(header_lines) + ("\n\n" + page_body if page_body else "")
        if len(section_text) > remaining_budget:
            section_text = section_text[:remaining_budget].rsplit("\n", 1)[0].strip()

        sections.append(section_text)
        remaining_budget -= len(section_text) + 2

    combined = "\n\n---\n\n".join(sections).strip()
    source_urls = deduplicate_urls([p.url for p in cleaned_pages])

    return CompanyContentBundle(
        domain=domain,
        pages=cleaned_pages,
        combined_markdown=combined,
        source_urls=source_urls,
        emails=all_emails,
        linkedin_urls=all_linkedin,
        structured_data=all_structured,
        total_chars=len(combined),
    )
