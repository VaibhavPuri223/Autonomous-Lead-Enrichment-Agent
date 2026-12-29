"""Unit tests for domain validation, URL normalization, deduplication, and extraction helpers."""

from __future__ import annotations

import pytest

from scraper.browser import FetchedPage
from scraper.content_extractor import build_company_content_bundle, extract_page_content
from scraper.crawler import _diversify_candidates, _score_candidate_url
from utils.validators import (
    count_sentences,
    deduplicate_domains,
    deduplicate_urls,
    extract_emails,
    extract_linkedin_urls,
    is_internal_url,
    is_valid_email,
    normalize_url,
    validate_and_normalize_domain,
)


class TestDomainValidation:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("postman.com", "postman.com"),
            ("https://postman.com", "postman.com"),
            ("http://www.supabase.com/pricing?plan=pro#faq", "supabase.com"),
            ("  WWW.VAPI.AI/  ", "vapi.ai"),
            ("https://sub.domain.co.uk/about", "sub.domain.co.uk"),
        ],
    )
    def test_valid_domains(self, raw: str, expected: str) -> None:
        assert validate_and_normalize_domain(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "not a domain",
            "localhost",
            "http://localhost:8000",
            "127.0.0.1",
            "192.168.1.1",
            "mailto:hello@postman.com",
            "javascript:void(0)",
            "singleword",
            "https://-bad.com",
            "ftp://postman.com",
        ],
    )
    def test_invalid_domains(self, raw: str) -> None:
        assert validate_and_normalize_domain(raw) is None

    def test_deduplicate_domains_preserves_order_and_reports_invalid(self) -> None:
        raw = [
            "postman.com",
            "https://www.postman.com/about",
            "invalid domain",
            "supabase.com",
            "SUPABASE.COM/",
            "127.0.0.1",
            "vapi.ai",
        ]
        valid, invalid = deduplicate_domains(raw)
        assert valid == ["postman.com", "supabase.com", "vapi.ai"]
        assert len(invalid) == 2


class TestUrlNormalizationAndDeduplication:
    def test_normalize_url_strips_fragment_tracking_and_trailing_slash(self) -> None:
        url = "HTTPS://Postman.com/about/?utm_source=google&ref=nav&keep=1#team"
        assert normalize_url(url) == "https://postman.com/about?keep=1"

    def test_normalize_relative_url(self) -> None:
        assert normalize_url("/pricing/", base_url="https://supabase.com/docs") == "https://supabase.com/pricing"

    def test_normalize_rejects_non_http_schemes(self) -> None:
        assert normalize_url("mailto:sales@supabase.com") == ""
        assert normalize_url("tel:+15551234567") == ""
        assert normalize_url("javascript:alert(1)") == ""

    def test_deduplicate_urls(self) -> None:
        urls = [
            "https://postman.com/about/",
            "https://www.postman.com/about?utm_medium=cpc",
            "https://postman.com/about#leadership",
            "https://postman.com/pricing",
            "mailto:help@postman.com",
        ]
        assert deduplicate_urls(urls) == [
            "https://postman.com/about",
            "https://postman.com/pricing",
        ]

    def test_is_internal_url(self) -> None:
        assert is_internal_url("https://www.vapi.ai/pricing", "vapi.ai") is True
        assert is_internal_url("https://vapi.ai/about", "vapi.ai") is True
        assert is_internal_url("https://github.com/vapi", "vapi.ai") is False
        assert is_internal_url("mailto:team@vapi.ai", "vapi.ai") is False


class TestEmailAndLinkedInExtraction:
    def test_extract_emails_valid_and_filters_noise(self) -> None:
        text = (
            "Reach sales at Sales@AcmeCorp.io or support@acmecorp.io. "
            "Duplicates: sales@acmecorp.io. "
            "Ignore retina image logo@2x.png, placeholder test@example.com, "
            "and error tracker abc@sentry.io."
        )
        assert extract_emails(text) == ["sales@acmecorp.io", "support@acmecorp.io"]

    def test_is_valid_email_rejects_malformed(self) -> None:
        assert is_valid_email("contact@postman.com") is True
        assert is_valid_email("hero@2x.webp") is False
        assert is_valid_email("invalid..dot@postman.com") is False
        assert is_valid_email("user@example.com") is False
        assert is_valid_email("api@payments.example.com") is False
        assert is_valid_email("you@acme.com") is False
        assert is_valid_email("your.email@postman.com") is False

    def test_extract_linkedin_urls_deduplicates(self) -> None:
        urls = [
            "https://www.linkedin.com/company/postman-platform/",
            "https://linkedin.com/company/postman-platform",
            "https://www.linkedin.com/in/jane-doe-123/",
            "https://twitter.com/getpostman",
        ]
        assert extract_linkedin_urls(urls) == [
            "https://www.linkedin.com/company/postman-platform",
            "https://www.linkedin.com/in/jane-doe-123",
        ]


class TestSentenceCounting:
    def test_exact_two_sentences_with_abbreviations_and_domains(self) -> None:
        overview = (
            "Postman.com builds an API platform used by software teams at Acme Inc. to design and test APIs. "
            "It serves developers and enterprises across the U.S. with collaborative workspaces."
        )
        assert count_sentences(overview) == 2

    def test_one_and_three_sentences(self) -> None:
        assert count_sentences("One sentence only.") == 1
        assert count_sentences("First sentence. Second sentence. Third sentence.") == 3


class TestContentExtractorAndCrawlerScoring:
    def test_content_extractor_cleans_boilerplate_and_preserves_footer_contacts(self) -> None:
        html = """
        <html>
          <head>
            <title>Acme Labs - AI Workflows</title>
            <meta name="description" content="Acme Labs automates developer workflows." />
            <script type="application/ld+json">
              {"@context": "https://schema.org", "@type": "Organization", "name": "Acme Labs", "sameAs": ["https://www.linkedin.com/company/acme-labs"]}
            </script>
            <script>console.log("noisy js");</script>
            <style>.hidden { display: none; }</style>
          </head>
          <body>
            <nav><a href="/home">Home</a><a href="/pricing">Pricing</a></nav>
            <div class="cookie-banner">Accept all cookies to continue browsing this website.</div>
            <main>
              <h1>Automate Your API Workflows</h1>
              <p>Acme Labs helps engineering teams build reliable integrations faster.</p>
              <p>Acme Labs helps engineering teams build reliable integrations faster.</p>
              <h2>Who We Serve</h2>
              <ul><li>Backend engineering teams</li><li>Enterprise IT leaders</li></ul>
              <svg><path d="M0 0 L10 10"/></svg>
            </main>
            <footer>
              <a href="mailto:hello@acmelabs.io">Email us</a>
              <p>Copyright 2026 Acme Labs. All rights reserved.</p>
            </footer>
          </body>
        </html>
        """
        page = FetchedPage(
            requested_url="https://acmelabs.io",
            final_url="https://acmelabs.io",
            status_code=200,
            html=html,
            title="Acme Labs - AI Workflows",
        )
        cleaned = extract_page_content(page)
        assert "noisy js" not in cleaned.markdown
        assert "Accept all cookies" not in cleaned.markdown
        assert "Copyright 2026" not in cleaned.markdown
        assert "Automate Your API Workflows" in cleaned.markdown
        # Duplicate paragraph removed.
        assert cleaned.markdown.count("Acme Labs helps engineering teams") == 1
        # Footer email and JSON-LD LinkedIn preserved.
        assert [e.email for e in cleaned.emails] == ["hello@acmelabs.io"]
        assert [l.url for l in cleaned.linkedin_urls] == ["https://www.linkedin.com/company/acme-labs"]

        bundle = build_company_content_bundle("acmelabs.io", [page])
        assert bundle.total_chars > 0
        assert "hello@acmelabs.io" in bundle.combined_markdown

    def test_crawler_url_scoring_prioritizes_company_pages(self) -> None:
        assert _score_candidate_url("https://acme.io/about") > _score_candidate_url("https://acme.io/platform")
        assert _score_candidate_url("https://acme.io/leadership") > 100
        assert _score_candidate_url("https://acme.io/contact") > 100
        assert _score_candidate_url("https://acme.io/blog/2026-announcement") == -1
        assert _score_candidate_url("https://acme.io/assets/logo.png") == -1
        assert _score_candidate_url("https://acme.io/login") == -1

    def test_crawler_diversifies_categories_before_deep_subpages(self) -> None:
        scored = [
            (95, "https://acme.io/product/flows"),
            (95, "https://acme.io/product/monitors"),
            (95, "https://acme.io/product/webhooks"),
            (120, "https://acme.io/pricing"),
            (120, "https://acme.io/about"),
        ]
        ordered = _diversify_candidates(scored)
        assert ordered[:3] == [
            "https://acme.io/about",
            "https://acme.io/pricing",
            "https://acme.io/product/flows",
        ]
