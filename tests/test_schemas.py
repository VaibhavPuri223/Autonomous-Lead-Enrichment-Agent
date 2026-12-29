"""Unit tests for Pydantic schemas, confidence bounds, and mock-based LLM extraction."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agent.llm_extractor import ExtractionError, GroqLeadExtractor
from agent.schemas import (
    CompanyIntelligenceLLM,
    CompanyResult,
    ContactPoint,
    LeadershipMember,
)
from config.settings import Settings
from scraper.content_extractor import CompanyContentBundle, DiscoveredEmail, DiscoveredLinkedIn
from utils.token_tracker import TokenTracker


def _valid_llm_payload() -> dict:
    return {
        "company_domain": "https://www.acmelabs.io/",
        "company_name": "Acme Labs",
        "company_overview": (
            "Acme Labs builds developer infrastructure for automated API testing and monitoring. "
            "Engineering teams use the platform to catch regressions before production releases."
        ),
        "target_audience": ["Software developers", "Platform engineering teams"],
        "contact_points": [
            {"email": "CONTACT@acmelabs.io", "source_url": "https://acmelabs.io/contact/"}
        ],
        "leadership_team": [
            {
                "name": "Ada Lovelace",
                "role": "Chief Executive Officer",
                "linkedin_url": "https://www.linkedin.com/in/ada-lovelace/",
            }
        ],
        "data_confidence_score": 0.876,
        "source_urls": [
            "https://acmelabs.io/about/",
            "https://www.acmelabs.io/about?utm_source=test",
        ],
        "missing_information": [],
    }


class TestPydanticSchemas:
    def test_valid_company_intelligence_normalizes_fields(self) -> None:
        model = CompanyIntelligenceLLM.model_validate(_valid_llm_payload())
        assert model.company_domain == "acmelabs.io"
        assert model.contact_points[0].email == "contact@acmelabs.io"
        assert model.contact_points[0].source_url == "https://acmelabs.io/contact"
        assert model.leadership_team[0].linkedin_url == "https://www.linkedin.com/in/ada-lovelace"
        assert model.data_confidence_score == 0.88
        assert model.source_urls == ["https://acmelabs.io/about"]

    @pytest.mark.parametrize("bad_score", [-0.01, -1.0, 1.01, 2.5])
    def test_confidence_score_bounds_enforced(self, bad_score: float) -> None:
        payload = _valid_llm_payload()
        payload["data_confidence_score"] = bad_score
        with pytest.raises(ValidationError):
            CompanyIntelligenceLLM.model_validate(payload)

    def test_overview_requires_exactly_two_sentences(self) -> None:
        one_sentence = _valid_llm_payload()
        one_sentence["company_overview"] = "Acme Labs only provides one sentence here."
        with pytest.raises(ValidationError):
            CompanyIntelligenceLLM.model_validate(one_sentence)

        three_sentences = _valid_llm_payload()
        three_sentences["company_overview"] = "One sentence. Two sentences. Three sentences."
        with pytest.raises(ValidationError):
            CompanyIntelligenceLLM.model_validate(three_sentences)

    def test_contact_point_rejects_invalid_email_and_url(self) -> None:
        with pytest.raises(ValidationError):
            ContactPoint(email="not-an-email", source_url="https://acmelabs.io/contact")
        with pytest.raises(ValidationError):
            ContactPoint(email="sales@acmelabs.io", source_url="mailto:sales@acmelabs.io")

    def test_leadership_rejects_non_linkedin_url(self) -> None:
        with pytest.raises(ValidationError):
            LeadershipMember(name="Ada Lovelace", role="CEO", linkedin_url="https://twitter.com/ada")
        member = LeadershipMember(name="Ada Lovelace", role="CEO", linkedin_url=None)
        assert member.linkedin_url is None

    def test_failed_company_result_allows_null_overview(self) -> None:
        result = CompanyResult(
            company_domain="unreachable.invalid",
            status="failed",
            error="DNS resolution failed",
            data_confidence_score=0.0,
        )
        assert result.status == "failed"
        assert result.company_overview is None


class _FakeCompletions:
    """Mock Groq chat.completions endpoint for deterministic unit tests."""

    def __init__(self, responses: list[str], prompt_tokens: int = 120, completion_tokens: int = 80) -> None:
        self._responses = list(responses)
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self.call_count = 0

    def create(self, **kwargs):  # noqa: ANN003, ANN201
        idx = min(self.call_count, len(self._responses) - 1)
        self.call_count += 1
        content = self._responses[idx]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
                total_tokens=self._prompt_tokens + self._completion_tokens,
            ),
        )


class _FakeGroqClient:
    def __init__(self, responses: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


class TestMockedGroqExtractor:
    def _sample_bundle(self) -> CompanyContentBundle:
        return CompanyContentBundle(
            domain="acmelabs.io",
            combined_markdown=(
                "### Page: https://acmelabs.io/about\n"
                "Acme Labs builds developer infrastructure for API testing. "
                "Ada Lovelace is CEO. Contact us at hello@acmelabs.io."
            ),
            source_urls=["https://acmelabs.io/about", "https://acmelabs.io/contact"],
            emails=[DiscoveredEmail(email="hello@acmelabs.io", source_url="https://acmelabs.io/contact")],
            linkedin_urls=[
                DiscoveredLinkedIn(
                    url="https://www.linkedin.com/in/ada-lovelace",
                    source_url="https://acmelabs.io/about",
                    anchor_text="Ada Lovelace",
                )
            ],
            total_chars=180,
        )

    def test_retries_on_invalid_json_and_tracks_tokens(self) -> None:
        fake_client = _FakeGroqClient(
            responses=[
                "not valid json at all",
                json.dumps(_valid_llm_payload()),
            ]
        )
        tracker = TokenTracker()
        settings = Settings(groq_api_key="test-mock-key", groq_model="llama-3.3-70b-versatile", groq_max_retries=2)
        extractor = GroqLeadExtractor(
            settings=settings,
            token_tracker=tracker,
            logger=logging.getLogger("test_logger"),
            client=fake_client,  # type: ignore[arg-type]
        )
        extracted = extractor.extract(self._sample_bundle())

        assert fake_client.chat.completions.call_count == 2
        # Hallucinated LLM contact ("contact@acmelabs.io") stripped; discovered real email backfilled.
        assert [c.email for c in extracted.contact_points] == ["hello@acmelabs.io"]
        assert extracted.leadership_team[0].linkedin_url == "https://www.linkedin.com/in/ada-lovelace"

        usage = tracker.get_domain_usage("acmelabs.io")
        assert usage is not None
        assert usage.llm_calls == 2
        assert usage.input_tokens == 240
        assert usage.output_tokens == 160
        assert usage.total_tokens == 400
        assert usage.pricing_available is True
        assert usage.estimated_cost_usd is not None

    def test_grounding_strips_unverified_linkedin_url(self) -> None:
        payload = _valid_llm_payload()
        payload["leadership_team"][0]["linkedin_url"] = "https://www.linkedin.com/in/guessed-url"
        fake_client = _FakeGroqClient(responses=[json.dumps(payload)])
        tracker = TokenTracker()
        settings = Settings(groq_api_key="test-mock-key", groq_model="unknown-custom-model", groq_max_retries=1)
        extractor = GroqLeadExtractor(
            settings=settings,
            token_tracker=tracker,
            logger=logging.getLogger("test_logger"),
            client=fake_client,  # type: ignore[arg-type]
        )
        extracted = extractor.extract(self._sample_bundle())
        assert extracted.leadership_team[0].linkedin_url is None

        # Unknown model must never invent a cost estimate.
        usage = tracker.get_domain_usage("acmelabs.io")
        assert usage is not None
        assert usage.pricing_available is False
        assert usage.estimated_cost_usd is None

    def test_missing_api_key_raises_clean_extraction_error(self) -> None:
        settings = Settings(groq_api_key=None)
        extractor = GroqLeadExtractor(
            settings=settings,
            token_tracker=TokenTracker(),
            logger=logging.getLogger("test_logger"),
            client=None,
        )
        with pytest.raises(ExtractionError, match="GROQ_API_KEY"):
            extractor.extract(self._sample_bundle())
