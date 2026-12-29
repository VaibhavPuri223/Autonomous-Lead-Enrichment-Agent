"""Pydantic schemas validating both LLM output and final JSON report entries."""

from __future__ import annotations

from typing import Literal, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

from utils.validators import (
    count_sentences,
    deduplicate_urls,
    is_valid_email,
    normalize_url,
    validate_and_normalize_domain,
)

ExtractionStatus = Literal["success", "partial_success", "failed"]


class ContactPoint(BaseModel):
    """Publicly discoverable business contact email paired with its supporting URL."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    email: str = Field(..., description="Public business email address.")
    source_url: str = Field(..., description="URL where the email was found.")

    @field_validator("email")
    @classmethod
    def validate_email_address(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not is_valid_email(cleaned):
            raise ValueError(f"Invalid or disallowed email address: {value!r}")
        return cleaned

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        norm = normalize_url(value)
        if not norm:
            raise ValueError(f"Invalid contact source URL: {value!r}")
        return norm


class LeadershipMember(BaseModel):
    """Publicly discoverable executive, founder, or leadership team member."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    name: str = Field(..., min_length=2, description="Full name of the leadership member.")
    role: str = Field(..., min_length=2, description="Job title or role.")
    linkedin_url: Optional[str] = Field(
        default=None,
        description="Public LinkedIn profile URL if explicitly discoverable; otherwise null.",
    )

    @field_validator("linkedin_url")
    @classmethod
    def validate_linkedin_url(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        norm = normalize_url(value)
        if not norm:
            raise ValueError(f"Invalid LinkedIn URL: {value!r}")
        host = (urlparse(norm).hostname or "").lower()
        if "linkedin.com" not in host:
            raise ValueError(f"URL is not a LinkedIn URL: {value!r}")
        return norm


class TokenUsageSchema(BaseModel):
    """Actual LLM token usage metrics recorded for a domain or the complete run."""

    model_config = ConfigDict(extra="ignore")

    model: Optional[str] = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    llm_calls: int = Field(default=0, ge=0)
    estimated_cost_usd: Optional[float] = Field(default=None, ge=0.0)
    pricing_available: bool = False


class CompanyIntelligenceLLM(BaseModel):
    """Strict structured intelligence schema validated on every Groq LLM response."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    company_domain: str = Field(..., description="Normalized canonical company domain.")
    company_name: str = Field(..., min_length=1, description="Official company name.")
    company_overview: str = Field(
        ...,
        min_length=10,
        description="Exactly two concise factual sentences describing the company.",
    )
    target_audience: list[str] = Field(
        default_factory=list,
        description="Primary target customers / Ideal Customer Profile (ICP).",
    )
    contact_points: list[ContactPoint] = Field(
        default_factory=list,
        description="Public business email addresses with supporting URLs.",
    )
    leadership_team: list[LeadershipMember] = Field(
        default_factory=list,
        description="Publicly stated leadership or founding team members.",
    )
    data_confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0 reflecting evidence quality and completeness.",
    )
    source_urls: list[str] = Field(
        default_factory=list,
        description="Supporting URLs used to derive the extracted fields.",
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Explicit list of schema fields that could not be found.",
    )

    @field_validator("company_domain")
    @classmethod
    def normalize_domain(cls, value: str) -> str:
        norm = validate_and_normalize_domain(value)
        if not norm:
            raise ValueError(f"Invalid company_domain: {value!r}")
        return norm

    @field_validator("company_overview")
    @classmethod
    def validate_overview_two_sentences(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        sentence_count = count_sentences(cleaned)
        if sentence_count != 2:
            raise ValueError(
                f"company_overview must contain exactly 2 concise sentences, got {sentence_count}."
            )
        return cleaned

    @field_validator("target_audience")
    @classmethod
    def clean_target_audience(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in values:
            txt = " ".join(str(item).split()).strip()
            if not txt:
                continue
            key = txt.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(txt)
        return cleaned

    @field_validator("data_confidence_score")
    @classmethod
    def round_confidence(cls, value: float) -> float:
        return round(float(value), 2)

    @field_validator("source_urls")
    @classmethod
    def clean_source_urls(cls, values: list[str]) -> list[str]:
        return deduplicate_urls(values)

    @field_validator("missing_information")
    @classmethod
    def clean_missing_info(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in values:
            txt = " ".join(str(item).split()).strip()
            if txt and txt.lower() not in seen:
                seen.add(txt.lower())
                cleaned.append(txt)
        return cleaned


class CompanyResult(BaseModel):
    """Final serialized output entry for a single processed company domain."""

    model_config = ConfigDict(extra="ignore")

    company_domain: str
    company_name: Optional[str] = None
    company_overview: Optional[str] = None
    target_audience: list[str] = Field(default_factory=list)
    contact_points: list[ContactPoint] = Field(default_factory=list)
    leadership_team: list[LeadershipMember] = Field(default_factory=list)
    data_confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    source_urls: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)

    status: ExtractionStatus
    error: Optional[str] = None
    pages_discovered: int = Field(default=0, ge=0)
    pages_scraped: int = Field(default=0, ge=0)
    processing_time_seconds: float = Field(default=0.0, ge=0.0)
    token_usage: Optional[TokenUsageSchema] = None


class RunSummary(BaseModel):
    """Aggregate execution statistics for the full pipeline run."""

    model_config = ConfigDict(extra="ignore")

    success: int = Field(default=0, ge=0)
    partial_success: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    invalid_inputs_skipped: int = Field(default=0, ge=0)
    total_token_usage: TokenUsageSchema = Field(default_factory=TokenUsageSchema)


class OutputReport(BaseModel):
    """Top-level structure persisted to output/output.json."""

    model_config = ConfigDict(extra="ignore")

    generated_at: str
    model_configured: Optional[str] = None
    tavily_search_enabled: bool = False
    total_companies: int = Field(default=0, ge=0)
    summary: RunSummary
    invalid_inputs: list[dict[str, str]] = Field(default_factory=list)
    results: list[CompanyResult] = Field(default_factory=list)
