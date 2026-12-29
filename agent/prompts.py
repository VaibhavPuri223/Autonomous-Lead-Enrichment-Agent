"""Prompt templates for grounded, hallucination-resistant company intelligence extraction."""

from __future__ import annotations

from typing import Sequence

SYSTEM_PROMPT = """You are a senior B2B company intelligence analyst extracting strictly factual lead enrichment data from website content.

CRITICAL GROUNDING RULES:
1. Extract ONLY facts explicitly supported by the provided website content (and optional clearly labeled External Search Results, if provided).
2. NEVER invent, guess, or assume company information, product claims, emails, names, job titles, or LinkedIn URLs.
3. NEVER fabricate generic email addresses (such as info@, sales@, contact@, or support@) unless that exact email string appears in the provided source text or discovered emails list.
4. For `leadership_team`, include ONLY real individuals whose full name and role/title are explicitly stated in the provided content. Set `linkedin_url` to `null` unless the exact LinkedIn URL appears verbatim in the provided sources.
5. `company_overview` MUST contain EXACTLY TWO concise, factual sentences ending with periods. Do not use fewer or more than two sentences.
6. Every `contact_points[i].source_url` and every URL in `source_urls` MUST come strictly from the provided list of allowed source URLs.
7. If a field cannot be supported by the evidence, return `[]` for arrays or `null` for nullable fields, and list the missing field name inside `missing_information` (e.g. `"contact_points"`, `"leadership_team"`, `"target_audience"`).
8. `data_confidence_score` must be a float between 0.0 and 1.0 reflecting BOTH factual evidence quality and field completeness:
   - 0.85–1.00: Clear overview, ICP, verified contact point(s), AND verified leadership team.
   - 0.60–0.84: Strong overview and ICP with partial contacts or missing leadership (or vice versa).
   - 0.35–0.59: Basic overview only with multiple missing fields.
   - 0.00–0.34: Very sparse or ambiguous evidence.
9. Return ONLY a single valid JSON object matching the exact schema below—no Markdown fences, no commentary, no extra keys.

REQUIRED JSON SCHEMA:
{
  "company_domain": "string (exact normalized domain)",
  "company_name": "string (official company name)",
  "company_overview": "Sentence one. Sentence two.",
  "target_audience": ["string", "..."],
  "contact_points": [
    {
      "email": "exact_email@domain.com",
      "source_url": "https://allowed-source-url"
    }
  ],
  "leadership_team": [
    {
      "name": "Full Name",
      "role": "Job Title",
      "linkedin_url": null
    }
  ],
  "data_confidence_score": 0.0,
  "source_urls": ["https://allowed-source-url"],
  "missing_information": ["field_name_if_missing"]
}"""


def build_extraction_prompt(
    domain: str,
    website_markdown: str,
    allowed_source_urls: Sequence[str],
    external_search_context: str = "",
    validation_feedback: str = "",
) -> str:
    """Construct the user prompt containing cleaned website content and strict grounding instructions."""
    allowed_list = "\n".join(f"- {url}" for url in allowed_source_urls) if allowed_source_urls else "- (none)"

    parts = [
        f"TARGET COMPANY DOMAIN: {domain}",
        "",
        "ALLOWED SOURCE URLS (use ONLY URLs from this list):",
        allowed_list,
        "",
        "CLEANED OFFICIAL WEBSITE CONTENT:",
        website_markdown.strip() if website_markdown.strip() else "(No text content extracted)",
    ]

    if external_search_context.strip():
        parts.extend(
            [
                "",
                "EXTERNAL PUBLIC SEARCH RESULTS (use only for verifiable leadership/LinkedIn details and cite their URLs from the allowed list above):",
                external_search_context.strip(),
            ]
        )

    if validation_feedback.strip():
        parts.extend(
            [
                "",
                "PREVIOUS RESPONSE VALIDATION ERROR — FIX THIS EXACTLY:",
                validation_feedback.strip(),
            ]
        )

    parts.extend(
        [
            "",
            "Extract the structured JSON strictly following the schema and rules in the system prompt.",
        ]
    )

    return "\n".join(parts)
