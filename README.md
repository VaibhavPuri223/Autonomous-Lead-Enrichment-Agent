# Autonomous Lead Enrichment Agent

An autonomous Python-based AI agent that visits company websites using headless Chromium (Playwright), politely discovers and scrapes high-value internal pages, converts raw HTML into clean token-optimized Markdown, and extracts strictly grounded, Pydantic-validated company intelligence using the Groq API.

Built as a take-home engineering project for the **AI Engineer Intern** position at **SoftwareBrio**.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Project Architecture](#project-architecture)
- [Folder Structure](#folder-structure)
- [Installation & Setup (Windows PowerShell)](#installation--setup-windows-powershell)
- [Groq API & Environment Configuration](#groq-api--environment-configuration)
- [How to Run](#how-to-run)
- [Browser UI](#browser-ui)
- [Deploy on Render (Free Tier)](#deploy-on-render-free-tier)
- [Output Format](#output-format)
- [Error Handling & Anti-Hallucination Guardrails](#error-handling--anti-hallucination-guardrails)
- [Token Usage Tracking](#token-usage-tracking)
- [Testing](#testing)
- [Future Improvements](#future-improvements)

---

## Project Overview

Given a list of target company domains (defaulting to `postman.com`, `supabase.com`, and `vapi.ai`), the agent runs an end-to-end enrichment pipeline:

1. **Validates, normalizes, and deduplicates** input domains/URLs.
2. **Respects `robots.txt` and site access boundaries** (stops cleanly on CAPTCHA / anti-bot challenges without attempting to bypass them).
3. **Discovers and prioritizes relevant internal pages** (`/about`, `/about-us`, `/company`, `/team`, `/leadership`, `/contact`, `/pricing`, `/product`, `/solutions`).
4. **Extracts high-signal content** (metadata, JSON-LD `Organization`/`Person` schema, `mailto:` emails, LinkedIn links, headings, paragraphs, and lists) while stripping boilerplate (`<script>`, `<style>`, `<svg>`, `<nav>`, footers, cookie banners, ads).
5. **Deduplicates and budgets tokens** before sending compact Markdown to the Groq LLM.
6. **Validates and grounds every LLM response** with Pydantic v2 and cross-checks extracted emails, LinkedIn URLs, and source URLs against real scraped evidence.
7. **Persists structured results** to `output/output.json` along with per-domain status, processing time, and actual token usage metrics.

## Problem Statement

Manual B2B lead research requires visiting multiple pages per company, reading JS-rendered sites, identifying target customers, finding public contact emails and leadership profiles, and recording structured notes—a slow, inconsistent process. Sending raw HTML directly to an LLM is expensive, noisy, and prone to hallucinations. This project solves both problems with a modular, polite scraping pipeline paired with schema-validated, evidence-grounded LLM extraction.

## Key Features

- **Autonomous Playwright Crawler**: Headless Chromium rendering for modern React/Next.js SPAs, redirect handling, asset blocking (images/media/fonts) for speed, and strict per-domain page caps.
- **Polite Crawling**: Checks `robots.txt`, honors `crawl-delay` (bounded), enforces configurable request delays, and never attempts to bypass CAPTCHAs, authentication, or anti-bot protections.
- **Smart HTML-to-Markdown Pipeline**: Harvests JSON-LD structured metadata, `mailto:` links, plain-text emails, and LinkedIn URLs *before* stripping footers/navigation chrome; removes boilerplate and cross-page duplicate paragraphs; enforces per-page and total character budgets.
- **Grounded Groq LLM Extraction**: JSON-mode extraction validated via Pydantic v2, retrying on invalid JSON, schema validation errors (including the exact 2-sentence overview requirement), rate limits, transient errors, and context/token-limit errors.
- **Anti-Hallucination Post-Check**: Drops any LLM-returned email or LinkedIn URL that does not literally appear in the scraped website content (or optional Tavily search results), restricts `source_urls` to crawled URLs, and reconciles `missing_information` and `data_confidence_score` bounds deterministically.
- **Fault Isolation**: One unreachable, blocked, or failing domain never stops the remaining companies from processing.
- **Token Usage & Optional Cost Tracking**: Records real `prompt_tokens`, `completion_tokens`, and `total_tokens` returned by Groq; calculates USD cost estimates *only* for models with verified pricing in `config/settings.py`.
- **Optional Tavily Search Integration**: Disabled by default (`ENABLE_TAVILY_SEARCH=false`). When enabled with `TAVILY_API_KEY`, queries public search results only if personal LinkedIn profiles are absent from the official site.
- **Structured Logging**: Clean console progress messages plus single-line JSON structured events saved to `output/agent.log`.

## Technology Stack

- **Language**: Python 3.11+
- **Browser Automation**: Playwright (Chromium, headless)
- **HTML Parsing & Cleaning**: BeautifulSoup4 (`html.parser`)
- **LLM Provider**: Groq API (`groq` Python SDK, default model `openai/gpt-oss-120b`)
- **Data Validation**: Pydantic v2
- **HTTP Client**: HTTPX (`robots.txt` fetching & optional Tavily Search API)
- **Environment Config**: `python-dotenv`
- **Logging**: Python `logging` (console + JSON lines file handler)
- **Testing**: `pytest`

## Project Architecture

```text
Input Domains
     │
     ▼
Validate, Normalize & Deduplicate (utils/validators.py)
     │
     ▼
Launch Reusable Headless Chromium (scraper/browser.py)
     │
     ▼
Check robots.txt → Open Homepage → Score & Crawl Internal Pages (scraper/crawler.py)
     │
     ▼
Harvest JSON-LD/Contacts → Strip Boilerplate → Dedupe & Optimize Markdown (scraper/content_extractor.py)
     │
     ▼
[Optional] Public Leadership Search via Tavily (agent/llm_extractor.py)
     │
     ▼
Groq Chat Completions (JSON Mode) + Retries (agent/llm_extractor.py, agent/prompts.py)
     │
     ▼
Pydantic v2 Validation + Grounding Guard + Confidence Calibration (agent/schemas.py)
     │
     ▼
Track Real Token Usage & Cost (utils/token_tracker.py)
     │
     ▼
Write output/output.json + Print CLI Summary (main.py)
```

## Folder Structure

```text
Autonomous Lead Enrichment Agent/
├── main.py                      # CLI entry point and pipeline orchestrator
├── web_app.py                   # Local browser UI server
├── Dockerfile                   # Container image with Playwright Chromium
├── render.yaml                  # Render free web service blueprint
├── .dockerignore                # Excludes local secrets and development files
├── web/
│   ├── index.html               # URL input and JSON result view
│   ├── styles.css               # Responsive UI styles
│   └── app.js                   # Browser UI behavior
├── config/
│   ├── __init__.py
│   └── settings.py              # Environment config, crawler rules, verified Groq pricing
├── scraper/
│   ├── __init__.py
│   ├── browser.py               # Reusable Playwright Chromium manager & anti-bot detector
│   ├── crawler.py               # robots.txt-aware prioritized internal page crawler
│   └── content_extractor.py     # BeautifulSoup cleaner, JSON-LD parser, Markdown optimizer
├── agent/
│   ├── __init__.py
│   ├── llm_extractor.py         # Groq client, retries, grounding guard, optional Tavily client
│   ├── prompts.py               # Strict anti-hallucination system & user prompt builders
│   └── schemas.py               # Pydantic v2 schemas for LLM output and final JSON report
├── utils/
│   ├── __init__.py
│   ├── logger.py                # Console & structured JSONL file logger
│   ├── validators.py            # Domain/URL normalization, email/LinkedIn & sentence helpers
│   └── token_tracker.py         # Actual token count & verified pricing cost tracker
├── output/
│   └── output.json              # Generated company intelligence report
├── tests/
│   ├── test_schemas.py          # Pydantic schema, grounding guard, and mocked Groq tests
│   ├── test_validators.py       # Domain, URL, email, sentence, crawler, and cleaner tests
│   └── test_web_app.py          # Web UI URL validation tests
├── .env.example                 # Template environment variables (safe to commit)
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation & Setup (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install Playwright Chromium browser
playwright install chromium

# 4. Create your local environment file
Copy-Item .env.example .env
```

## Groq API & Environment Configuration

Edit `.env` (never commit `.env` to Git) and configure your API key:

```env
GROQ_API_KEY=your_actual_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
GROQ_MAX_RETRIES=3
GROQ_TIMEOUT_SECONDS=60

# Optional external search for public leadership/LinkedIn discovery
ENABLE_TAVILY_SEARCH=false
TAVILY_API_KEY=

# Polite crawling & token budgeting
MAX_PAGES_PER_DOMAIN=8
PAGE_TIMEOUT_MS=25000
REQUEST_DELAY_SECONDS=1.0
MAX_CONTENT_CHARS=18000
MAX_CHARS_PER_PAGE=4000
LOG_LEVEL=INFO
OUTPUT_PATH=output/output.json
LOG_FILE=output/agent.log
```

Supported production Groq models configured with verified pricing in `config/settings.py`:

- `openai/gpt-oss-120b` (default)
- `llama-3.1-8b-instant`
- `openai/gpt-oss-120b`
- `openai/gpt-oss-20b`

If you configure another Groq model ID, extraction still runs normally and `estimated_cost_usd` is reported as `null` (`pricing_available: false`) rather than inventing a cost.

## How to Run

Run against the three default target domains (`postman.com`, `supabase.com`, `vapi.ai`):

```powershell
python main.py
```

Optional CLI overrides:

```powershell
# Custom domains
python main.py --domains postman.com supabase.com vapi.ai

# Enrich a single company
python main.py --domains https://www.example.com/about

# Custom page limit and output path
python main.py --max-pages 6 --output output/custom_output.json

# Enable optional Tavily search (requires TAVILY_API_KEY in .env)
python main.py --enable-search
```

## Browser UI

The browser UI lets you submit one company website at a time and inspect the complete JSON report. It uses the same crawler, settings, and output file as the CLI.

1. Complete the [installation steps](#installation--setup-windows-powershell) and configure `GROQ_API_KEY` in `.env` for live AI extraction. Without the key, the crawler still runs but the LLM-generated fields will not be available.
2. From the project root, start the UI:

```powershell
python web_app.py
```

3. Open `http://127.0.0.1:8000` in your browser.
4. Paste a public company website URL (for example, `https://example.com`) and choose **Enrich website**. A URL path is accepted, but enrichment starts from that site's canonical domain and crawls relevant pages.
5. Review the formatted JSON result. Use **Copy** or **↓ JSON** to copy or download it.

By default, the UI listens only on `127.0.0.1`; when `PORT` is set by a hosting platform, it defaults to listening on `0.0.0.0` and uses that port. The deployment requires a deployment access code. The enrichment report is also written to the configured `OUTPUT_PATH` (default: `output/output.json`).

## Deploy on Render (Free Tier)

This repository includes a Render Blueprint and Dockerfile so the Python app and Playwright Chromium can run together.

1. Push the latest project changes to the GitHub repository.
2. Sign in at [Render](https://dashboard.render.com), choose **New → Blueprint**, and connect `VaibhavPuri223/Autonomous-Lead-Enrichment-Agent`.
3. Review the service and keep the compute plan set to **Free**. The Blueprint asks for `GROQ_API_KEY`; enter it only in Render's environment-variable form, never in the repository.
4. Render generates `WEB_ACCESS_TOKEN` for the deployed service. Copy that value from the service's environment settings and enter it into the UI's **Access code** field when enriching a website. Keep it private.
5. After the first deploy finishes, open the `onrender.com` URL shown by Render and submit a public company website.

Render's free web services sleep after 15 minutes without traffic and can take about a minute to wake. They have an ephemeral filesystem, so downloaded JSON is the durable copy of a result; generated server files can disappear on restart or redeploy. Free-tier usage limits can suspend service/builds. To avoid charges, leave the service on **Free**, don't attach paid resources, and don't add a payment method; check Render's current [free plan limits](https://render.com/docs/free) before deploying. Groq has separate account limits and terms, so check that your API key's usage is also within a no-charge allowance.

## Output Format

Results are saved as formatted JSON in `output/output.json`. Each company entry matches the structured Pydantic schema:

```json
{
  "company_domain": "example.com",
  "company_name": "Example Company",
  "company_overview": "Sentence one describing the product. Sentence two describing who uses it.",
  "target_audience": [
    "Software developers",
    "Engineering teams"
  ],
  "contact_points": [
    {
      "email": "contact@example.com",
      "source_url": "https://example.com/contact"
    }
  ],
  "leadership_team": [
    {
      "name": "Example Person",
      "role": "CEO",
      "linkedin_url": null
    }
  ],
  "data_confidence_score": 0.85,
  "source_urls": [
    "https://example.com/about",
    "https://example.com/contact"
  ],
  "missing_information": [],
  "status": "success",
  "error": null,
  "pages_discovered": 8,
  "pages_scraped": 6,
  "processing_time_seconds": 14.2,
  "token_usage": {
    "model": "openai/gpt-oss-120b",
    "input_tokens": 2800,
    "output_tokens": 260,
    "total_tokens": 3060,
    "llm_calls": 1,
    "estimated_cost_usd": 0.001857,
    "pricing_available": true
  }
}
```

Status values:

- `success`: Extracted company intelligence with all core fields populated and no crawl errors.
- `partial_success`: Useful grounded data was extracted (e.g., company overview/ICP or verified contact emails), while some fields were unavailable or a step partially failed.
- `failed`: Website could not be accessed or extraction failed with no usable grounded output.

## Error Handling & Anti-Hallucination Guardrails

- **Website & Network Errors**: Handles DNS failures, connection refused/reset, SSL errors, redirects, HTTP 403/404/5xx, browser timeouts, and empty rendered content cleanly per page and per domain.
- **Anti-Bot / Access Restrictions**: Detects common CAPTCHA/interstitial markers (e.g., Cloudflare challenge pages) and stops politely without attempting to bypass protections.
- **LLM API Failures**: Retries transient failures, HTTP 429 rate limits, invalid JSON, and Pydantic validation failures up to `GROQ_MAX_RETRIES`. Automatically trims website context and retries on token/context-limit errors.
- **Grounding Verification**: After Pydantic validation, every extracted email and LinkedIn URL is cross-checked against actual scraped text/HTML (and optional Tavily results). Unverified values are removed rather than reported.
- **Missing `GROQ_API_KEY`**: Logs a clear warning, executes crawling/cleaning honestly, preserves directly discovered public contact emails, records the missing API key error, and never fabricates LLM summaries.

## Token Usage Tracking

`utils/token_tracker.py` reads the actual `usage` object returned by each Groq API call (`prompt_tokens`, `completion_tokens`, `total_tokens`), aggregates counts per domain and globally, and saves them inside `output/output.json`. Estimated USD costs use only verified rates in `config/settings.py` and remain `null` whenever pricing for a model is unavailable.

## Testing

Run the unit test suite (including mock-based Groq extraction tests):

```powershell
pytest -v
```

Covered areas:

- Domain validation & deduplication (URLs, `www.`, invalid inputs, IPs, localhost)
- URL normalization, internal-link checks, and duplicate removal (`utm_*`, fragments, trailing slashes)
- Email extraction & false-positive filtering (retina assets, placeholder domains)
- LinkedIn URL extraction & deduplication
- Exact 2-sentence overview validation (handling abbreviations and domain names)
- Pydantic schema validation and confidence score bounds (`0.0` to `1.0`)
- HTML boilerplate stripping, footer contact preservation, JSON-LD harvesting, and crawler URL scoring
- Mocked Groq extractor retries, anti-hallucination grounding guard, token tracking, and missing-key fallback

## Future Improvements

- Async/concurrent Playwright page crawling with bounded concurrency per domain.
- Optional SQLite or DuckDB caching layer to avoid re-scraping recently processed domains.
- Sitemap (`/sitemap.xml`) discovery fallback for JS-heavy navigation menus.
- Structured JSON Schema (`response_format={"type": "json_schema"}`) toggle for models that support strict constrained decoding.
- CSV / CRM webhook export (e.g., HubSpot or Salesforce) alongside JSON output.
