"""CLI entry point orchestrating the Autonomous Lead Enrichment Agent pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from agent.llm_extractor import ExtractionError, GroqLeadExtractor
from agent.schemas import (
    CompanyResult,
    ContactPoint,
    OutputReport,
    RunSummary,
    TokenUsageSchema,
)
from config.settings import DEFAULT_TARGET_DOMAINS, Settings
from scraper.browser import BrowserManager
from scraper.content_extractor import CompanyContentBundle, build_company_content_bundle
from scraper.crawler import CompanyCrawler
from utils.logger import log_event, setup_logger
from utils.token_tracker import TokenTracker
from utils.validators import deduplicate_domains


def _determine_status(
    has_missing_fields: bool,
    crawl_errors: list[str],
    confidence: float,
) -> str:
    """Classify a completed extraction as ``success`` or ``partial_success``."""
    if not has_missing_fields and not crawl_errors and confidence >= 0.7:
        return "success"
    if confidence >= 0.6 and not has_missing_fields:
        return "success"
    return "partial_success"


def _build_token_schema(token_tracker: TokenTracker, domain: str) -> TokenUsageSchema | None:
    rec = token_tracker.get_domain_usage(domain)
    if rec is None:
        return None
    return TokenUsageSchema(**rec.to_dict())


def _process_single_domain(
    domain: str,
    crawler: CompanyCrawler,
    extractor: GroqLeadExtractor,
    token_tracker: TokenTracker,
    settings: Settings,
    logger: logging.Logger,
) -> CompanyResult:
    """Execute the full crawl -> clean -> extract -> validate pipeline for one company domain."""
    started = time.perf_counter()

    log_event(logger, logging.INFO, f"Opening homepage for {domain}...", event="company_start", domain=domain)
    crawl_result = crawler.crawl_domain(domain)

    if not crawl_result.pages:
        elapsed = round(time.perf_counter() - started, 2)
        error_msg = "; ".join(crawl_result.errors) or f"Could not access any pages on {domain}."
        log_event(
            logger,
            logging.ERROR,
            f"Failed to scrape {domain}: {error_msg}",
            event="company_failed",
            domain=domain,
            processing_time_seconds=elapsed,
            status="failed",
        )
        return CompanyResult(
            company_domain=domain,
            status="failed",
            error=error_msg,
            pages_discovered=len(crawl_result.discovered_urls),
            pages_scraped=0,
            processing_time_seconds=elapsed,
            missing_information=[
                "company_name",
                "company_overview",
                "target_audience",
                "contact_points",
                "leadership_team",
            ],
            token_usage=_build_token_schema(token_tracker, domain),
        )

    log_event(
        logger,
        logging.INFO,
        "Extracting and cleaning website content...",
        event="content_extraction_start",
        domain=domain,
        pages_scraped=len(crawl_result.pages),
    )
    bundle: CompanyContentBundle = build_company_content_bundle(
        domain=domain,
        pages=crawl_result.pages,
        max_chars_per_page=settings.max_chars_per_page,
        max_total_chars=settings.max_content_chars,
    )

    if not bundle.combined_markdown.strip():
        elapsed = round(time.perf_counter() - started, 2)
        error_msg = f"Scraped pages on {domain} yielded empty text content after boilerplate removal."
        log_event(
            logger,
            logging.ERROR,
            error_msg,
            event="company_failed",
            domain=domain,
            processing_time_seconds=elapsed,
            status="failed",
        )
        return CompanyResult(
            company_domain=domain,
            status="failed",
            error=error_msg,
            source_urls=bundle.source_urls,
            pages_discovered=len(crawl_result.discovered_urls),
            pages_scraped=len(crawl_result.pages),
            processing_time_seconds=elapsed,
            missing_information=[
                "company_name",
                "company_overview",
                "target_audience",
                "contact_points",
                "leadership_team",
            ],
            token_usage=_build_token_schema(token_tracker, domain),
        )

    # Preserve directly discovered public contacts even if the LLM step fails.
    direct_contacts = [
        ContactPoint(email=item.email, source_url=item.source_url)
        for item in bundle.emails
    ]

    if not extractor.is_ready:
        elapsed = round(time.perf_counter() - started, 2)
        fallback_missing = [
            "company_name",
            "company_overview",
            "target_audience",
            "leadership_team",
        ]
        if not direct_contacts:
            fallback_missing.append("contact_points")
        fallback_status = "partial_success" if direct_contacts else "failed"
        error_msg = "GROQ_API_KEY is not configured. Copy .env.example to .env and set a valid GROQ_API_KEY."
        log_event(
            logger,
            logging.WARNING,
            f"Skipping LLM extraction for {domain}: {error_msg}",
            event="llm_skipped_no_key",
            domain=domain,
            status=fallback_status,
            processing_time_seconds=elapsed,
        )
        return CompanyResult(
            company_domain=domain,
            contact_points=direct_contacts,
            data_confidence_score=0.2 if direct_contacts else 0.0,
            source_urls=bundle.source_urls,
            missing_information=fallback_missing,
            status=fallback_status,  # type: ignore[arg-type]
            error=error_msg,
            pages_discovered=len(crawl_result.discovered_urls),
            pages_scraped=len(crawl_result.pages),
            processing_time_seconds=elapsed,
            token_usage=_build_token_schema(token_tracker, domain),
        )

    log_event(
        logger,
        logging.INFO,
        f"Sending {bundle.total_chars} optimized chars to Groq LLM ({settings.groq_model})...",
        event="llm_extraction_start",
        domain=domain,
        model=settings.groq_model,
        content_chars=bundle.total_chars,
    )

    try:
        intel = extractor.extract(bundle)
        elapsed = round(time.perf_counter() - started, 2)
        status = _determine_status(
            has_missing_fields=bool(intel.missing_information),
            crawl_errors=crawl_result.errors,
            confidence=intel.data_confidence_score,
        )
        label = "SUCCESS" if status == "success" else "PARTIAL"
        print(f"[{label}] Company intelligence extracted for {domain} (confidence: {intel.data_confidence_score:.2f}).", flush=True)
        log_event(
            logger,
            logging.INFO,
            f"Completed {domain} with status={status} in {elapsed:.2f}s",
            event="company_complete",
            domain=domain,
            status=status,
            confidence=intel.data_confidence_score,
            processing_time_seconds=elapsed,
        )
        return CompanyResult(
            company_domain=intel.company_domain,
            company_name=intel.company_name,
            company_overview=intel.company_overview,
            target_audience=intel.target_audience,
            contact_points=intel.contact_points,
            leadership_team=intel.leadership_team,
            data_confidence_score=intel.data_confidence_score,
            source_urls=intel.source_urls,
            missing_information=intel.missing_information,
            status=status,  # type: ignore[arg-type]
            error=None,
            pages_discovered=len(crawl_result.discovered_urls),
            pages_scraped=len(crawl_result.pages),
            processing_time_seconds=elapsed,
            token_usage=_build_token_schema(token_tracker, domain),
        )

    except ExtractionError as exc:
        elapsed = round(time.perf_counter() - started, 2)
        # Report partial_success only if genuine scraped contact points exist, else failed.
        fallback_missing = [
            "company_name",
            "company_overview",
            "target_audience",
            "leadership_team",
        ]
        if not direct_contacts:
            fallback_missing.append("contact_points")

        fallback_status = "partial_success" if direct_contacts else "failed"
        log_event(
            logger,
            logging.ERROR,
            f"LLM extraction failed for {domain}: {exc}",
            event="company_llm_failed",
            domain=domain,
            status=fallback_status,
            processing_time_seconds=elapsed,
        )
        return CompanyResult(
            company_domain=domain,
            contact_points=direct_contacts,
            data_confidence_score=0.2 if direct_contacts else 0.0,
            source_urls=bundle.source_urls,
            missing_information=fallback_missing,
            status=fallback_status,  # type: ignore[arg-type]
            error=str(exc),
            pages_discovered=len(crawl_result.discovered_urls),
            pages_scraped=len(crawl_result.pages),
            processing_time_seconds=elapsed,
            token_usage=_build_token_schema(token_tracker, domain),
        )


def run_pipeline(
    raw_domains: Sequence[str],
    settings: Settings,
    output_path: Path | None = None,
) -> OutputReport:
    """Run the full autonomous lead enrichment pipeline and persist JSON output."""
    logger = setup_logger(level=settings.log_level, log_file=settings.log_file)
    token_tracker = TokenTracker()
    target_output = output_path or settings.output_path

    valid_domains, invalid_entries = deduplicate_domains(raw_domains)
    for invalid in invalid_entries:
        log_event(
            logger,
            logging.WARNING,
            f"Skipping invalid domain input: {invalid['input']!r} ({invalid['reason']})",
            event="invalid_domain_skipped",
            input=invalid["input"],
        )

    if not settings.is_groq_configured:
        log_event(
            logger,
            logging.WARNING,
            "GROQ_API_KEY is missing or set to placeholder. Crawling & cleaning will run, "
            "and LLM extraction errors will be recorded without fabricating data.",
            event="groq_key_missing",
        )

    results: list[CompanyResult] = []
    extractor = GroqLeadExtractor(settings=settings, token_tracker=token_tracker, logger=logger)

    if valid_domains:
        with BrowserManager(
            user_agent=settings.user_agent,
            timeout_ms=settings.page_timeout_ms,
            logger=logger,
        ) as browser:
            crawler = CompanyCrawler(browser=browser, settings=settings, logger=logger)
            total = len(valid_domains)
            for idx, domain in enumerate(valid_domains, start=1):
                print(f"\n[{idx}/{total}] Processing: {domain}", flush=True)
                try:
                    result = _process_single_domain(
                        domain=domain,
                        crawler=crawler,
                        extractor=extractor,
                        token_tracker=token_tracker,
                        settings=settings,
                        logger=logger,
                    )
                except Exception as exc:  # noqa: BLE001 - guarantee remaining domains continue
                    log_event(
                        logger,
                        logging.ERROR,
                        f"Unexpected pipeline error on {domain}: {exc}",
                        event="company_unexpected_error",
                        domain=domain,
                    )
                    result = CompanyResult(
                        company_domain=domain,
                        status="failed",
                        error=f"Unexpected error: {exc}",
                        missing_information=[
                            "company_name",
                            "company_overview",
                            "target_audience",
                            "contact_points",
                            "leadership_team",
                        ],
                        token_usage=_build_token_schema(token_tracker, domain),
                    )
                results.append(result)

    success_count = sum(1 for r in results if r.status == "success")
    partial_count = sum(1 for r in results if r.status == "partial_success")
    failed_count = sum(1 for r in results if r.status == "failed")
    total_tokens = token_tracker.get_total_usage()

    report = OutputReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        model_configured=settings.groq_model if settings.is_groq_configured else None,
        tavily_search_enabled=settings.is_tavily_configured,
        total_companies=len(results),
        summary=RunSummary(
            success=success_count,
            partial_success=partial_count,
            failed=failed_count,
            invalid_inputs_skipped=len(invalid_entries),
            total_token_usage=TokenUsageSchema(**total_tokens.to_dict()),
        ),
        invalid_inputs=invalid_entries,
        results=results,
    )

    target_output.parent.mkdir(parents=True, exist_ok=True)
    target_output.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 50)
    print(f"Total Companies: {len(results)}")
    print(f"Successful: {success_count}")
    print(f"Partial Success: {partial_count}")
    print(f"Failed: {failed_count}")
    if total_tokens.total_tokens > 0:
        cost_text = (
            f"${total_tokens.estimated_cost_usd:.6f}"
            if total_tokens.estimated_cost_usd is not None
            else "unavailable (model pricing not configured)"
        )
        print(
            f"Total Tokens: {total_tokens.total_tokens} "
            f"(in: {total_tokens.input_tokens}, out: {total_tokens.output_tokens}) | Estimated Cost: {cost_text}"
        )
    print(f"Output saved to: {target_output}")
    print("=" * 50)

    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse optional CLI arguments while keeping zero-argument execution seamless."""
    parser = argparse.ArgumentParser(
        description="Autonomous Lead Enrichment Agent - extract structured company intelligence from websites.",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=list(DEFAULT_TARGET_DOMAINS),
        help="One or more company domains or URLs (default: postman.com supabase.com vapi.ai).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom output JSON path (default: output/output.json).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Override maximum pages crawled per domain.",
    )
    parser.add_argument(
        "--enable-search",
        action="store_true",
        help="Enable optional Tavily public search when TAVILY_API_KEY is configured.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Application entry point."""
    args = parse_args(argv)
    base_settings = Settings()

    if args.max_pages is not None and args.max_pages >= 1 or args.enable_search:
        settings = Settings(
            groq_api_key=base_settings.groq_api_key,
            groq_model=base_settings.groq_model,
            groq_max_retries=base_settings.groq_max_retries,
            groq_timeout_seconds=base_settings.groq_timeout_seconds,
            enable_tavily_search=bool(args.enable_search or base_settings.enable_tavily_search),
            tavily_api_key=base_settings.tavily_api_key,
            max_pages_per_domain=(
                int(args.max_pages)
                if args.max_pages is not None and args.max_pages >= 1
                else base_settings.max_pages_per_domain
            ),
            page_timeout_ms=base_settings.page_timeout_ms,
            request_delay_seconds=base_settings.request_delay_seconds,
            max_content_chars=base_settings.max_content_chars,
            max_chars_per_page=base_settings.max_chars_per_page,
            user_agent=base_settings.user_agent,
            log_level=base_settings.log_level,
            output_path=base_settings.output_path,
            log_file=base_settings.log_file,
        )
    else:
        settings = base_settings

    run_pipeline(raw_domains=args.domains, settings=settings, output_path=args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
