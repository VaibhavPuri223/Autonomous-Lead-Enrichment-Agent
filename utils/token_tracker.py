"""Token usage and optional API cost tracking utility.

Never invents token counts or API costs: only records actual values returned
by the LLM provider and only computes USD estimates when verified pricing
exists for the active model.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import GROQ_MODEL_PRICING_PER_1M


@dataclass
class TokenUsageRecord:
    """Accumulated token usage metrics for a single domain or an entire run."""

    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    estimated_cost_usd: float | None = None
    pricing_available: bool = False

    def add(self, model: str, input_tokens: int, output_tokens: int, total_tokens: int | None = None) -> None:
        """Record actual token counts returned by one LLM API call."""
        self.model = model
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        computed_total = max(0, int(total_tokens)) if total_tokens is not None else (
            max(0, int(input_tokens)) + max(0, int(output_tokens))
        )
        self.total_tokens += computed_total
        self.llm_calls += 1

        pricing = GROQ_MODEL_PRICING_PER_1M.get(model)
        if pricing is not None:
            call_cost = (
                (max(0, int(input_tokens)) / 1_000_000.0) * pricing["input"]
                + (max(0, int(output_tokens)) / 1_000_000.0) * pricing["output"]
            )
            self.estimated_cost_usd = round((self.estimated_cost_usd or 0.0) + call_cost, 6)
            self.pricing_available = True
        else:
            self.estimated_cost_usd = None
            self.pricing_available = False

    def to_dict(self) -> dict[str, int | float | str | bool | None]:
        """Serialize token usage to a JSON-compatible dictionary."""
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "estimated_cost_usd": self.estimated_cost_usd,
            "pricing_available": self.pricing_available,
        }


class TokenTracker:
    """Tracks token consumption per domain and aggregated across the full run."""

    def __init__(self) -> None:
        self._by_domain: dict[str, TokenUsageRecord] = {}
        self._total = TokenUsageRecord()

    def record(
        self,
        domain: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int | None = None,
    ) -> None:
        """Add usage from a completed LLM call for the given domain."""
        domain_rec = self._by_domain.setdefault(domain, TokenUsageRecord(model=model))
        domain_rec.add(model, input_tokens, output_tokens, total_tokens)

        self._total.add(model, input_tokens, output_tokens, total_tokens)

    def get_domain_usage(self, domain: str) -> TokenUsageRecord | None:
        """Return token usage recorded for a specific domain, if any LLM call occurred."""
        return self._by_domain.get(domain)

    def get_total_usage(self) -> TokenUsageRecord:
        """Return aggregated token usage across all processed domains."""
        return self._total

    def get_all_domain_usage(self) -> dict[str, dict[str, int | float | str | bool | None]]:
        """Return serialized per-domain token usage dictionary."""
        return {domain: rec.to_dict() for domain, rec in self._by_domain.items()}
