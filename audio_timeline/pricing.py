"""Token and cost estimation for Gemini audio analysis.

All prices are USD per 1,000,000 tokens for the paid tier, verified against
Google's Gemini API pricing (2026). Audio input is billed at the same per-token
rate as text and tokenizes at a fixed 32 tokens per second. On the free tier the
cost is $0 (subject to rate limits).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Audio is tokenized at a fixed rate regardless of model.
AUDIO_TOKENS_PER_SECOND = 32

# USD per 1,000,000 tokens, paid tier.
PRICING: dict[str, dict[str, float]] = {
    "gemini-3.5-flash": {"input": 1.50, "output": 9.00},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-3.1-pro": {"input": 2.00, "output": 12.00},
}

# Fallback used for models not in the table above.
DEFAULT_PRICING = {"input": 1.50, "output": 9.00}


def get_pricing(model: str) -> dict[str, float]:
    """Return per-1M-token input/output pricing for ``model``."""
    return PRICING.get(model, DEFAULT_PRICING)


def estimate_prompt_tokens(prompt: str) -> int:
    """Rough token estimate for a fixed text prompt (no tokenizer needed).

    Uses ~1.3 tokens per whitespace-delimited word, which is a close enough
    approximation for a short, static instruction prompt.
    """
    return int(len(prompt.split()) * 1.3) + 1


@dataclass
class CostEstimate:
    """A breakdown of estimated token usage and cost for one analysis."""

    model: str
    duration_seconds: float
    audio_tokens: int
    prompt_tokens: int
    output_tokens: int

    @property
    def input_tokens(self) -> int:
        return self.audio_tokens + self.prompt_tokens

    @property
    def input_cost(self) -> float:
        return self.input_tokens / 1_000_000 * get_pricing(self.model)["input"]

    @property
    def output_cost(self) -> float:
        return self.output_tokens / 1_000_000 * get_pricing(self.model)["output"]

    @property
    def total_cost(self) -> float:
        return self.input_cost + self.output_cost


def estimate_cost(
    model: str,
    duration_seconds: float,
    prompt_tokens: int,
    assumed_output_tokens: int,
) -> CostEstimate:
    """Build a :class:`CostEstimate` from an audio duration and assumptions."""
    audio_tokens = math.ceil(AUDIO_TOKENS_PER_SECOND * duration_seconds)
    return CostEstimate(
        model=model,
        duration_seconds=duration_seconds,
        audio_tokens=audio_tokens,
        prompt_tokens=prompt_tokens,
        output_tokens=assumed_output_tokens,
    )


def _fmt_usd(amount: float) -> str:
    """Format a dollar amount with enough precision for tiny costs."""
    if amount == 0:
        return "$0.00"
    if amount < 1:
        return f"${amount:.4f}"
    return f"${amount:.2f}"


def render_estimate(estimate: CostEstimate, source_label: str) -> str:
    """Render a human-readable dry-run cost breakdown."""
    lines = [
        f"Dry run for {source_label}",
        f"  Duration:            {estimate.duration_seconds:.1f}s",
        f"  Audio input tokens:  ~{estimate.audio_tokens}  ({AUDIO_TOKENS_PER_SECOND} tokens/s)",
        f"  Prompt tokens:       ~{estimate.prompt_tokens}",
        f"  Est. output tokens:  ~{estimate.output_tokens}  "
        "(assumption, override with --assumed-output-tokens)",
        "",
        f"Estimated cost (model: {estimate.model})",
        "  Free tier:  $0.00   (rate-limited; prompts may be used to improve Google products)",
        f"  Paid tier:  ~{_fmt_usd(estimate.total_cost)}  "
        f"(input ~{_fmt_usd(estimate.input_cost)} + output ~{_fmt_usd(estimate.output_cost)})",
        "",
        "No API call made. Remove --dry-run to analyze.",
    ]
    return "\n".join(lines)


def render_actual(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> str:
    """Render actual token usage and cost after a real run."""
    estimate = CostEstimate(
        model=model,
        duration_seconds=0.0,
        audio_tokens=input_tokens,
        prompt_tokens=0,
        output_tokens=output_tokens,
    )
    return (
        f"Usage (model: {model}): input {input_tokens} tokens, "
        f"output {output_tokens} tokens. "
        f"Paid-tier cost: ~{_fmt_usd(estimate.total_cost)} "
        f"(free tier: $0.00)."
    )
