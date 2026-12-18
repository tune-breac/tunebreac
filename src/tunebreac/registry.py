"""Hardcoded deprecation database for OpenAI and Anthropic models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class ModelDeprecation:
    """Represents a deprecated model entry and its scheduled shutdown date."""

    model_id: str
    provider: str
    shutdown_date: date


_OCT_23_2026 = date(2026, 10, 23)
_NOV_30_2026 = date(2026, 11, 30)
_DEC_11_2026 = date(2026, 12, 11)
_JAN_14_2027 = date(2027, 1, 14)
_JAN_22_2027 = date(2027, 1, 22)
_APR_01_2027 = date(2027, 4, 1)

DEPRECATED_MODELS: dict[str, ModelDeprecation] = {
    "gpt-4": ModelDeprecation("gpt-4", "openai", _OCT_23_2026),
    "gpt-4-0613": ModelDeprecation("gpt-4-0613", "openai", _OCT_23_2026),
    "gpt-4-turbo": ModelDeprecation("gpt-4-turbo", "openai", _OCT_23_2026),
    "gpt-4.1-nano-2025-04-14": ModelDeprecation("gpt-4.1-nano-2025-04-14", "openai", _OCT_23_2026),
    "gpt-4o-2024-05-13": ModelDeprecation("gpt-4o-2024-05-13", "openai", _OCT_23_2026),
    "claude-sonnet-4-5": ModelDeprecation("claude-sonnet-4-5", "anthropic", _NOV_30_2026),
    "claude-sonnet-4-5-20250929": ModelDeprecation("claude-sonnet-4-5-20250929", "anthropic", _NOV_30_2026),
    "gpt-5": ModelDeprecation("gpt-5", "openai", _DEC_11_2026),
    "gpt-5-mini": ModelDeprecation("gpt-5-mini", "openai", _DEC_11_2026),
    "gpt-5-nano": ModelDeprecation("gpt-5-nano", "openai", _DEC_11_2026),
    "gpt-5-pro": ModelDeprecation("gpt-5-pro", "openai", _DEC_11_2026),
    "o3": ModelDeprecation("o3", "openai", _DEC_11_2026),
    "o3-pro": ModelDeprecation("o3-pro", "openai", _DEC_11_2026),
    "gpt-4o": ModelDeprecation("gpt-4o", "openai", _JAN_14_2027),
    "gpt-4o-2024-08-06": ModelDeprecation("gpt-4o-2024-08-06", "openai", _JAN_14_2027),
    "gpt-4o-2024-11-20": ModelDeprecation("gpt-4o-2024-11-20", "openai", _JAN_14_2027),
    "gpt-4o-mini": ModelDeprecation("gpt-4o-mini", "openai", _JAN_14_2027),
    "gpt-4o-mini-2024-07-18": ModelDeprecation("gpt-4o-mini-2024-07-18", "openai", _JAN_14_2027),
    "gpt-4.1": ModelDeprecation("gpt-4.1", "openai", _JAN_14_2027),
    "gpt-4.1-2025-04-14": ModelDeprecation("gpt-4.1-2025-04-14", "openai", _JAN_14_2027),
    "gpt-4.1-mini": ModelDeprecation("gpt-4.1-mini", "openai", _JAN_14_2027),
    "gpt-4.1-mini-2025-04-14": ModelDeprecation("gpt-4.1-mini-2025-04-14", "openai", _JAN_14_2027),
    "claude-opus-4-5": ModelDeprecation("claude-opus-4-5", "anthropic", _JAN_22_2027),
    "claude-opus-4-5-20251101": ModelDeprecation("claude-opus-4-5-20251101", "anthropic", _JAN_22_2027),
    "gpt-5.1": ModelDeprecation("gpt-5.1", "openai", _APR_01_2027),
    "gpt-5.3-codex": ModelDeprecation("gpt-5.3-codex", "openai", _APR_01_2027),
    "gpt-5.4-nano": ModelDeprecation("gpt-5.4-nano", "openai", _APR_01_2027),
}

FINE_TUNED_SHUTDOWN_DATE: date = _JAN_14_2027
FINE_TUNED_PREFIXES: tuple[str, ...] = ("ft:gpt-4o", "ft:gpt-4.1")

BREAKING_PARAMETERS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "top_k",
    "logprobs",
    "top_logprobs",
)