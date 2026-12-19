"""Candidate model scoring, latency benchmarking, and monthly cost projection."""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

# USD per 1M (input_tokens, output_tokens)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-2024-08-06": (2.50, 10.00),
    "gpt-4o-2024-11-20": (2.50, 10.00),
    "ft:gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    "ft:gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-2025-04-14": (2.00, 8.00),
    "ft:gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-mini-2025-04-14": (0.40, 1.60),
    "ft:gpt-4.1-mini": (0.40, 1.60),
    "deepseek-flash": (0.30, 1.20),
    "deepseek-v4-pro": (1.32, 3.96),
}

LOCAL_MODEL_PRICING: tuple[float, float] = (0.00, 0.00)
UNKNOWN_REMOTE_PRICING: tuple[float, float] = (0.20, 0.80)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class ScorerError(Exception):
    """Raised when dataset loading, auth resolution, or API scoring fails cleanly."""


@dataclass(frozen=True)
class EvalSample:
    """A single prompt/expected pair extracted from test.jsonl."""

    prompt_messages: list[dict[str, str]]
    expected: str


@dataclass(frozen=True)
class ScoreReport:
    """Aggregated quality, latency, and cost metrics for a candidate model."""

    baseline_model: str
    candidate_model: str
    candidate_url: str
    evaluated_rows: int
    json_expected_rows: int
    json_validity_pct: float | None
    match_score_pct: float
    avg_latency_ms: float
    p95_latency_ms: float
    monthly_requests: int
    baseline_monthly_cost: float
    candidate_monthly_cost: float
    monthly_savings_usd: float
    monthly_savings_pct: float
    mock_mode: bool


def is_local_url(url: str) -> bool:
    """Return True if url points to localhost or loopback."""
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def get_model_pricing(model_name: str, endpoint_url: str | None = None) -> tuple[float, float]:
    """Resolve (input_usd_per_1m, output_usd_per_1m) for a model and optional endpoint."""
    if model_name in MODEL_PRICING:
        return MODEL_PRICING[model_name]
    if model_name.startswith("ft:gpt-4o-mini"):
        return MODEL_PRICING["ft:gpt-4o-mini"]
    if model_name.startswith("ft:gpt-4o"):
        return MODEL_PRICING["ft:gpt-4o"]
    if model_name.startswith("ft:gpt-4.1-mini"):
        return MODEL_PRICING["ft:gpt-4.1-mini"]
    if model_name.startswith("ft:gpt-4.1"):
        return MODEL_PRICING["ft:gpt-4.1"]
    if endpoint_url and is_local_url(endpoint_url):
        return LOCAL_MODEL_PRICING
    return UNKNOWN_REMOTE_PRICING


def _strip_json_fences(text: str) -> str:
    """Remove surrounding ```json ... ``` markdown fences if present."""
    match = _FENCE_RE.match(text.strip())
    return match.group(1).strip() if match else text.strip()


def _try_parse_json(text: str) -> tuple[bool, Any]:
    """Attempt to parse text as JSON after stripping markdown code fences."""
    cleaned = _strip_json_fences(text)
    try:
        return True, json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return False, None


def _token_f1(expected: str, candidate: str) -> float:
    """Compute normalized token-level F1 similarity in [0.0, 1.0]."""
    exp_tokens = _TOKEN_RE.findall(expected.lower())
    cand_tokens = _TOKEN_RE.findall(candidate.lower())

    if not exp_tokens and not cand_tokens:
        return 1.0
    if not exp_tokens or not cand_tokens:
        return 0.0

    overlap = sum((Counter(exp_tokens) & Counter(cand_tokens)).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(cand_tokens)
    recall = overlap / len(exp_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def _score_pair(expected: str, candidate: str) -> tuple[bool, bool, float]:
    """Return (expected_is_json, candidate_is_valid_json, match_score_0_to_1)."""
    exp_ok, exp_obj = _try_parse_json(expected)
    cand_ok, cand_obj = _try_parse_json(candidate)

    if exp_ok and cand_ok and isinstance(exp_obj, dict) and isinstance(cand_obj, dict):
        if not exp_obj:
            score = 1.0 if not cand_obj else 0.0
        else:
            matches = sum(1 for k, v in exp_obj.items() if k in cand_obj and cand_obj[k] == v)
            score = matches / len(exp_obj)
    else:
        score = _token_f1(expected, candidate)

    return exp_ok, cand_ok, score


def _estimate_tokens(text: str) -> int:
    """Rough ~4 chars/token estimate when API usage metadata is absent."""
    return max(1, int(round(len(text) / 4.0)))


def _estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    """Estimate total prompt tokens across chat messages."""
    combined = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in messages)
    return _estimate_tokens(combined)


def _load_samples(test_jsonl: Path, max_rows: int) -> list[EvalSample]:
    """Load up to max_rows prompt/expected pairs from a prep-generated JSONL file."""
    samples: list[EvalSample] = []

    try:
        raw_lines = test_jsonl.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ScorerError(f"Could not read dataset file '{test_jsonl}': {exc}") from exc

    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            continue

        messages = record.get("messages")
        if not isinstance(messages, list):
            continue

        last_assistant_idx: int | None = None
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if isinstance(msg, dict) and msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
                last_assistant_idx = idx
                break

        if last_assistant_idx is None or last_assistant_idx == 0:
            continue

        prompt_msgs = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in messages[:last_assistant_idx]
            if isinstance(m, dict) and "role" in m and "content" in m
        ]
        expected_content = messages[last_assistant_idx]["content"]

        if prompt_msgs and expected_content.strip():
            samples.append(EvalSample(prompt_messages=prompt_msgs, expected=expected_content))
            if len(samples) >= max_rows:
                break

    if not samples:
        raise ScorerError(
            f"No valid evaluation rows with a final 'assistant' message were found in '{test_jsonl}'."
        )

    return samples


def _simulate_candidate_response(sample: EvalSample, rng: random.Random) -> tuple[str, float, int, int]:
    """Simulate a realistic offline candidate response, latency, and token counts."""
    latency_ms = rng.uniform(520.0, 780.0) if rng.random() < 0.1 else rng.uniform(160.0, 390.0)
    exp_ok, exp_obj = _try_parse_json(sample.expected)

    if exp_ok and isinstance(exp_obj, dict):
        simulated_obj = dict(exp_obj)
        if simulated_obj and rng.random() < 0.15:
            first_key = next(iter(simulated_obj))
            simulated_obj[first_key] = f"{simulated_obj[first_key]}_alt"
        body = json.dumps(simulated_obj)
        candidate_text = f"```json\n{body}\n```" if rng.random() < 0.25 else body
    else:
        words = sample.expected.split()
        if len(words) > 4 and rng.random() < 0.2:
            candidate_text = " ".join(words[:-1])
        else:
            candidate_text = sample.expected

    prompt_tokens = _estimate_messages_tokens(sample.prompt_messages)
    completion_tokens = _estimate_tokens(candidate_text)
    return candidate_text, latency_ms, prompt_tokens, completion_tokens


def _call_candidate_api(
    client: httpx.Client,
    endpoint: str,
    model: str,
    sample: EvalSample,
) -> tuple[str, float, int, int]:
    """Call an OpenAI-compatible /chat/completions endpoint and return response stats."""
    payload = {
        "model": model,
        "messages": sample.prompt_messages,
    }
    start = time.perf_counter()
    try:
        response = client.post(endpoint, json=payload)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text.strip()[:240]
        raise ScorerError(
            f"Candidate API returned HTTP {exc.response.status_code} from {endpoint}: {detail}"
        ) from exc
    except httpx.RequestError as exc:
        raise ScorerError(
            f"Network error connecting to {endpoint}: {exc}"
        ) from exc

    latency_ms = (time.perf_counter() - start) * 1000.0

    try:
        data = response.json()
        candidate_text = data["choices"][0]["message"]["content"]
        if candidate_text is None:
            candidate_text = ""
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ScorerError(
            f"Unexpected response schema from {endpoint}: missing choices[0].message.content."
        ) from exc

    usage = data.get("usage") if isinstance(data, dict) else None
    if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int) and isinstance(usage.get("completion_tokens"), int):
        prompt_tokens = usage["prompt_tokens"]
        completion_tokens = usage["completion_tokens"]
    else:
        prompt_tokens = _estimate_messages_tokens(sample.prompt_messages)
        completion_tokens = _estimate_tokens(candidate_text)

    return str(candidate_text), latency_ms, prompt_tokens, completion_tokens


def _percentile(values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile (0..100) over a non-empty list."""
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def score_dataset(
    test_jsonl: Path,
    baseline_model: str = "gpt-4o",
    candidate_model: str = "deepseek-flash",
    candidate_url: str = "http://localhost:11434/v1",
    api_key_env: str | None = None,
    monthly_requests: int = 100_000,
    max_rows: int = 50,
    mock: bool = False,
) -> ScoreReport:
    """Run evaluation against test_jsonl and return a ScoreReport."""
    samples = _load_samples(test_jsonl, max_rows=max_rows)

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if not mock and api_key_env:
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise ScorerError(
                f"API key environment variable '{api_key_env}' is not set or empty."
            )
        headers["Authorization"] = f"Bearer {api_key}"

    base = candidate_url.rstrip("/")
    endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    json_expected_count = 0
    json_valid_count = 0
    match_scores: list[float] = []
    latencies_ms: list[float] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0

    if mock:
        rng = random.Random(42)
        for sample in samples:
            cand_text, latency_ms, p_tok, c_tok = _simulate_candidate_response(sample, rng)
            exp_is_json, cand_is_json, pair_score = _score_pair(sample.expected, cand_text)
            if exp_is_json:
                json_expected_count += 1
                if cand_is_json:
                    json_valid_count += 1
            match_scores.append(pair_score)
            latencies_ms.append(latency_ms)
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok
    else:
        with httpx.Client(timeout=60.0, headers=headers) as client:
            for sample in samples:
                cand_text, latency_ms, p_tok, c_tok = _call_candidate_api(
                    client=client,
                    endpoint=endpoint,
                    model=candidate_model,
                    sample=sample,
                )
                exp_is_json, cand_is_json, pair_score = _score_pair(sample.expected, cand_text)
                if exp_is_json:
                    json_expected_count += 1
                    if cand_is_json:
                        json_valid_count += 1
                match_scores.append(pair_score)
                latencies_ms.append(latency_ms)
                total_prompt_tokens += p_tok
                total_completion_tokens += c_tok

    n = len(samples)
    json_validity_pct = (
        (json_valid_count / json_expected_count) * 100.0
        if json_expected_count > 0
        else None
    )
    match_score_pct = (sum(match_scores) / n) * 100.0
    avg_latency_ms = sum(latencies_ms) / n
    p95_latency_ms = _percentile(latencies_ms, 95.0)

    avg_prompt_tokens = total_prompt_tokens / n
    avg_completion_tokens = total_completion_tokens / n

    base_in, base_out = get_model_pricing(baseline_model)
    cand_in, cand_out = get_model_pricing(candidate_model, endpoint_url=candidate_url)

    baseline_monthly_cost = monthly_requests * (
        (avg_prompt_tokens / 1_000_000.0) * base_in
        + (avg_completion_tokens / 1_000_000.0) * base_out
    )
    candidate_monthly_cost = monthly_requests * (
        (avg_prompt_tokens / 1_000_000.0) * cand_in
        + (avg_completion_tokens / 1_000_000.0) * cand_out
    )

    monthly_savings_usd = baseline_monthly_cost - candidate_monthly_cost
    monthly_savings_pct = (
        (monthly_savings_usd / baseline_monthly_cost) * 100.0
        if baseline_monthly_cost > 0
        else 0.0
    )

    return ScoreReport(
        baseline_model=baseline_model,
        candidate_model=candidate_model,
        candidate_url=candidate_url,
        evaluated_rows=n,
        json_expected_rows=json_expected_count,
        json_validity_pct=json_validity_pct,
        match_score_pct=match_score_pct,
        avg_latency_ms=avg_latency_ms,
        p95_latency_ms=p95_latency_ms,
        monthly_requests=monthly_requests,
        baseline_monthly_cost=baseline_monthly_cost,
        candidate_monthly_cost=candidate_monthly_cost,
        monthly_savings_usd=monthly_savings_usd,
        monthly_savings_pct=monthly_savings_pct,
        mock_mode=mock,
    )