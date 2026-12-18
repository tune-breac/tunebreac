"""File walker and regex detection engine for deprecated models and breaking parameters."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterator

from tunebreac.registry import (
    BREAKING_PARAMETERS,
    DEPRECATED_MODELS,
    FINE_TUNED_SHUTDOWN_DATE,
)

SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "node_modules", ".venv", "venv", "__pycache__"}
)


@dataclass(frozen=True)
class Finding:
    """A single scan finding tied to a file and line number."""

    file_path: Path
    line_number: int
    matched_issue: str
    shutdown_date: date | None
    days_left: int | None
    severity: str


def _build_model_regex() -> re.Pattern[str]:
    ft_pattern = r"(?P<ft>(?<![A-Za-z0-9_.:/-])ft:gpt-4(?:o|\.1)[A-Za-z0-9_.:-]*)"
    sorted_models = sorted(DEPRECATED_MODELS.keys(), key=len, reverse=True)
    exact_alts = "|".join(re.escape(model_id) for model_id in sorted_models)
    exact_pattern = (
        rf"(?P<exact>(?<![A-Za-z0-9_.:/-])(?:{exact_alts})(?![A-Za-z0-9_.:/-]))"
    )
    return re.compile(f"{ft_pattern}|{exact_pattern}")


def _build_param_regex() -> re.Pattern[str]:
    param_alts = "|".join(re.escape(p) for p in BREAKING_PARAMETERS)
    return re.compile(
        rf"""(?<![A-Za-z0-9_])["']?(?P<param>{param_alts})["']?(?![A-Za-z0-9_])\s*[:=]""",
        re.IGNORECASE,
    )


_MODEL_REGEX = _build_model_regex()
_PARAM_REGEX = _build_param_regex()


def _is_binary_file(file_path: Path, sample_size: int = 8192) -> bool:
    try:
        with file_path.open("rb") as fh:
            chunk = fh.read(sample_size)
        return b"\x00" in chunk
    except OSError:
        return True


def _iter_source_files(target: Path) -> Iterator[Path]:
    if target.is_file():
        if not _is_binary_file(target):
            yield target
        return

    for root, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for filename in sorted(filenames):
            file_path = Path(root) / filename
            if not _is_binary_file(file_path):
                yield file_path


def _resolve_severity(shutdown_date: date, today: date) -> tuple[int, str]:
    days_left = (shutdown_date - today).days
    severity = "DEAD" if days_left <= 0 else "DYING"
    return days_left, severity


def scan_file(file_path: Path, today: date) -> list[Finding]:
    try:
        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []

    model_findings: list[Finding] = []
    param_candidates: list[tuple[int, str]] = []

    for line_no, line in enumerate(lines, start=1):
        for match in _MODEL_REGEX.finditer(line):
            matched_text = match.group(0)
            if match.group("ft"):
                shutdown_date = FINE_TUNED_SHUTDOWN_DATE
            else:
                shutdown_date = DEPRECATED_MODELS[matched_text].shutdown_date

            days_left, severity = _resolve_severity(shutdown_date, today)
            model_findings.append(
                Finding(
                    file_path=file_path,
                    line_number=line_no,
                    matched_issue=matched_text,
                    shutdown_date=shutdown_date,
                    days_left=days_left,
                    severity=severity,
                )
            )

        for pmatch in _PARAM_REGEX.finditer(line):
            param_name = pmatch.group("param").lower()
            param_candidates.append((line_no, param_name))

    if not model_findings:
        return []

    param_findings = [
        Finding(
            file_path=file_path,
            line_number=line_no,
            matched_issue=f"param: {param_name}",
            shutdown_date=None,
            days_left=None,
            severity="WARNING",
        )
        for line_no, param_name in param_candidates
    ]

    all_findings = model_findings + param_findings
    all_findings.sort(key=lambda f: (f.line_number, f.severity == "WARNING"))
    return all_findings


def scan_path(target: Path, today: date | None = None) -> list[Finding]:
    ref_date = today or date.today()
    findings: list[Finding] = []
    for file_path in _iter_source_files(target):
        findings.extend(scan_file(file_path, today=ref_date))
    return findings