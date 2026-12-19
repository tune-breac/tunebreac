"""Offline pytest suite for tunebreac CLI commands (scan, prep, score)."""

from __future__ import annotations

import ast
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tunebreac.cli import app

runner = CliRunner()
WIDE_ENV = {"COLUMNS": "200"}
SAMPLE_DATASET = Path(__file__).parent / "sample_dataset.jsonl"


class _FixedDate(date):
    """Deterministic date override so DEAD/DYING assertions stay stable over time."""

    @classmethod
    def today(cls) -> _FixedDate:
        return cls(2026, 12, 19)


def test_scan_detects_dead_dying_and_warnings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tunebreac.cli.date", _FixedDate)

    (tmp_path / "app.py").write_text(
        'model_a = "o3"\n'
        'model_b = "gpt-4-turbo"\n'
        'model_c = "gpt-4o"\n'
        'model_ft = "ft:gpt-4o-2024-08-06:acme:router:Ab12Cd34"\n'
        "temperature = 0.7\n",
        encoding="utf-8",
    )
    (tmp_path / "claude.ts").write_text(
        'const oldModel = "claude-sonnet-4-5";\n'
        'const dyingModel = "claude-opus-4-5";\n'
        "const cfg = { top_k: 40 };\n",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["scan", str(tmp_path)], env=WIDE_ENV)

    assert result.exit_code == 1
    out = result.stdout
    for expected_token in (
        "o3",
        "gpt-4-turbo",
        "claude-sonnet-4-5",
        "gpt-4o",
        "ft:gpt-4o-2024-08-06:acme:router:Ab12Cd34",
        "claude-opus-4-5",
        "param: temperature",
        "param: top_k",
        "DEAD",
        "DYING",
        "WARNING",
    ):
        assert expected_token in out


def test_scan_skips_excluded_dirs_and_exits_zero_on_clean_dir(tmp_path: Path) -> None:
    (tmp_path / "clean.py").write_text(
        'model = "deepseek-flash"\ntemperature = 0.5\n',
        encoding="utf-8",
    )

    for skipped in (".venv", "node_modules"):
        skipped_dir = tmp_path / skipped
        skipped_dir.mkdir()
        (skipped_dir / "ignored.py").write_text('model = "gpt-4-turbo"\n', encoding="utf-8")

    result = runner.invoke(app, ["scan", str(tmp_path)], env=WIDE_ENV)

    assert result.exit_code == 0
    assert "No deprecated AI models found" in result.stdout


def test_prep_validates_splits_deterministically_and_generates_valid_script(tmp_path: Path) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    res_a = runner.invoke(
        app,
        ["prep", str(SAMPLE_DATASET), "--out", str(out_a), "--seed", "42"],
        env=WIDE_ENV,
    )
    res_b = runner.invoke(
        app,
        ["prep", str(SAMPLE_DATASET), "--out", str(out_b), "--seed", "42"],
        env=WIDE_ENV,
    )

    assert res_a.exit_code == 0
    assert res_b.exit_code == 0
    assert "Skipped Invalid Rows" in res_a.stdout

    train_a = (out_a / "train.jsonl").read_text(encoding="utf-8")
    test_a = (out_a / "test.jsonl").read_text(encoding="utf-8")
    script_a = (out_a / "train_unsloth.py").read_text(encoding="utf-8")

    assert len(train_a.splitlines()) == 17
    assert len(test_a.splitlines()) == 3
    assert train_a == (out_b / "train.jsonl").read_text(encoding="utf-8")
    assert test_a == (out_b / "test.jsonl").read_text(encoding="utf-8")

    ast.parse(script_a)
    assert "FastLanguageModel" in script_a
    assert "SFTTrainer" in script_a


def test_prep_exits_one_when_all_rows_invalid(tmp_path: Path) -> None:
    broken_file = tmp_path / "all_broken.jsonl"
    broken_file.write_text(
        '{"messages": [{"role": "user", "content": "no assistant"}]}\n'
        "{not valid json\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_none"

    result = runner.invoke(app, ["prep", str(broken_file), "--out", str(out_dir)], env=WIDE_ENV)

    assert result.exit_code == 1
    assert "No valid rows remained" in result.stdout
    assert not out_dir.exists()


def test_score_mock_mode_succeeds_and_prints_migration_snippet(tmp_path: Path) -> None:
    prep_out = tmp_path / "prep_out"
    prep_res = runner.invoke(
        app,
        ["prep", str(SAMPLE_DATASET), "--out", str(prep_out), "--seed", "42"],
        env=WIDE_ENV,
    )
    assert prep_res.exit_code == 0

    test_jsonl = prep_out / "test.jsonl"
    result = runner.invoke(
        app,
        [
            "score",
            str(test_jsonl),
            "--baseline-model",
            "gpt-4o",
            "--candidate-model",
            "deepseek-flash",
            "--candidate-url",
            "https://api.deepseek.com/v1",
            "--api-key-env",
            "DEEPSEEK_API_KEY",
            "--monthly-requests",
            "100000",
            "--mock",
        ],
        env=WIDE_ENV,
    )

    assert result.exit_code == 0
    out = result.stdout
    assert "100.0%" in out
    assert "$" in out
    assert "%" in out
    assert "Drop-in Migration Snippet" in out
    assert "https://api.deepseek.com/v1" in out


def test_score_missing_api_key_exits_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TUNEBREAC_MISSING_KEY", raising=False)

    test_jsonl = tmp_path / "mini_test.jsonl"
    test_jsonl.write_text(
        '{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}\n',
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        [
            "score",
            str(test_jsonl),
            "--candidate-model",
            "deepseek-flash",
            "--candidate-url",
            "https://api.deepseek.com/v1",
            "--api-key-env",
            "TUNEBREAC_MISSING_KEY",
        ],
        env=WIDE_ENV,
    )

    assert result.exit_code == 1
    assert "ERROR" in result.stdout
    assert "TUNEBREAC_MISSING_KEY" in result.stdout
    assert "Traceback" not in result.stdout