"""Typer CLI entry point for tunebreac."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from tunebreac.prep import prepare_dataset
from tunebreac.scanner import Finding, scan_path
from tunebreac.scorer import ScorerError, is_local_url, score_dataset

app = typer.Typer(
    name="tunebreac",
    help="Find and migrate deprecated AI API models before they break in production.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main() -> None:
    """tunebreac CLI root callback (keeps subcommand structure active)."""


def _format_days_left(finding: Finding) -> Text:
    if finding.days_left is None:
        return Text("-", style="dim")
    if finding.days_left <= 0:
        ago = abs(finding.days_left)
        return Text(f"0 ({ago}d ago)", style="bold red")
    if finding.days_left <= 30:
        return Text(f"{finding.days_left}d", style="bold yellow")
    return Text(f"{finding.days_left}d", style="yellow")


def _format_severity(severity: str) -> Text:
    if severity == "DEAD":
        return Text("DEAD", style="bold white on red")
    if severity == "DYING":
        return Text("DYING", style="bold black on yellow")
    return Text("WARNING", style="bold cyan")


def _display_path(file_path: Path, base_path: Path) -> str:
    try:
        return str(file_path.relative_to(base_path if base_path.is_dir() else base_path.parent))
    except ValueError:
        return str(file_path)


@app.command()
def scan(
    path: Path = typer.Argument(
        ...,
        exists=True,
        readable=True,
        help="File or directory path to scan for deprecated AI models.",
    ),
) -> None:
    """Scan a codebase for deprecated AI API models and breaking parameters."""
    today = date.today()
    findings = scan_path(path, today=today)

    if not findings:
        console.print(f"[bold green]OK[/bold green] No deprecated AI models found in [cyan]{path}[/cyan].")
        raise typer.Exit(code=0)

    table = Table(
        title=f"tunebreac scan - {path} (as of {today.isoformat()})",
        box=box.ROUNDED,
        header_style="bold white",
        show_lines=False,
    )
    table.add_column("File", style="cyan", no_wrap=True)
    table.add_column("Line", justify="right", style="magenta")
    table.add_column("Matched Model / Issue", style="white")
    table.add_column("Shutdown Date", justify="center")
    table.add_column("Days Left", justify="right")
    table.add_column("Severity", justify="center")

    dead_count = 0
    dying_count = 0
    warning_count = 0

    for finding in findings:
        if finding.severity == "DEAD":
            dead_count += 1
        elif finding.severity == "DYING":
            dying_count += 1
        else:
            warning_count += 1

        shutdown_str = finding.shutdown_date.isoformat() if finding.shutdown_date else "-"
        table.add_row(
            _display_path(finding.file_path, path),
            str(finding.line_number),
            finding.matched_issue,
            shutdown_str,
            _format_days_left(finding),
            _format_severity(finding.severity),
        )

    console.print(table)
    console.print(
        f"[bold red]{dead_count} DEAD[/bold red] | "
        f"[bold yellow]{dying_count} DYING[/bold yellow] | "
        f"[bold cyan]{warning_count} WARNING[/bold cyan]"
    )

    if dead_count > 0 or dying_count > 0:
        raise typer.Exit(code=1)


@app.command()
def prep(
    dataset_path: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to the OpenAI chat fine-tuning .jsonl dataset.",
    ),
    out: Path = typer.Option(
        Path("./tunebreac_out"),
        "--out",
        help="Output directory for train.jsonl, test.jsonl, and train_unsloth.py.",
    ),
    base_model: str = typer.Option(
        "unsloth/Qwen3-8B-unsloth-bnb-4bit",
        "--base-model",
        help="Hugging Face model ID for Unsloth 4-bit fine-tuning.",
    ),
    test_ratio: float = typer.Option(
        0.15,
        "--test-ratio",
        min=0.05,
        max=0.50,
        help="Fraction of valid rows reserved for test.jsonl (0.05 to 0.50).",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="Random seed for deterministic train/test shuffling.",
    ),
) -> None:
    """Validate an OpenAI .jsonl dataset, split train/test, and generate train_unsloth.py."""
    result = prepare_dataset(
        dataset_path=dataset_path,
        output_dir=out,
        base_model=base_model,
        test_ratio=test_ratio,
        seed=seed,
    )

    summary = Table(
        title=f"tunebreac prep - {dataset_path}",
        box=box.ROUNDED,
        header_style="bold white",
        show_lines=False,
    )
    summary.add_column("Metric", style="cyan", no_wrap=True)
    summary.add_column("Value", style="white")

    files_written = (
        "\n".join(str(p) for p in result.output_files) if result.output_files else "None"
    )
    summary.add_row("Total Rows", str(result.total_rows))
    summary.add_row("Valid Rows", f"[bold green]{result.valid_rows}[/bold green]")
    summary.add_row(
        "Invalid Rows Skipped",
        f"[bold yellow]{len(result.invalid_rows)}[/bold yellow]"
        if result.invalid_rows
        else "0",
    )
    summary.add_row("Train Count", str(result.train_count))
    summary.add_row("Test Count", str(result.test_count))
    summary.add_row("Base Model", result.base_model)
    summary.add_row("Output Files Written", files_written)

    console.print(summary)

    if result.invalid_rows:
        err_table = Table(
            title="Skipped Invalid Rows",
            box=box.SIMPLE_HEAVY,
            header_style="bold red",
        )
        err_table.add_column("Line Number", justify="right", style="magenta", no_wrap=True)
        err_table.add_column("Error Reason", style="red")

        for inv in result.invalid_rows:
            err_table.add_row(str(inv.line_number), inv.reason)

        console.print(err_table)

    if result.valid_rows == 0:
        console.print(
            "[bold red]ERROR[/bold red] No valid rows remained after validation. No output files were written."
        )
        raise typer.Exit(code=1)


@app.command()
def score(
    test_jsonl: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Path to the test.jsonl file generated by tunebreac prep.",
    ),
    baseline_model: str = typer.Option(
        "gpt-4o",
        "--baseline-model",
        help="Deprecated baseline model ID for cost comparison.",
    ),
    candidate_model: str = typer.Option(
        "deepseek-flash",
        "--candidate-model",
        help="Replacement candidate model ID to evaluate.",
    ),
    candidate_url: str = typer.Option(
        "http://localhost:11434/v1",
        "--candidate-url",
        help="OpenAI-compatible base URL for the candidate model.",
    ),
    api_key_env: str | None = typer.Option(
        None,
        "--api-key-env",
        help="Environment variable name holding the Bearer token (optional for local Ollama or --mock).",
    ),
    monthly_requests: int = typer.Option(
        100_000,
        "--monthly-requests",
        min=1,
        help="Projected monthly request volume for cost savings calculation.",
    ),
    max_rows: int = typer.Option(
        50,
        "--max-rows",
        min=1,
        help="Maximum number of rows from test.jsonl to evaluate.",
    ),
    mock: bool = typer.Option(
        False,
        "--mock",
        help="Simulate candidate responses and latencies offline without network calls.",
    ),
) -> None:
    """Benchmark a candidate model against test.jsonl and project monthly cost savings."""
    try:
        report = score_dataset(
            test_jsonl=test_jsonl,
            baseline_model=baseline_model,
            candidate_model=candidate_model,
            candidate_url=candidate_url,
            api_key_env=api_key_env,
            monthly_requests=monthly_requests,
            max_rows=max_rows,
            mock=mock,
        )
    except ScorerError as exc:
        console.print(f"[bold red]ERROR[/bold red] {exc}")
        raise typer.Exit(code=1)

    mode_badge = " (MOCK)" if report.mock_mode else ""
    table = Table(
        title=(
            f"tunebreac score{mode_badge} - {report.evaluated_rows} rows @ "
            f"{report.monthly_requests:,} req/mo"
        ),
        box=box.ROUNDED,
        header_style="bold white",
        show_lines=False,
    )
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("JSON Validity", justify="right")
    table.add_column("Match Score", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Est. Monthly Cost", justify="right")
    table.add_column("Monthly Savings", justify="right")

    baseline_json_str = "100.0%" if report.json_expected_rows > 0 else "N/A"
    cand_json_str = (
        f"{report.json_validity_pct:.1f}%"
        if report.json_validity_pct is not None
        else "N/A"
    )
    savings_style = "bold green" if report.monthly_savings_usd >= 0 else "bold red"
    savings_sign = "-" if report.monthly_savings_usd < 0 else ""
    savings_str = (
        f"[{savings_style}]{savings_sign}${abs(report.monthly_savings_usd):,.2f} "
        f"({report.monthly_savings_pct:+.1f}%)[/{savings_style}]"
    )

    table.add_row(
        f"{report.baseline_model} (baseline)",
        baseline_json_str,
        "100.0% (ref)",
        "-",
        f"${report.baseline_monthly_cost:,.2f}",
        "-",
    )
    table.add_row(
        f"[bold]{report.candidate_model}[/bold] (candidate)",
        f"[bold green]{cand_json_str}[/bold green]" if cand_json_str != "N/A" else "N/A",
        f"[bold yellow]{report.match_score_pct:.1f}%[/bold yellow]",
        f"{report.avg_latency_ms:.0f} ms (P95: {report.p95_latency_ms:.0f} ms)",
        f"${report.candidate_monthly_cost:,.2f}",
        savings_str,
    )

    console.print(table)

    if api_key_env:
        api_key_expr = f'os.environ["{api_key_env}"]'
    elif is_local_url(candidate_url):
        api_key_expr = '"local"'
    else:
        api_key_expr = 'os.environ["API_KEY"]'

    snippet = (
        "import os, openai\n"
        f'client = openai.OpenAI(base_url="{candidate_url}", api_key={api_key_expr})\n'
        f'response = client.chat.completions.create(model="{candidate_model}", messages=messages)\n'
        "print(response.choices[0].message.content)"
    )
    console.print(
        Panel(
            snippet,
            title="Drop-in Migration Snippet",
            border_style="green",
            expand=False,
        )
    )