"""Typer CLI entry point for tunebreac."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from tunebreac.prep import prepare_dataset
from tunebreac.scanner import Finding, scan_path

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