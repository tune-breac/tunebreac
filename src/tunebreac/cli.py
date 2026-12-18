"""Typer CLI entry point for tunebreac."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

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