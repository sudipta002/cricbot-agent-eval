"""Evaluation report generator.

Aggregates evaluator scores into a formatted console report (via Rich)
and exports raw results to JSON for further analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from evaluation.runner import EvalSuiteResult


def print_report(result: EvalSuiteResult, *, console: Console | None = None) -> None:
    """Print a formatted evaluation report to the console."""
    con = console or Console()

    con.print()
    con.print(Panel.fit(
        "[bold cyan]Agent Evaluation Report[/bold cyan]",
        border_style="cyan",
    ))
    con.print()

    # ── Summary table ───────────────────────────────────────────────────
    summary_table = Table(title="Metric Summary", show_header=True, header_style="bold magenta")
    summary_table.add_column("Metric", style="cyan", width=15)
    summary_table.add_column("Avg Score", justify="center", width=12)
    summary_table.add_column("Pass Rate", justify="center", width=12)
    summary_table.add_column("Questions", justify="center", width=10)

    averages = result.get_all_averages()
    for metric, avg in sorted(averages.items()):
        results = result.results_by_metric.get(metric, [])
        pass_count = sum(1 for r in results if r.passed)
        total = len(results)
        pass_rate = f"{pass_count}/{total}" if total > 0 else "N/A"

        # Color code the score
        if avg >= 0.8:
            score_str = f"[green]{avg:.2%}[/green]"
        elif avg >= 0.5:
            score_str = f"[yellow]{avg:.2%}[/yellow]"
        else:
            score_str = f"[red]{avg:.2%}[/red]"

        summary_table.add_row(metric, score_str, pass_rate, str(total))

    con.print(summary_table)
    con.print()

    # ── Per-question breakdown ──────────────────────────────────────────
    detail_table = Table(title="Per-Question Breakdown", show_header=True, header_style="bold blue")
    detail_table.add_column("Q ID", style="dim", width=6)
    detail_table.add_column("Category", width=12)
    detail_table.add_column("Question", width=50, no_wrap=True)

    metrics = sorted(averages.keys())
    for metric in metrics:
        detail_table.add_column(metric[:8], justify="center", width=10)

    # Build a lookup: {question_id: {metric: score}}
    score_lookup: dict[str, dict[str, float]] = {}
    for metric_name, results in result.results_by_metric.items():
        for r in results:
            score_lookup.setdefault(r.question_id, {})[metric_name] = r.score

    # We need question metadata — get it from run records
    for runs in result.run_records:
        item = runs[0].item
        row = [item.id, item.category, item.question[:48]]
        for metric in metrics:
            score = score_lookup.get(item.id, {}).get(metric, 0.0)
            if score >= 0.8:
                row.append(f"[green]{score:.2f}[/green]")
            elif score >= 0.5:
                row.append(f"[yellow]{score:.2f}[/yellow]")
            else:
                row.append(f"[red]{score:.2f}[/red]")
        detail_table.add_row(*row)

    con.print(detail_table)
    con.print()

    # ── Overall score ───────────────────────────────────────────────────
    overall = sum(averages.values()) / len(averages) if averages else 0.0
    if overall >= 0.8:
        style = "bold green"
    elif overall >= 0.5:
        style = "bold yellow"
    else:
        style = "bold red"
    con.print(f"  Overall Score: [{style}]{overall:.2%}[/{style}]")
    con.print()


def export_report(result: EvalSuiteResult, path: str | Path) -> None:
    """Export the full evaluation results to a JSON file."""
    export: dict[str, Any] = {
        "summary": {},
        "per_question": {},
    }

    for metric_name, results in result.results_by_metric.items():
        avg = sum(r.score for r in results) / len(results) if results else 0.0
        export["summary"][metric_name] = {
            "average_score": round(avg, 4),
            "pass_count": sum(1 for r in results if r.passed),
            "total": len(results),
        }
        for r in results:
            export["per_question"].setdefault(r.question_id, {})[metric_name] = {
                "score": round(r.score, 4),
                "passed": r.passed,
                "details": r.details,
            }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(export, indent=2, default=str))
