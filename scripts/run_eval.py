#!/usr/bin/env python3
"""Run the full evaluation suite against the CricBot agent.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --k 5               # 5 runs per question
    python scripts/run_eval.py --no-llm-judge       # Skip LLM-as-judge
    python scripts/run_eval.py --export results.json # Export to JSON
"""

from __future__ import annotations

import argparse
from datetime import datetime
import logging
import sys

from rich.console import Console

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.database.connection import get_database
from src.llm.nvidia_ngc import NvidiaNGCProvider
from src.tools.registry import ToolRegistry
from src.tools.sports_tools import create_all_sports_tools
from src.tools.fallback import FallbackAggregation
from src.tracing.tracer import Tracer
from src.agent.driver import AgentDriver
from evaluation.factory import EvaluatorFactory
from evaluation.runner import EvalRunner
from evaluation.report import print_report, export_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agent evaluation suite.")
    parser.add_argument("--k", type=int, default=None, help="Runs per question (overrides EVAL_RUNS_PER_QUESTION).")
    parser.add_argument("--no-llm-judge", action="store_true", help="Skip the LLM-as-a-judge evaluator.")
    parser.add_argument("--export", type=str, default=None, help="Export results to JSON file.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    console = Console()

    settings = get_settings()
    k = args.k or settings.evaluation.runs_per_question

    # ── Validate NGC API key ────────────────────────────────────────────
    try:
        settings.ngc.validate()
    except EnvironmentError as exc:
        console.print(f"[red]{exc}[/red]")
        sys.exit(1)

    # ── Connect to MongoDB ──────────────────────────────────────────────
    console.print("[dim]Connecting to MongoDB…[/dim]")
    try:
        db = get_database(settings.mongo)
    except Exception as exc:
        console.print(f"[red]Failed to connect to MongoDB:[/red] {exc}")
        sys.exit(1)

    # ── Build agent ─────────────────────────────────────────────────────
    llm = NvidiaNGCProvider(settings.ngc)

    registry = ToolRegistry()
    for tool in create_all_sports_tools(db):
        registry.add(tool)
    registry.add(FallbackAggregation(db))

    tracer = Tracer()
    agent = AgentDriver(llm, registry, tracer, max_iterations=settings.agent.max_iterations)

    # ── Build evaluation pipeline ───────────────────────────────────────
    include_llm_judge = not args.no_llm_judge
    factory = EvaluatorFactory(llm=llm if include_llm_judge else None)
    runner = EvalRunner(
        agent=agent,
        db=db,
        factory=factory,
        k=k,
        include_llm_judge=include_llm_judge,
    )

    num_questions = len(runner._dataset) if hasattr(runner, '_dataset') else 25 # Fallback if _dataset is not exposed
    console.print(f"[cyan]Running evaluation: {num_questions} questions × {k} runs = {num_questions * k} total calls[/cyan]")
    console.print("[dim]This may take several minutes depending on API latency…[/dim]")
    console.print()

    result = runner.run()

    # ── Output ──────────────────────────────────────────────────────────
    print_report(result, console=console)

    if args.export:
        export_report(result, args.export)
        console.print(f"[green]Results exported to:[/green] {args.export}")

    # Also auto-export with timestamp
    auto_path = f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    export_report(result, auto_path)
    console.print(f"[dim]Auto-saved to: {auto_path}[/dim]")


if __name__ == "__main__":
    main()
