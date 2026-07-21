#!/usr/bin/env python3
"""Interactive CLI for chatting with the CricBot agent.

Usage:
    python scripts/run_agent.py

Type 'quit' or 'exit' to end the session.
Type 'trace' to see the last interaction trace.
"""

from __future__ import annotations

import json
import logging
import sys

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.database.connection import get_database
from src.llm.nvidia_ngc import NvidiaNGCProvider
from src.tools.registry import ToolRegistry
from src.tools.sports_tools import create_all_sports_tools
from src.tools.fallback import FallbackAggregation
from src.tracing.tracer import Tracer
from src.agent.driver import AgentDriver


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    console = Console()

    settings = get_settings()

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

    # ── Build components ────────────────────────────────────────────────
    llm = NvidiaNGCProvider(settings.ngc)

    registry = ToolRegistry()
    for tool in create_all_sports_tools(db):
        registry.add(tool)
    registry.add(FallbackAggregation(db))

    tracer = Tracer()
    agent = AgentDriver(llm, registry, tracer, max_iterations=settings.agent.max_iterations)

    console.print()
    console.print(Panel.fit(
        "[bold cyan]🏏 CricBot — Amateur Cricket League Assistant[/bold cyan]\n"
        "[dim]Type your question below. Type 'quit' to exit, 'trace' to view last trace.[/dim]",
        border_style="cyan",
    ))
    console.print()

    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            console.print("[dim]Goodbye![/dim]")
            break
        if user_input.lower() == "trace":
            last_trace = tracer.get_last_trace()
            if last_trace:
                console.print_json(json.dumps(last_trace.to_dict(), default=str))
            else:
                console.print("[dim]No trace available yet.[/dim]")
            continue

        console.print("[dim]Thinking…[/dim]")
        response = agent.run(user_input)

        console.print()
        console.print(Panel(
            Markdown(response.conversational_text or response.raw_content),
            title="[bold cyan]CricBot[/bold cyan]",
            border_style="cyan",
        ))

        if response.has_structured_answer:
            console.print("[dim]Structured answer:[/dim]")
            console.print_json(json.dumps(response.structured_answer, default=str))

        # Show brief trace info
        last_trace = tracer.get_last_trace()
        if last_trace:
            tools = ", ".join(last_trace.tools_called) or "none"
            console.print(
                f"[dim]Tools: {tools} | "
                f"Tokens: {last_trace.total_tokens} | "
                f"Latency: {last_trace.latency_seconds:.2f}s[/dim]"
            )
        console.print()


if __name__ == "__main__":
    main()
