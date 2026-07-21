#!/usr/bin/env python3
"""Seed the MongoDB database with sample sports-league data.

Usage:
    python scripts/seed_db.py
    python scripts/seed_db.py --no-drop   # Don't drop existing collections
"""

from __future__ import annotations

import argparse
import logging
import sys

from rich.console import Console
from rich.table import Table

# Ensure project root is on sys.path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.database.connection import get_database
from src.database.seeder import seed_database


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the sports-league database.")
    parser.add_argument("--no-drop", action="store_true", help="Don't drop existing collections first.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    console = Console()

    settings = get_settings()
    console.print(f"[cyan]Connecting to MongoDB:[/cyan] {settings.mongo.uri} / {settings.mongo.database}")

    try:
        db = get_database(settings.mongo)
    except Exception as exc:
        console.print(f"[red]Failed to connect to MongoDB:[/red] {exc}")
        console.print("[dim]Make sure MongoDB is running on the configured URI.[/dim]")
        sys.exit(1)

    console.print("[cyan]Seeding database…[/cyan]")
    counts = seed_database(db, drop_existing=not args.no_drop)

    table = Table(title="Seed Results", show_header=True, header_style="bold green")
    table.add_column("Collection", style="cyan")
    table.add_column("Documents", justify="right")

    for collection, count in counts.items():
        table.add_row(collection, str(count))

    console.print(table)
    console.print("[bold green]✓ Database seeded successfully![/bold green]")


if __name__ == "__main__":
    main()
