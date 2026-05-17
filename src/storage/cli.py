"""Operational CLI — currently exposes the migration runner.

Usage:
    uv run rag-migrate up         # apply all pending migrations
    uv run rag-migrate status     # show applied + pending
"""

from __future__ import annotations

import asyncio
import logging

import typer
from rich.console import Console
from rich.table import Table

from src.storage.migrations import apply_pending, discover, list_applied

app = typer.Typer(add_completion=False, help="Schema migrations for production-rag-pipeline.")

console = Console()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@app.command("up")
def migrate_up() -> None:
    """Apply all pending migrations."""

    async def _run() -> None:
        applied = await apply_pending()
        if not applied:
            console.print("[green]Already up to date.[/green]")
        else:
            console.print(f"[green]Applied {len(applied)} migration(s):[/green]")
            for m in applied:
                console.print(f"  • {m.version} {m.name}")

    asyncio.run(_run())


@app.command("status")
def migrate_status() -> None:
    """Show applied + pending migrations."""

    async def _run() -> None:
        applied_versions = await list_applied()
        all_migrations = discover()
        table = Table(title="Migrations", show_lines=False)
        table.add_column("Version", style="cyan", no_wrap=True)
        table.add_column("Name")
        table.add_column("Status", style="bold")
        for m in all_migrations:
            mark = (
                "[green]applied[/green]"
                if m.version in applied_versions
                else "[yellow]pending[/yellow]"
            )
            table.add_row(m.version, m.name, mark)
        console.print(table)

    asyncio.run(_run())


if __name__ == "__main__":
    app()
