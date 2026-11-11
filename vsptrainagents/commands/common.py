"""Small shared helpers for CLI commands."""

from __future__ import annotations

from collections.abc import Iterable

try:  # rich is a declared dependency, but the CLI must survive a bare Python
    from rich.console import Console

    console = Console()
    HAS_RICH = True
except ImportError:  # pragma: no cover - depends on the environment
    console = None
    HAS_RICH = False


def info(message: str) -> None:
    if HAS_RICH:
        console.print(f"[bold cyan]ℹ[/bold cyan] {message}")
    else:
        print(f"[*] {message}")


def success(message: str) -> None:
    if HAS_RICH:
        console.print(f"[bold green]✔[/bold green] {message}")
    else:
        print(f"[+] {message}")


def error(message: str) -> None:
    if HAS_RICH:
        console.print(f"[bold red]✖ Error:[/bold red] {message}")
    else:
        print(f"[-] Error: {message}")


def print_rows(rows: Iterable[tuple[str, str, str]]) -> int:
    """Print ``(name, status, detail)`` rows and return the failure count."""
    icons = {"ok": "[ok]", "warn": "[warn]", "fail": "[FAIL]"}
    rows = list(rows)
    width = max((len(row[0]) for row in rows), default=0)
    failed = 0
    for name, status, detail in rows:
        if status == "fail":
            failed += 1
        print(f"  {icons.get(status, '[?]'):<7} {name:<{width}}  {detail}")
    return failed
