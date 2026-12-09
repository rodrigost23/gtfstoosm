"""
Console output: logging, per-variant context and the final summary.

Everything goes through one shared :data:`console` (stderr), so log lines are
printed above a live progress bar instead of breaking it.
"""

import logging
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextvars import ContextVar
from typing import TypeVar

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

T = TypeVar("T")

console = Console(stderr=True)

# What the current work is about (e.g. "11 · iksw"), prefixed to every log line
_context: ContextVar[str] = ContextVar("log_context", default="")


class _ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        label = _context.get()
        if label and not getattr(record, "_context_added", False):
            record.msg = f"[{label}] {record.msg}"
            record._context_added = True  # one prefix, even with several handlers
        return True


def contextual(items: Iterable[T], label: Callable[[T], str]) -> Iterator[T]:
    """Iterate `items`, tagging the log lines of each loop body with `label(item)`."""
    for item in items:
        token = _context.set(label(item))
        try:
            yield item
        finally:
            _context.reset(token)


def setup_logging(verbose: bool = False) -> None:
    """
    Log to the shared console: date and time, colored level and message. The
    module and line of each call are shown only with --verbose (which also
    turns on debug messages).
    """
    if not console.is_terminal and console.width < 160:
        # piped or redirected: rich assumes 80 columns and would wrap every line
        console.width = 160

    root = logging.getLogger()
    for old in list(root.handlers):
        if getattr(old, "_gtfstoosm", False):
            root.removeHandler(old)

    handler = RichHandler(
        console=console,
        show_path=verbose,
        log_time_format="%Y-%m-%d %H:%M:%S",
        omit_repeated_times=False,
        markup=False,  # names from the feed can contain [brackets]
        rich_tracebacks=False,
    )
    handler.addFilter(_ContextFilter())
    handler._gtfstoosm = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def print_summary(rows: Sequence[tuple[str, str]], title: str = "Summary") -> None:
    """Print a two-column table (label, value) with the outcome of the run."""
    table = Table(title=title, title_justify="left", show_header=False, box=None)
    table.add_column(style="bold")
    table.add_column()
    for label, value in rows:
        table.add_row(label, value)
    console.print(table)
