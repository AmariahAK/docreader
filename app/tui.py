"""Terminal chat UI for the document Q&A engine.

A small Rich-based read-eval-print loop: type a question, see the grounded
answer, a confidence indicator, and citations rendered legibly. Runs the
QAEngine in-process, so no server is required.

Run with:  python -m app.tui
"""

from __future__ import annotations

from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from .corpus import load_documents
from .qa import Answer, QAEngine

_BAR_CELLS = 10
_COMMANDS = "Commands: /help · /quit"


def confidence_style(confidence: float, fallback: bool) -> tuple[str, str]:
    """Map a confidence score to a (color, label) pair for display.

    Non-fallback confidence is always >= the engine's threshold (0.4).
    """
    if fallback:
        return "red", "below threshold"
    if confidence >= 0.7:
        return "green", "grounded"
    return "yellow", "partial match"


def confidence_bar(confidence: float, color: str) -> Text:
    """A 10-cell block bar plus the percentage, colored by `color`."""
    filled = round(max(0.0, min(1.0, confidence)) * _BAR_CELLS)
    bar = "█" * filled + "░" * (_BAR_CELLS - filled)
    return Text(f"{bar} {confidence * 100:.0f}%", style=color)


def render_answer(answer: Answer) -> RenderableType:
    """Compose the panel, confidence line, and citations table for one answer."""
    color, label = confidence_style(answer.confidence, answer.fallback)

    panel = Panel(
        Text(answer.answer),
        title="No answer" if answer.fallback else "Answer",
        border_style=color,
        padding=(1, 2),
    )

    confidence_line = Text.assemble(
        ("Confidence ", "bold"),
        confidence_bar(answer.confidence, color),
        ("  " + label, color),
    )

    parts: list[RenderableType] = [panel, confidence_line]

    if answer.citations:
        table = Table(title="Citations", title_justify="left", expand=True, show_lines=True)
        table.add_column("doc_id", style="cyan", no_wrap=True)
        table.add_column("title", style="magenta", no_wrap=True)
        table.add_column("snippet")
        for citation in answer.citations:
            table.add_row(citation.doc_id, citation.title, citation.snippet)
        parts.append(table)

    return Group(*parts)


def welcome(console: Console, documents: list[dict]) -> None:
    titles = "\n".join(f"  • {doc['title']}" for doc in documents)
    console.print(
        Panel(
            Text.assemble(
                ("Document Q&A — terminal chat\n\n", "bold"),
                ("Ask a question about these documents:\n", ""),
                (titles + "\n\n", "dim"),
                (_COMMANDS, "dim"),
            ),
            border_style="blue",
            padding=(1, 2),
        )
    )


def main() -> None:
    console = Console()
    documents = load_documents()
    engine = QAEngine(documents)
    welcome(console, documents)

    while True:
        try:
            question = Prompt.ask("[bold]you[/]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/]")
            break

        if not question:
            continue
        command = question.lower()
        if command in ("/quit", "/exit"):
            console.print("[dim]Goodbye.[/]")
            break
        if command == "/help":
            console.print(_COMMANDS, style="dim")
            continue

        console.print(render_answer(engine.answer(question)))


if __name__ == "__main__":
    main()
