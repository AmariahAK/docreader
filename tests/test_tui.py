"""Tests for the TUI's pure rendering helpers (the loop itself is interactive)."""

from __future__ import annotations

from app.qa import Answer, Citation
from app.tui import confidence_style, render_answer


def test_confidence_style_thresholds():
    assert confidence_style(0.35, fallback=True)[0] == "red"
    assert confidence_style(0.9, fallback=False)[0] == "green"
    assert confidence_style(0.5, fallback=False)[0] == "yellow"


def test_render_answer_with_citations():
    answer = Answer(
        answer="Refunds are processed within 5 business days after approval.",
        citations=[Citation("doc_1", "Refund Policy", "Refunds are processed within 5 business days after approval.")],
        confidence=1.0,
        fallback=False,
    )
    rendered = render_answer(answer)
    assert rendered.renderables  # panel + confidence line + citations table


def test_render_answer_fallback_has_no_table():
    answer = Answer(
        answer="I could not find enough evidence in the provided documents.",
        citations=[],
        confidence=0.349,
        fallback=True,
    )
    rendered = render_answer(answer)
    assert len(rendered.renderables) == 2  # panel + confidence line, no citations
