"""Question-answering orchestration.

Ties retrieval together into a grounded answer: select supporting sentences,
compute confidence, decide whether evidence is strong enough, and assemble the
extractive answer with citations. Framework-agnostic so it can be unit-tested
directly.
"""

from __future__ import annotations

from dataclasses import dataclass

from .retrieval import (
    CONFIDENCE_THRESHOLD,
    MAX_CITATIONS,
    RUNNER_UP_RATIO,
    BM25Index,
    chunk_documents,
    tokenize,
)

FALLBACK_MESSAGE = "I could not find enough evidence in the provided documents."


@dataclass(frozen=True)
class Citation:
    doc_id: str
    title: str
    snippet: str


@dataclass(frozen=True)
class Answer:
    answer: str
    citations: list[Citation]
    confidence: float
    fallback: bool


class QAEngine:
    """Answers questions using BM25 retrieval over sentence chunks."""

    def __init__(self, documents: list[dict]) -> None:
        self._index = BM25Index(chunk_documents(documents))

    def answer(self, question: str) -> Answer:
        query_terms = tokenize(question)
        # No content-bearing terms (e.g. "what is the?") -> nothing to ground on.
        if not query_terms:
            return self._fallback(0.0)

        results = self._index.search(query_terms)
        if not results:
            return self._fallback(0.0)

        # Keep the best sentence plus any close runners-up, capped at MAX_CITATIONS.
        top_score = results[0].score
        selected = [
            r for r in results[:MAX_CITATIONS]
            if r.score >= RUNNER_UP_RATIO * top_score
        ]

        confidence = self._confidence(query_terms, selected)
        if confidence < CONFIDENCE_THRESHOLD:
            return self._fallback(confidence)

        answer_text = " ".join(r.chunk.text for r in selected)
        citations = [
            Citation(doc_id=r.chunk.doc_id, title=r.chunk.title, snippet=r.chunk.text)
            for r in selected
        ]
        return Answer(answer_text, citations, confidence, fallback=False)

    def _confidence(self, query_terms: list[str], selected) -> float:
        """IDF-weighted coverage of the query's content terms.

        Each distinct query term is weighted by its IDF, so a rare/informative
        term matters far more than a common one. Confidence is the share of that
        weighted mass covered by the retrieved sentences. Because an unknown term
        carries the maximum IDF, a question whose key term never appears in the
        corpus collapses toward zero and triggers the fallback.
        """
        matched_tokens: set[str] = set()
        for r in selected:
            matched_tokens.update(r.chunk.tokens)

        content_terms = set(query_terms)
        total_weight = sum(self._index.idf(t) for t in content_terms)
        if not total_weight:
            return 0.0
        matched_weight = sum(self._index.idf(t) for t in content_terms & matched_tokens)
        return round(matched_weight / total_weight, 3)

    def _fallback(self, confidence: float) -> Answer:
        return Answer(FALLBACK_MESSAGE, [], confidence, fallback=True)
