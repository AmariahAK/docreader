"""Local retrieval over the document corpus.

This module holds the retrieval logic: tokenization, sentence-level chunking,
and a hand-written BM25 index. It deliberately avoids any external ML library so
the relevance and confidence math is fully visible and reviewable.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

# --- BM25 hyperparameters (standard, well-behaved defaults) ----------------
K1 = 1.5
B = 0.75

# --- Retrieval / confidence tunables ---------------------------------------
# Maximum number of supporting sentences cited in a single answer.
MAX_CITATIONS = 3
# A runner-up sentence is kept only if it scores at least this fraction of the
# top sentence's score, so the answer stays focused on the best evidence.
RUNNER_UP_RATIO = 0.7
# Below this confidence the evidence is judged too weak and we fall back.
CONFIDENCE_THRESHOLD = 0.4

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# Light, hand-picked stop list: articles, prepositions, auxiliaries, wh-words,
# and low-information filler verbs/quantifiers. Domain terms that actually carry
# meaning in this corpus (e.g. "support", "request", "limit") are kept.
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "for",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "how", "what", "when", "where", "who", "why", "which", "whom", "whose",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "i", "you", "we", "they", "he", "she", "it", "this", "that", "these",
    "those", "with", "as", "at", "by", "from", "into", "within", "than",
    "then", "there", "here", "long", "many", "much", "more", "most", "after",
    "before", "your", "our", "their", "my", "me", "us", "them", "have", "has",
    "had", "get", "gets", "got", "about", "any", "all", "some", "no", "not",
    "take", "takes", "taken", "taking", "happen", "happens", "happened",
    "include", "includes", "included", "use", "uses", "used", "need", "needs",
    "want", "wants", "per", "through", "unless", "above", "up", "out", "over",
    "under",
})


def _normalize(token: str) -> str:
    """Conservative singularization so query and document forms align.

    refunds -> refund, members -> member, policies -> policy. The double-"s"
    guard protects words like "business" and "access".
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, split on alphanumerics, drop stopwords, singularize."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        norm = _normalize(raw)
        if norm in _STOPWORDS:
            continue
        tokens.append(norm)
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split a document body into trimmed, non-empty sentences."""
    return [part.strip() for part in _SENTENCE_RE.split(text.strip()) if part.strip()]


@dataclass(frozen=True)
class Chunk:
    """One sentence-level unit of retrieval.

    `text` is the verbatim sentence, reused as both the answer fragment and the
    citation snippet, which guarantees answers are grounded in the source.
    """

    doc_id: str
    title: str
    text: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


def chunk_documents(documents: list[dict]) -> list[Chunk]:
    """Turn raw documents into sentence-level chunks ready for indexing.

    Title tokens are folded into every chunk of a document: the title describes
    all of its sentences and is genuine retrieval signal (e.g. the word "rate"
    lives only in the "API Rate Limits" title, not the body). The citation
    `text` stays the verbatim sentence, so answers remain clean.
    """
    chunks: list[Chunk] = []
    for doc in documents:
        title_tokens = tokenize(doc["title"])
        for sentence in split_sentences(doc["content"]):
            chunks.append(
                Chunk(
                    doc_id=doc["id"],
                    title=doc["title"],
                    text=sentence,
                    tokens=tuple(title_tokens + tokenize(sentence)),
                )
            )
    return chunks


class BM25Index:
    """A small BM25 index built over sentence chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._term_freqs = [Counter(chunk.tokens) for chunk in chunks]
        self._lengths = [len(chunk.tokens) for chunk in chunks]
        self._n = len(chunks)
        self._avgdl = sum(self._lengths) / self._n if self._n else 0.0

        doc_freq: dict[str, int] = {}
        for term_freq in self._term_freqs:
            for term in term_freq:
                doc_freq[term] = doc_freq.get(term, 0) + 1
        self._idf = {term: self._idf_for(df) for term, df in doc_freq.items()}
        # A query term absent from the corpus is treated as df = 0, i.e. rarer
        # (more informative) than anything actually seen. This makes an unknown
        # key term such as "sso" weigh heavily against the confidence score.
        self._unknown_idf = self._idf_for(0)

    def _idf_for(self, df: int) -> float:
        return math.log(1 + (self._n - df + 0.5) / (df + 0.5))

    def idf(self, term: str) -> float:
        """IDF of a term, falling back to the unknown-term weight if unseen."""
        return self._idf.get(term, self._unknown_idf)

    def _score_chunk(self, index: int, query_terms: list[str]) -> float:
        term_freq = self._term_freqs[index]
        length = self._lengths[index]
        score = 0.0
        for term in query_terms:
            freq = term_freq.get(term, 0)
            if not freq:
                continue
            idf = self._idf.get(term, 0.0)  # unseen terms cannot match any chunk
            denom = freq + K1 * (1 - B + B * length / self._avgdl)
            score += idf * (freq * (K1 + 1)) / denom
        return score

    def search(self, query_terms: list[str]) -> list[ScoredChunk]:
        """Return chunks scoring above zero, highest first."""
        scored = [
            ScoredChunk(chunk, self._score_chunk(i, query_terms))
            for i, chunk in enumerate(self._chunks)
        ]
        scored = [s for s in scored if s.score > 0.0]
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored
