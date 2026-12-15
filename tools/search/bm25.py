"""Dependency-free Okapi BM25 ranking (Robertson & Zaragoza, 2009).

BM25 is the standard lexical retriever behind search engines and the usual
first-stage / hybrid component in retrieval-augmented generation (RAG). It
rewards rare query terms (IDF) and normalizes for document length, unlike raw
keyword counting.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*")
CAMEL_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have having he her here hers him his how i if
    in into is it its itself just me more most my no nor not now of off on once only
    or other our out over own please read same she should so some such summarize than
    that the their them then there these they this those through to too under until
    up very was we were what when where which while who whom why will with would you
    your""".split()
)
# Instruction words describe the task, not its topic ("research X and save a report").
TASK_WORDS = frozenset(
    """analyze analyse answer describe evidence explain explore find give investigate
    list look project report research run runs save search show summarise summary tell work
    works workspace write""".split()
)


def normalize_token(token: str) -> str:
    """Light suffix stemming applied to queries and documents alike.

    'tokens'/'token', 'resumed'/'resume'/'resuming', and 'saved'/'save' all map
    to one form. The stems need not be real words, only consistent.
    """
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-word characters, drop stopwords, and stem."""
    tokens: list[str] = []
    for raw in TOKEN_PATTERN.findall(text):
        pieces = [piece for chunk in re.split(r"[_-]", raw) for piece in CAMEL_PART.findall(chunk)]
        parts = [raw.lower()]
        if len(pieces) > 1:
            parts += [piece.lower() for piece in pieces]
        for token in parts:
            if len(token) >= 2 and token not in STOPWORDS and token not in TASK_WORDS:
                tokens.append(normalize_token(token))
    return tokens


@dataclass
class BM25Index:
    """In-memory BM25 index over pre-tokenized documents."""

    documents: Sequence[Sequence[str]]
    k1: float = 1.5
    b: float = 0.75
    _frequencies: list[Counter[str]] = field(init=False, repr=False)
    _idf: dict[str, float] = field(init=False, repr=False)
    _lengths: list[int] = field(init=False, repr=False)
    _average_length: float = field(init=False, repr=False)
    document_frequency: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._frequencies = [Counter(document) for document in self.documents]
        self._lengths = [len(document) for document in self.documents]
        self._average_length = (
            sum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        )
        document_frequency: Counter[str] = Counter()
        for frequencies in self._frequencies:
            document_frequency.update(frequencies.keys())
        self.document_frequency = dict(document_frequency)
        total = len(self.documents)
        # BM25+ style IDF that stays positive for very common terms.
        self._idf = {
            term: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }

    def score(self, query_terms: Sequence[str], index: int) -> float:
        frequencies = self._frequencies[index]
        length_ratio = (
            self._lengths[index] / self._average_length if self._average_length else 0.0
        )
        total = 0.0
        for term in set(query_terms):
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            numerator = frequency * (self.k1 + 1.0)
            denominator = frequency + self.k1 * (1.0 - self.b + self.b * length_ratio)
            total += self._idf[term] * numerator / denominator
        return total

    def search(self, query_terms: Sequence[str], top_k: int = 10) -> list[tuple[int, float]]:
        """Return (document index, score) pairs for the best positive matches."""
        if not query_terms:
            return []
        scored = (
            (index, self.score(query_terms, index)) for index in range(len(self.documents))
        )
        ranked = sorted((pair for pair in scored if pair[1] > 0), key=lambda p: -p[1])
        return ranked[:top_k]


def edit_distance(first: str, second: str, limit: int) -> int:
    """Levenshtein distance, returning ``limit + 1`` once it is exceeded."""
    if abs(len(first) - len(second)) > limit:
        return limit + 1
    previous = list(range(len(second) + 1))
    for row, left in enumerate(first, start=1):
        current = [row]
        for column, right in enumerate(second, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (left != right),
                )
            )
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def correct_terms(
    terms: Sequence[str], document_frequency: dict[str, int]
) -> list[str]:
    """Replace unknown query terms with the most common close spelling.

    "llora" -> "lora", "tokenzier" -> "tokenizer". Terms already in the
    vocabulary, and short terms where a typo is ambiguous, are kept as is.
    """
    corrected: list[str] = []
    for term in terms:
        own_frequency = document_frequency.get(term, 0)
        if own_frequency >= 10 or len(term) < 4 or term.isdigit():
            corrected.append(term)
            continue
        limit = 1 if len(term) < 8 else 2
        best: tuple[int, int, str] | None = None
        for candidate, frequency in document_frequency.items():
            if abs(len(candidate) - len(term)) > limit or candidate[0] != term[0]:
                continue
            # A rare spelling yields only to a clearly more common neighbour.
            if candidate == term or frequency < max(3, 5 * own_frequency):
                continue
            distance = edit_distance(term, candidate, limit)
            if distance <= limit:
                key = (distance, -frequency, candidate)
                if best is None or key < best:
                    best = key
        corrected.append(best[2] if best else term)
    return corrected
