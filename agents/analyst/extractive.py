"""Extractive answering: build an answer only from sentences in the evidence.

Every sentence in the answer is copied verbatim from a retrieved passage and
carries its citation, so the answer cannot contain invented facts. This is the
classic extractive-summarization approach and a hallucination-free baseline
for retrieval-augmented generation.
"""

from __future__ import annotations

import math
import re

from agents.schemas import Finding
from tools.search.bm25 import tokenize

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(\"'])")
DOCSTRING = re.compile(r'"""(.*?)"""', re.DOTALL)
CODE_LIKE = re.compile(
    r"^\s*(from |import |def |class |return |python |pip |npm |\$ |>>>|@|\{|\}|\[|\])"
)
MIN_CHARS, MAX_CHARS = 30, 400


def _prose_units(finding: Finding) -> list[str]:
    """Turn a passage into readable sentences, skipping code and commands."""
    text = finding.excerpt
    if finding.source.endswith(".py"):
        docstrings = DOCSTRING.findall(text)
        if not docstrings and finding.title.endswith("(module)"):
            docstrings = [text]
        text = "\n\n".join(docstrings)
    units: list[str] = []
    paragraph: list[str] = []
    in_fence = False

    def flush() -> None:
        if paragraph:
            units.extend(SENTENCE_BOUNDARY.split(" ".join(paragraph)))
            paragraph.clear()

    raw_lines = text.splitlines()
    for index, raw in enumerate(raw_lines):
        line = raw.strip()
        following = raw_lines[index + 1].strip() if index + 1 < len(raw_lines) else ""
        if line.startswith("```"):
            in_fence = not in_fence
            flush()
            continue
        if in_fence or not line:
            flush()
            continue
        if line.startswith("|"):
            flush()
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            is_header = following.startswith("|") and set(following) <= set("|-: ")
            # Keep data rows with real text; skip separators and header rows.
            if not is_header and any(len(cell) >= 25 for cell in cells):
                units.append(" — ".join(cell for cell in cells if cell))
            continue
        bullet = re.match(r"^([-*+]|\d+[.)])\s+(.*)", line)
        if bullet:
            flush()
            units.append(bullet.group(2))
            continue
        paragraph.append(line.lstrip("> "))
    flush()
    return [unit.strip() for unit in units if unit.strip()]


def _is_readable(sentence: str) -> bool:
    if not MIN_CHARS <= len(sentence) <= MAX_CHARS or CODE_LIKE.match(sentence):
        return False
    letters = sum(character.isalpha() for character in sentence)
    return letters / len(sentence) > 0.55 and " " in sentence


def extract_answer(
    findings: list[Finding], max_sentences: int = 5, top_passages: int = 4
) -> list[str]:
    """Pick the sentences that best cover the query, in reading order."""
    query_terms = set(findings[0].query_terms) if findings else set()
    pool: list[tuple[int, int, str, Finding, set[str]]] = []
    for rank, finding in enumerate(findings[:top_passages]):
        for position, sentence in enumerate(_prose_units(finding)):
            if not _is_readable(sentence):
                continue
            matched = query_terms & set(tokenize(sentence))
            if query_terms and not matched:
                continue
            pool.append((rank, position, sentence, finding, matched))

    # Rare query terms are more specific ("lora" beats "fine"), so weight each
    # term by its inverse frequency across the candidate sentences.
    # Terms that almost always appear together ("fine" + "tuning") form one
    # concept and should not count twice.
    occurrences = {
        term: {index for index, item in enumerate(pool) if term in item[4]}
        for term in query_terms
    }
    concept: dict[str, str] = {}
    for term in sorted(query_terms, key=lambda t: -len(occurrences[t])):
        for leader in set(concept.values()):
            union = occurrences[term] | occurrences[leader]
            if union and len(occurrences[term] & occurrences[leader]) / len(union) >= 0.75:
                concept[term] = leader
                break
        else:
            concept[term] = term
    weight = {
        term: math.log(1 + len(pool) / (1 + len(occurrences[term]))) for term in query_terms
    }
    candidates: list[tuple[float, int, int, str, Finding]] = []
    for rank, position, sentence, finding, matched in pool:
        best_per_concept: dict[str, float] = {}
        for term in matched:
            leader = concept[term]
            best_per_concept[leader] = max(best_per_concept.get(leader, 0.0), weight[term])
        # Cover specific concepts first; earlier passages and sentences break ties.
        score = sum(best_per_concept.values()) + 1.0 / (1 + rank) + 0.5 / (1 + position)
        candidates.append((score, rank, position, sentence, finding))

    chosen: list[tuple[int, int, str, Finding]] = []
    seen: set[str] = set()
    for _, rank, position, sentence, finding in sorted(candidates, key=lambda item: -item[0]):
        key = re.sub(r"\W+", " ", sentence.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        chosen.append((rank, position, sentence, finding))
        if len(chosen) == max_sentences:
            break
    chosen.sort(key=lambda item: (item[0], item[1]))
    return [
        f"{sentence.rstrip()} [`{finding.reference}`]" for _, _, sentence, finding in chosen
    ]
