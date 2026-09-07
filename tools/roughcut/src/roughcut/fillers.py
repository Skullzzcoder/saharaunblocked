"""Filler-word detection. Pure functions over transcript words.

Fillers are *flagged*, never removed. The list is configurable because every
speaker has their own tic.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

from .logging_setup import get_logger
from .models import FlaggedCut, Word

log = get_logger("fillers")

# Words that are genuinely ambiguous: "like" is a filler in "it's like, huge"
# and a verb in "I like it". Those get a lower score and a warning note so the
# editor knows to listen before cutting.
AMBIGUOUS = frozenset({
    "like", "basically", "literally", "actually", "right", "so", "well",
    "i mean", "sort of", "kind of", "you know",
})

_PUNCT_RE = re.compile(r"[^\w\s']", flags=re.UNICODE)


def normalise_token(text: str) -> str:
    """Lowercase, strip punctuation and smart quotes, collapse whitespace."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    folded = folded.replace("’", "'").replace("‘", "'")
    folded = _PUNCT_RE.sub(" ", folded)
    return " ".join(folded.split())


def normalise_phrase(text: str) -> tuple[str, ...]:
    return tuple(normalise_token(text).split())


def prepare_filler_phrases(fillers: Iterable[str]) -> list[tuple[str, ...]]:
    """Normalise and de-duplicate the configured filler list, longest first."""
    phrases: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for raw in fillers:
        phrase = normalise_phrase(raw)
        if not phrase or phrase in seen:
            continue
        seen.add(phrase)
        phrases.append(phrase)
    phrases.sort(key=len, reverse=True)
    return phrases


def find_fillers(
    words: Sequence[Word],
    fillers: Iterable[str],
    *,
    padding: float = 0.0,
) -> list[FlaggedCut]:
    """Flag every filler occurrence as an OPTIONAL cut.

    Matching is greedy and longest-first, so "you know" wins over "know".
    """
    phrases = prepare_filler_phrases(fillers)
    if not phrases or not words:
        return []

    tokens = [normalise_token(w.text) for w in words]
    flagged: list[FlaggedCut] = []
    index = 0
    while index < len(words):
        matched = False
        for phrase in phrases:
            size = len(phrase)
            if index + size > len(words):
                continue
            if tuple(tokens[index:index + size]) != phrase:
                continue
            span_words = words[index:index + size]
            text = " ".join(w.text for w in span_words).strip()
            joined = " ".join(phrase)
            ambiguous = joined in AMBIGUOUS
            flagged.append(
                FlaggedCut(
                    start=max(0.0, span_words[0].start - padding),
                    end=span_words[-1].end + padding,
                    kind="filler",
                    text=text,
                    score=0.5 if ambiguous else 0.9,
                    note="ambiguous - listen before cutting" if ambiguous else "",
                )
            )
            index += size
            matched = True
            break
        if not matched:
            index += 1

    log.debug("flagged %d filler occurrences", len(flagged))
    return flagged


def summarise_fillers(flagged: Sequence[FlaggedCut]) -> list[tuple[str, int, float]]:
    """(text, count, total seconds) per distinct filler, most frequent first."""
    buckets: dict[str, list[float]] = {}
    for cut in flagged:
        key = normalise_token(cut.text) or cut.text
        buckets.setdefault(key, []).append(cut.duration)
    rows = [(key, len(values), sum(values)) for key, values in buckets.items()]
    rows.sort(key=lambda row: (-row[1], row[0]))
    return rows
