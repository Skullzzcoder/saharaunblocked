"""Retake detection: the same sentence said twice, close together.

Flag only. The earlier instance is the candidate cut, because the second take
is almost always the keeper - but "almost always" is why this never removes
anything on its own.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Sequence

from .fillers import normalise_token
from .logging_setup import get_logger
from .models import FlaggedCut, Transcript, Word

log = get_logger("retakes")

_SENTENCE_ENDERS = (".", "?", "!", "…")


class Phrase:
    """A sentence-sized unit of speech with its source timing."""

    __slots__ = ("start", "end", "text", "tokens")

    def __init__(self, start: float, end: float, text: str, tokens: tuple[str, ...]) -> None:
        self.start = start
        self.end = end
        self.text = text
        self.tokens = tokens

    @property
    def word_count(self) -> int:
        return len(self.tokens)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Phrase({self.start:.2f}-{self.end:.2f}, {self.text!r})"


def _flush(buffer: list[Word]) -> Phrase | None:
    if not buffer:
        return None
    text = " ".join(w.text for w in buffer).strip()
    tokens = tuple(t for t in (normalise_token(w.text) for w in buffer) if t)
    if not tokens:
        return None
    return Phrase(buffer[0].start, buffer[-1].end, text, tokens)


def phrases_from_words(words: Sequence[Word], *, max_words: int = 30) -> list[Phrase]:
    """Split a word stream into sentences on punctuation, capped at max_words."""
    phrases: list[Phrase] = []
    buffer: list[Word] = []
    for word in words:
        buffer.append(word)
        ends_sentence = word.text.rstrip().endswith(_SENTENCE_ENDERS)
        if ends_sentence or len(buffer) >= max_words:
            phrase = _flush(buffer)
            if phrase is not None:
                phrases.append(phrase)
            buffer = []
    phrase = _flush(buffer)
    if phrase is not None:
        phrases.append(phrase)
    return phrases


def phrases_from_transcript(transcript: Transcript, *, max_words: int = 30) -> list[Phrase]:
    """Prefer word timings; fall back to segment timings when words are absent."""
    words = transcript.words
    if words:
        return phrases_from_words(words, max_words=max_words)
    phrases: list[Phrase] = []
    for segment in transcript.segments:
        tokens = tuple(t for t in normalise_token(segment.text).split() if t)
        if tokens:
            phrases.append(Phrase(segment.start, segment.end, segment.text.strip(), tokens))
    return phrases


def similarity(left: Sequence[str], right: Sequence[str]) -> float:
    """Fuzzy similarity of two token sequences, 0.0 - 1.0."""
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, list(left), list(right), autojunk=False).ratio()


def find_retakes(
    transcript: Transcript,
    *,
    window: float = 30.0,
    threshold: float = 0.86,
    min_words: int = 4,
    padding: float = 0.0,
) -> list[FlaggedCut]:
    """Flag the earlier instance of any phrase repeated inside ``window``.

    Each earlier phrase is flagged at most once, against its best match.
    """
    if window <= 0 or threshold <= 0:
        return []

    phrases = [p for p in phrases_from_transcript(transcript) if p.word_count >= min_words]
    flagged: list[FlaggedCut] = []

    for index, earlier in enumerate(phrases):
        best_score = 0.0
        best_match: Phrase | None = None
        for later in phrases[index + 1:]:
            if later.start - earlier.end > window:
                break
            score = similarity(earlier.tokens, later.tokens)
            if score > best_score:
                best_score = score
                best_match = later
        if best_match is None or best_score < threshold:
            continue
        flagged.append(
            FlaggedCut(
                start=max(0.0, earlier.start - padding),
                end=earlier.end + padding,
                kind="retake",
                text=earlier.text,
                score=best_score,
                note=(
                    f"repeated at {best_match.start:.2f}s "
                    f"({best_score * 100:.0f}% match): {best_match.text[:80]}"
                ),
            )
        )

    log.debug("flagged %d retake candidates (window=%.1fs threshold=%.2f)",
              len(flagged), window, threshold)
    return flagged
