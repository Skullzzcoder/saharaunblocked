"""Cutlist construction. Pure functions - no ffmpeg, no I/O, no globals.

This is the module worth trusting, so it is the module with the tests. Every
function takes plain numbers and dataclasses and returns new dataclasses.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .errors import UserError
from .logging_setup import get_logger
from .models import Segment, SilenceSpan

log = get_logger("cutlist")

TOL = 1e-6

Span = tuple[float, float]


def _sorted_spans(spans: Iterable[Span]) -> list[Span]:
    return sorted(((float(a), float(b)) for a, b in spans if b - a > TOL), key=lambda s: s[0])


def merge_spans(spans: Iterable[Span], *, gap: float = 0.0) -> list[Span]:
    """Union of spans, joining any pair separated by ``gap`` or less."""
    ordered = _sorted_spans(spans)
    if not ordered:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start - last_end <= gap + TOL:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def invert_spans(spans: Iterable[Span], bounds: Span) -> list[Span]:
    """Everything inside ``bounds`` that the given spans do not cover."""
    low, high = bounds
    if high - low <= TOL:
        return []
    result: list[Span] = []
    cursor = low
    for start, end in merge_spans(spans):
        if end <= low or start >= high:
            continue
        start = max(start, low)
        end = min(end, high)
        if start - cursor > TOL:
            result.append((cursor, start))
        cursor = max(cursor, end)
    if high - cursor > TOL:
        result.append((cursor, high))
    return result


def silence_to_cut_spans(
    silences: Sequence[SilenceSpan],
    *,
    max_silence: float,
    padding: float,
    bounds: Span | None = None,
) -> list[Span]:
    """Convert detected silences into the regions that will actually be removed.

    Only silences longer than ``max_silence`` are candidates, and each is shrunk
    by ``padding`` on both sides so the cut never clips the breath or the first
    consonant of the next word.

    Padding exists to protect adjacent speech. Silence that runs to the very
    start or end of ``bounds`` has no speech on the outer side, so no padding is
    kept there - otherwise every file with a quiet intro gains a stray
    fifth-of-a-second clip of nothing at the head of the timeline.
    """
    if max_silence < 0:
        raise UserError("--max-silence cannot be negative")
    if padding < 0:
        raise UserError("--padding cannot be negative")

    low, high = bounds if bounds is not None else (None, None)
    cuts: list[Span] = []
    for span in silences:
        if span.duration <= max_silence + TOL:
            continue
        start = span.start + padding
        end = span.end - padding
        if low is not None and span.start <= low + TOL:
            start = min(span.start, low)
        if high is not None and span.end >= high - TOL:
            end = max(span.end, high)
        if end - start > TOL:
            cuts.append((start, end))
    return merge_spans(cuts)


def merge_close_segments(segments: Sequence[Segment], min_gap: float) -> list[Segment]:
    """Re-join kept segments separated by less than ``min_gap``.

    A pile of 100 ms removals reads as a stutter, not an edit. Rejoining them
    restores the original audio across the gap.
    """
    if min_gap <= 0 or not segments:
        return list(segments)
    ordered = sorted(segments, key=lambda s: s.start)
    merged = [ordered[0]]
    for segment in ordered[1:]:
        previous = merged[-1]
        if segment.start - previous.end < min_gap - TOL:
            merged[-1] = Segment(previous.start, max(previous.end, segment.end), previous.label)
        else:
            merged.append(segment)
    return merged


def drop_short_segments(segments: Sequence[Segment], min_clip: float) -> list[Segment]:
    """Remove slivers that no editor wants on a timeline."""
    if min_clip <= 0:
        return list(segments)
    kept = [s for s in segments if s.duration >= min_clip - TOL]
    dropped = len(segments) - len(kept)
    if dropped:
        log.debug("dropped %d segment(s) shorter than %.3fs", dropped, min_clip)
    return kept


def build_segments(
    duration: float,
    silences: Sequence[SilenceSpan],
    *,
    max_silence: float = 0.6,
    padding: float = 0.15,
    min_gap: float = 0.25,
    min_clip: float = 0.4,
    head_trim: float = 0.0,
    tail_trim: float = 0.0,
) -> list[Segment]:
    """Build the kept-segment list from detected silence.

    Order of operations matters and is deliberate:
      1. restrict to the working range (head/tail trim),
      2. turn long silences into padded cut regions,
      3. keep the complement,
      4. merge segments that ended up too close together,
      5. drop anything still shorter than ``min_clip``.
    """
    if duration <= 0:
        raise UserError("media duration must be positive")
    if head_trim < 0 or tail_trim < 0:
        raise UserError("--head-trim and --tail-trim cannot be negative")

    low = min(head_trim, duration)
    high = max(low, duration - tail_trim)
    if high - low <= TOL:
        raise UserError(
            f"head/tail trim removes the entire {duration:.2f}s source "
            f"(head={head_trim}, tail={tail_trim})"
        )

    cut_spans = silence_to_cut_spans(silences, max_silence=max_silence,
                                     padding=padding, bounds=(low, high))
    kept_spans = invert_spans(cut_spans, (low, high))
    segments = [Segment(start, end) for start, end in kept_spans]
    segments = merge_close_segments(segments, min_gap)
    segments = drop_short_segments(segments, min_clip)

    log.debug(
        "built %d segments from %d silences (max_silence=%.2f padding=%.2f "
        "min_gap=%.2f min_clip=%.2f)",
        len(segments), len(silences), max_silence, padding, min_gap, min_clip,
    )
    return segments


def snap_segments(segments: Sequence[Segment], fps: float) -> list[Segment]:
    """Quantise every boundary to a frame so NLE imports land exactly."""
    if fps <= 0:
        return list(segments)
    snapped: list[Segment] = []
    for segment in segments:
        start = round(segment.start * fps) / fps
        end = round(segment.end * fps) / fps
        if end - start > TOL:
            snapped.append(Segment(start, end, segment.label))
    return snapped


def timeline_offsets(segments: Sequence[Segment]) -> list[float]:
    """Start time of each segment on the assembled timeline."""
    offsets: list[float] = []
    cursor = 0.0
    for segment in segments:
        offsets.append(cursor)
        cursor += segment.duration
    return offsets


def map_to_timeline(segments: Sequence[Segment], moment: float) -> float | None:
    """Convert a source timestamp into a timeline timestamp.

    Returns None when the moment falls inside a removed region.
    """
    cursor = 0.0
    for segment in segments:
        if segment.start - TOL <= moment <= segment.end + TOL:
            return cursor + max(0.0, moment - segment.start)
        cursor += segment.duration
    return None


def spans_between(segments: Sequence[Segment], duration: float) -> list[Span]:
    """The regions that were removed - handy for reporting and thumbnails."""
    return invert_spans([(s.start, s.end) for s in segments], (0.0, duration))


def cut_points(segments: Sequence[Segment]) -> list[float]:
    """Source timestamps where an edit happens, for thumbnail avoidance."""
    points: list[float] = []
    for segment in segments:
        points.append(segment.start)
        points.append(segment.end)
    return sorted(set(points))


def validate_segments(segments: Sequence[Segment], duration: float) -> None:
    """Sanity-check a hand-edited cutlist before it is used for anything."""
    if not segments:
        raise UserError(
            "the cutlist contains no segments",
            hint="loosen the settings: raise --max-silence, lower --min-clip, or "
                 "relax --silence-threshold",
        )
    previous_end = -1.0
    for index, segment in enumerate(segments):
        if segment.duration <= TOL:
            raise UserError(f"segment {index} has zero length: {segment}")
        if segment.start < -TOL:
            raise UserError(f"segment {index} starts before zero: {segment.start}")
        if segment.end > duration + 0.5:
            raise UserError(
                f"segment {index} ends at {segment.end:.3f}s, past the "
                f"{duration:.3f}s source"
            )
        if segment.start < previous_end - TOL:
            raise UserError(
                f"segment {index} overlaps the previous one "
                f"({segment.start:.3f} < {previous_end:.3f})"
            )
        previous_end = segment.end
