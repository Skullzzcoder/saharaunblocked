"""Caption chunking and subtitle writers.

The chunker breaks on natural pauses and sentence endings from the word
timestamps, not on a fixed word count - that is the difference between
captions that read well and captions that fight the speaker.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .logging_setup import get_logger
from .models import Caption, MediaInfo, Segment, Word
from .cutlist import map_to_timeline
from .util import format_timestamp

log = get_logger("subtitles")

_SENTENCE_ENDERS = (".", "?", "!", "…", ":", ";")
_CLAUSE_ENDERS = (",", "—", "-")


def wrap_lines(words: Sequence[str], chars_per_line: int, max_lines: int) -> list[str]:
    """Wrap words into at most ``max_lines`` roughly balanced lines.

    A word longer than the line budget is never split; it simply overflows,
    which is far less ugly than a mid-word break on screen.
    """
    text = " ".join(words).strip()
    if not text:
        return []
    if len(text) <= chars_per_line or max_lines <= 1:
        return [text]

    # Balanced split: prefer the break closest to the middle that keeps every
    # line inside the budget.
    best: list[str] | None = None
    best_cost = float("inf")
    for split in range(1, len(words)):
        head = " ".join(words[:split])
        tail_words = words[split:]
        if len(head) > chars_per_line:
            break
        if max_lines == 2:
            tail = " ".join(tail_words)
            if len(tail) > chars_per_line:
                continue
            cost = abs(len(head) - len(tail))
            if cost < best_cost:
                best_cost = cost
                best = [head, tail]
        else:
            rest = wrap_lines(tail_words, chars_per_line, max_lines - 1)
            if not rest or any(len(line) > chars_per_line for line in rest):
                continue
            cost = abs(len(head) - max(len(line) for line in rest))
            if cost < best_cost:
                best_cost = cost
                best = [head, *rest]
    if best is not None:
        return best

    # Nothing fits cleanly (very long words): greedy fill, then let the last
    # line overflow rather than dropping text.
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and len(candidate) > chars_per_line and len(lines) < max_lines - 1:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return lines[:max_lines]


def chunk_words(
    words: Sequence[Word],
    *,
    chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 6.0,
    min_duration: float = 0.8,
    pause_threshold: float = 0.45,
) -> list[Caption]:
    """Group words into readable captions."""
    if not words:
        return []
    chars_per_line = max(10, int(chars_per_line))
    max_lines = max(1, int(max_lines))
    budget = chars_per_line * max_lines

    captions: list[Caption] = []
    buffer: list[Word] = []

    def flush() -> None:
        if not buffer:
            return
        lines = wrap_lines([w.text for w in buffer], chars_per_line, max_lines)
        if lines:
            captions.append(Caption(buffer[0].start, buffer[-1].end, tuple(lines)))
        buffer.clear()

    for word in words:
        if buffer:
            previous = buffer[-1]
            gap = word.start - previous.end
            pending = len(" ".join(w.text for w in buffer)) + 1 + len(word.text)
            span = word.end - buffer[0].start
            hard_break = previous.text.rstrip().endswith(_SENTENCE_ENDERS)
            if hard_break or gap >= pause_threshold or pending > budget or span > max_duration:
                flush()
        buffer.append(word)
    flush()

    # Stretch captions that are too brief to read, but never over the next one.
    adjusted: list[Caption] = []
    for index, caption in enumerate(captions):
        end = caption.end
        if caption.duration < min_duration:
            limit = captions[index + 1].start if index + 1 < len(captions) else end + min_duration
            end = min(caption.start + min_duration, max(end, min(limit, caption.start + min_duration)))
        adjusted.append(Caption(caption.start, max(end, caption.start + 0.05), caption.lines))

    log.debug("built %d captions from %d words", len(adjusted), len(words))
    return adjusted


def retime_captions(captions: Sequence[Caption], segments: Sequence[Segment]) -> list[Caption]:
    """Map captions from source time onto the cut timeline.

    Captions that land entirely inside a removed region disappear; ones that
    straddle a cut are clipped to the part that survived.
    """
    if not segments:
        return list(captions)
    result: list[Caption] = []
    for caption in captions:
        start = map_to_timeline(segments, caption.start)
        end = map_to_timeline(segments, caption.end)
        if start is None and end is None:
            continue
        if start is None:
            start = map_to_timeline(segments, _first_covered(segments, caption.start, caption.end))
        if end is None:
            end = map_to_timeline(segments, _last_covered(segments, caption.start, caption.end))
        if start is None or end is None or end - start < 0.05:
            continue
        result.append(Caption(start, end, caption.lines))
    return result


def _first_covered(segments: Sequence[Segment], start: float, end: float) -> float:
    for segment in segments:
        if segment.end >= start and segment.start <= end:
            return max(segment.start, start)
    return start


def _last_covered(segments: Sequence[Segment], start: float, end: float) -> float:
    chosen = end
    for segment in segments:
        if segment.start <= end and segment.end >= start:
            chosen = min(segment.end, end)
    return chosen


def render_srt(captions: Sequence[Caption]) -> str:
    """SRT, CRLF-free; every player in use today accepts LF."""
    blocks: list[str] = []
    for index, caption in enumerate(captions, start=1):
        start = format_timestamp(caption.start, sep=",")
        end = format_timestamp(caption.end, sep=",")
        blocks.append(f"{index}\n{start} --> {end}\n{caption.text}\n")
    return "\n".join(blocks)


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def render_ass(
    captions: Sequence[Caption],
    *,
    info: MediaInfo | None = None,
    font: str = "DejaVu Sans",
    font_size: int = 54,
    outline: float = 3.0,
    shadow: float = 2.0,
    margin_v: int = 90,
    primary_colour: str = "&H00FFFFFF",
    outline_colour: str = "&H00000000",
    title: str = "roughcut",
) -> str:
    """Styled ASS: bold sans, thick outline, drop shadow, bottom-centred.

    Font size is scaled against the source height so a 4K export does not end
    up with postage-stamp captions.
    """
    width = info.width if info and info.width else 1920
    height = info.height if info and info.height else 1080
    scale = height / 1080.0 if height else 1.0
    size = max(12, int(round(font_size * scale)))
    margin = max(10, int(round(margin_v * scale)))
    side_margin = max(20, int(round(width * 0.06)))
    outline_scaled = round(outline * scale, 2)
    shadow_scaled = round(shadow * scale, 2)

    header = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        f"Style: Roughcut,{font},{size},{primary_colour},&H000000FF,"
        f"{outline_colour},&H90000000,-1,0,0,0,100,100,0,0,1,"
        f"{outline_scaled},{shadow_scaled},2,{side_margin},{side_margin},{margin},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    events = []
    for caption in captions:
        start = format_timestamp(caption.start, sep=".", hours_digits=1, centiseconds=True)
        end = format_timestamp(caption.end, sep=".", hours_digits=1, centiseconds=True)
        body = "\\N".join(_ass_escape(line) for line in caption.lines)
        events.append(f"Dialogue: 0,{start},{end},Roughcut,,0,0,0,,{body}")
    return "\n".join([*header, *events]) + "\n"


def write_subtitles(
    captions: Sequence[Caption],
    srt_path: Path | None,
    ass_path: Path | None,
    **ass_kwargs,
) -> list[Path]:
    """Convenience wrapper used by the CLI; returns the paths written."""
    from .util import write_text_atomic

    written: list[Path] = []
    if srt_path is not None:
        written.append(write_text_atomic(srt_path, render_srt(captions)))
    if ass_path is not None:
        written.append(write_text_atomic(ass_path, render_ass(captions, **ass_kwargs)))
    return written
