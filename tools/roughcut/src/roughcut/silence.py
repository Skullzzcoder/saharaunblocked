"""Silence detection via ffmpeg's silencedetect filter."""

from __future__ import annotations

import re
from pathlib import Path

from .errors import UserError
from .ffmpeg import Toolchain, run_with_progress
from .logging_setup import get_logger
from .models import SilenceSpan

log = get_logger("silence")

_START_RE = re.compile(r"silence_start:\s*(-?[0-9]*\.?[0-9]+)")
_END_RE = re.compile(r"silence_end:\s*(-?[0-9]*\.?[0-9]+)")


def normalise_threshold(value: str | float) -> str:
    """Accept '-32dB', '-32', -32, or a linear '0.02' and return an ffmpeg noise value."""
    if isinstance(value, (int, float)):
        return f"{float(value)}dB"
    text = str(value).strip()
    if not text:
        raise UserError("silence threshold is empty")
    lowered = text.lower()
    if lowered.endswith("db"):
        body = text[:-2].strip()
        try:
            return f"{float(body)}dB"
        except ValueError as exc:
            raise UserError(f"bad silence threshold: {value!r}") from exc
    try:
        number = float(text)
    except ValueError as exc:
        raise UserError(
            f"bad silence threshold: {value!r}",
            hint="use a dB value like -32dB, or a linear amplitude like 0.02",
        ) from exc
    # A bare positive number below 1 is a linear amplitude; anything else is dB.
    if 0 < number < 1:
        return str(number)
    return f"{number}dB"


def parse_silencedetect(stderr: str, duration: float) -> list[SilenceSpan]:
    """Turn silencedetect's stderr chatter into spans.

    A trailing ``silence_start`` with no matching ``silence_end`` means the file
    ends in silence; it is closed at the media duration.
    """
    spans: list[SilenceSpan] = []
    pending: float | None = None
    for line in stderr.splitlines():
        if "silencedetect" not in line and "silence_" not in line:
            continue
        start_match = _START_RE.search(line)
        if start_match:
            pending = max(0.0, float(start_match.group(1)))
        end_match = _END_RE.search(line)
        if end_match:
            end = min(duration, float(end_match.group(1)))
            start = pending if pending is not None else 0.0
            if end > start:
                spans.append(SilenceSpan(start=start, end=end))
            pending = None
    if pending is not None and duration > pending:
        spans.append(SilenceSpan(start=pending, end=duration))
    spans.sort(key=lambda s: s.start)
    return spans


def detect_silence(
    tools: Toolchain,
    path: Path,
    *,
    duration: float,
    threshold: str | float = "-32dB",
    min_duration: float = 0.35,
    show_progress: bool = True,
) -> list[SilenceSpan]:
    """Run silencedetect over the audio track and return the quiet spans."""
    if min_duration <= 0:
        raise UserError("--min-silence must be greater than zero")
    noise = normalise_threshold(threshold)
    args = [
        "-i", str(path),
        "-map", "0:a:0",
        "-af", f"silencedetect=noise={noise}:d={min_duration}",
        "-f", "null", "-",
    ]
    log.info("detecting silence (threshold=%s, min duration=%.2fs)", noise, min_duration)
    stderr = run_with_progress(
        tools, args,
        total_duration=duration,
        label="silence  ",
        context=f"silence detection on {path.name}",
        show_progress=show_progress,
        # silencedetect reports through the log at info level, so the default
        # "error" verbosity would throw away every result.
        loglevel="info",
    )
    spans = parse_silencedetect(stderr, duration)
    quiet = sum(s.duration for s in spans)
    log.info("found %d silent spans totalling %.1fs (%.0f%% of the file)",
             len(spans), quiet, 100.0 * quiet / duration if duration else 0.0)
    return spans
