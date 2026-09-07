"""Shared fixtures. Everything here is synthetic - no media files, no ffmpeg."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from roughcut.models import (  # noqa: E402
    Cutlist,
    MediaInfo,
    Segment,
    SilenceSpan,
    Transcript,
    TranscriptSegment,
    Word,
)


def make_media(
    *,
    duration: float = 60.0,
    fps: str = "30000/1001",
    width: int = 1920,
    height: int = 1080,
    has_video: bool = True,
    path: str = "/tmp/talk.mp4",
) -> MediaInfo:
    return MediaInfo(
        path=path,
        duration=duration,
        size_bytes=1_000_000,
        container="mov,mp4,m4a,3gp,3g2,mj2",
        has_video=has_video,
        has_audio=True,
        width=width if has_video else 0,
        height=height if has_video else 0,
        video_codec="h264" if has_video else "",
        pix_fmt="yuv420p" if has_video else "",
        r_frame_rate=fps if has_video else "",
        avg_frame_rate=fps if has_video else "",
        audio_codec="aac",
        audio_channels=2,
        audio_sample_rate=48000,
        audio_layout="stereo",
    )


def make_words(text: str, *, start: float = 0.0, word_duration: float = 0.3,
               gap: float = 0.05) -> list[Word]:
    """Evenly spaced words, one per whitespace-separated token."""
    words: list[Word] = []
    cursor = start
    for token in text.split():
        words.append(Word(start=cursor, end=cursor + word_duration, text=token))
        cursor += word_duration + gap
    return words


def make_transcript(*phrases: tuple[float, str], word_duration: float = 0.3,
                    gap: float = 0.05) -> Transcript:
    """Build a transcript from (start_time, text) pairs."""
    segments: list[TranscriptSegment] = []
    for start, text in phrases:
        words = make_words(text, start=start, word_duration=word_duration, gap=gap)
        segments.append(
            TranscriptSegment(start=words[0].start, end=words[-1].end,
                              text=text, words=words)
        )
    return Transcript(segments=segments, language="en", language_probability=0.99,
                      model="small", duration=segments[-1].end if segments else 0.0)


def make_cutlist(segments: list[Segment], *, media: MediaInfo | None = None,
                 optional=()) -> Cutlist:
    info = media or make_media()
    return Cutlist(source=info.path, media=info, segments=segments,
                   optional_cuts=list(optional))


@pytest.fixture
def media() -> MediaInfo:
    return make_media()


@pytest.fixture
def silences() -> list[SilenceSpan]:
    return [
        SilenceSpan(2.0, 5.0),    # long: cut
        SilenceSpan(9.0, 9.4),    # short: keep
        SilenceSpan(20.0, 24.0),  # long: cut
    ]
