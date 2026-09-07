"""Dataclasses for everything that crosses a module or file boundary.

Every model round-trips through ``to_dict`` / ``from_dict`` so the on-disk
JSON is exactly what the code operates on - the cutlist is meant to be opened
in a text editor and hand-corrected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Sequence

from .util import parse_rate

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class MediaInfo:
    """Everything ffprobe told us about the source file."""

    path: str
    duration: float
    size_bytes: int
    container: str
    has_video: bool
    has_audio: bool
    width: int = 0
    height: int = 0
    video_codec: str = ""
    pix_fmt: str = ""
    r_frame_rate: str = ""
    avg_frame_rate: str = ""
    variable_frame_rate: bool = False
    audio_codec: str = ""
    audio_channels: int = 0
    audio_sample_rate: int = 0
    audio_layout: str = ""
    bit_rate: int = 0

    @property
    def fps(self) -> Fraction:
        """Timeline frame rate. Audio-only sources get a 25 fps stub timebase."""
        rate = parse_rate(self.r_frame_rate) or parse_rate(self.avg_frame_rate)
        return rate if rate is not None else Fraction(25, 1)

    @property
    def fps_float(self) -> float:
        return float(self.fps)

    @property
    def name(self) -> str:
        return Path(self.path).name

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["fps"] = round(self.fps_float, 6)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MediaInfo":
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in fields})


@dataclass(frozen=True)
class SilenceSpan:
    """A stretch ffmpeg's silencedetect considered quiet."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {"start": round(self.start, 3), "end": round(self.end, 3),
                "duration": round(self.duration, 3)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SilenceSpan":
        return cls(start=float(data["start"]), end=float(data["end"]))


@dataclass(frozen=True)
class Word:
    """One transcribed word with its timestamps."""

    start: float
    end: float
    text: str
    probability: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "probability": round(self.probability, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Word":
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data["text"]),
            probability=float(data.get("probability", 1.0)),
        )


@dataclass
class TranscriptSegment:
    """A whisper segment: roughly a sentence, with its words."""

    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptSegment":
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data.get("text", "")),
            words=[Word.from_dict(w) for w in data.get("words", [])],
        )


@dataclass
class Transcript:
    """The whole transcript plus the settings that produced it."""

    segments: list[TranscriptSegment] = field(default_factory=list)
    language: str = ""
    language_probability: float = 0.0
    model: str = ""
    duration: float = 0.0

    @property
    def words(self) -> list[Word]:
        out: list[Word] = []
        for segment in self.segments:
            out.extend(segment.words)
        return out

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "language_probability": round(self.language_probability, 4),
            "model": self.model,
            "duration": round(self.duration, 3),
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Transcript":
        return cls(
            segments=[TranscriptSegment.from_dict(s) for s in data.get("segments", [])],
            language=str(data.get("language", "")),
            language_probability=float(data.get("language_probability", 0.0)),
            model=str(data.get("model", "")),
            duration=float(data.get("duration", 0.0)),
        )


@dataclass(frozen=True)
class Segment:
    """A stretch of source footage that survives into the rough cut."""

    start: float
    end: float
    label: str = ""

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"segment ends before it starts: {self.start} -> {self.end}")

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def shifted(self, offset: float) -> "Segment":
        return Segment(self.start + offset, self.end + offset, self.label)

    def to_dict(self) -> dict[str, Any]:
        payload = {"start": round(self.start, 3), "end": round(self.end, 3),
                   "duration": round(self.duration, 3)}
        if self.label:
            payload["label"] = self.label
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Segment":
        return cls(start=float(data["start"]), end=float(data["end"]),
                   label=str(data.get("label", "")))


@dataclass(frozen=True)
class FlaggedCut:
    """A suggested-but-not-applied cut: filler word or retake.

    These are never removed automatically. They exist so the editor can see
    them in the cutlist and decide.
    """

    start: float
    end: float
    kind: str
    text: str = ""
    score: float = 0.0
    note: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": round(self.duration, 3),
            "kind": self.kind,
            "text": self.text,
            "score": round(self.score, 3),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlaggedCut":
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            kind=str(data.get("kind", "unknown")),
            text=str(data.get("text", "")),
            score=float(data.get("score", 0.0)),
            note=str(data.get("note", "")),
        )


@dataclass
class Cutlist:
    """The canonical output of ``roughcut cut``."""

    source: str
    media: MediaInfo
    segments: list[Segment] = field(default_factory=list)
    optional_cuts: list[FlaggedCut] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    generator: str = "roughcut"

    @property
    def kept_duration(self) -> float:
        return sum(s.duration for s in self.segments)

    @property
    def source_duration(self) -> float:
        return self.media.duration

    @property
    def time_saved(self) -> float:
        return max(0.0, self.source_duration - self.kept_duration)

    @property
    def cut_count(self) -> int:
        """Number of removals, i.e. gaps between kept segments plus head/tail."""
        return max(0, count_removals(self.segments, self.source_duration))

    def flagged(self, kind: str) -> list[FlaggedCut]:
        return [c for c in self.optional_cuts if c.kind == kind]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generator": self.generator,
            "source": self.source,
            "media": self.media.to_dict(),
            "settings": self.settings,
            "summary": {
                "source_duration": round(self.source_duration, 3),
                "cut_duration": round(self.kept_duration, 3),
                "time_saved": round(self.time_saved, 3),
                "segment_count": len(self.segments),
                "cut_count": self.cut_count,
                "flagged_fillers": len(self.flagged("filler")),
                "flagged_retakes": len(self.flagged("retake")),
            },
            "segments": [s.to_dict() for s in self.segments],
            "optional_cuts": [c.to_dict() for c in self.optional_cuts],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Cutlist":
        return cls(
            source=str(data.get("source", "")),
            media=MediaInfo.from_dict(data["media"]),
            segments=[Segment.from_dict(s) for s in data.get("segments", [])],
            optional_cuts=[FlaggedCut.from_dict(c) for c in data.get("optional_cuts", [])],
            settings=dict(data.get("settings", {})),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            generator=str(data.get("generator", "roughcut")),
        )


@dataclass
class Analysis:
    """The cached result of ``roughcut analyze``."""

    source: str
    fingerprint: str
    media: MediaInfo
    silences: list[SilenceSpan] = field(default_factory=list)
    transcript: Transcript = field(default_factory=Transcript)
    settings: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "fingerprint": self.fingerprint,
            "media": self.media.to_dict(),
            "settings": self.settings,
            "silences": [s.to_dict() for s in self.silences],
            "transcript": self.transcript.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Analysis":
        return cls(
            source=str(data.get("source", "")),
            fingerprint=str(data.get("fingerprint", "")),
            media=MediaInfo.from_dict(data["media"]),
            silences=[SilenceSpan.from_dict(s) for s in data.get("silences", [])],
            transcript=Transcript.from_dict(data.get("transcript", {})),
            settings=dict(data.get("settings", {})),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )


@dataclass(frozen=True)
class Caption:
    """One subtitle event: at most ``max_lines`` lines of text."""

    start: float
    end: float
    lines: tuple[str, ...]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def count_removals(segments: Sequence[Segment], duration: float,
                   tol: float = 1e-3) -> int:
    """How many distinct chunks of source were dropped."""
    if not segments:
        return 1 if duration > tol else 0
    removals = 0
    if segments[0].start > tol:
        removals += 1
    for previous, current in zip(segments, segments[1:]):
        if current.start - previous.end > tol:
            removals += 1
    if duration - segments[-1].end > tol:
        removals += 1
    return removals


def total_duration(segments: Iterable[Segment]) -> float:
    return sum(s.duration for s in segments)
