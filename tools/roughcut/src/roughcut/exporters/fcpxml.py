"""FCPXML v1.9 export - the format DaVinci Resolve imports cleanly.

Times are emitted as exact rationals over the frame rate's timescale
(``100100/30000s``), never as decimals, because Resolve snaps decimals and you
get one-frame drift over a long timeline.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Sequence
from xml.sax.saxutils import escape, quoteattr

from ..logging_setup import get_logger
from ..models import Cutlist, FlaggedCut, MediaInfo, Segment
from ..util import frame_at

log = get_logger("fcpxml")

FCPXML_VERSION = "1.9"


def _rational(seconds: float, fps: Fraction) -> str:
    """Frame-snapped rational time string, e.g. '100100/30000s'."""
    return _frames_to_time(frame_at(max(0.0, seconds), fps), fps)


def _frame_duration(fps: Fraction) -> str:
    return f"{fps.denominator}/{fps.numerator}s"


def _frames_to_time(frames: int, fps: Fraction) -> str:
    """Exact duration of ``frames`` frames as an FCPXML rational string."""
    value = Fraction(frames * fps.denominator, fps.numerator)
    if value == 0:
        return "0s"
    if value.denominator == 1:
        return f"{value.numerator}s"
    return f"{value.numerator}/{value.denominator}s"


def _format_name(info: MediaInfo) -> str:
    if not info.has_video:
        return "FFAudioFormat"
    rate = float(info.fps)
    label = f"{rate:.2f}".rstrip("0").rstrip(".")
    return f"FFVideoFormat{info.height}p{label.replace('.', '')}"


def _audio_rate(info: MediaInfo) -> str:
    rate = info.audio_sample_rate or 48000
    if rate % 1000 == 0:
        return f"{rate // 1000}k"
    return str(rate)


def _audio_layout(info: MediaInfo) -> str:
    return "mono" if info.audio_channels == 1 else "stereo"


def _markers(flagged: Sequence[FlaggedCut], segment: Segment, fps: Fraction,
             indent: str) -> list[str]:
    """Markers for flagged cuts that fall inside this segment.

    Marker times are in the clip's own source time base, which for an
    asset-clip is the source media timeline.
    """
    lines: list[str] = []
    one_frame = _rational(float(Fraction(1, 1) / fps), fps)
    for cut in flagged:
        if cut.end < segment.start or cut.start > segment.end:
            continue
        start = min(max(cut.start, segment.start), segment.end)
        label = f"{cut.kind.upper()}: {cut.text}".strip()
        if cut.note:
            label = f"{label} [{cut.note}]"
        lines.append(
            f'{indent}<marker start={quoteattr(_rational(start, fps))} '
            f'duration={quoteattr(one_frame)} value={quoteattr(label[:200])}/>'
        )
    return lines


def render_fcpxml(
    cutlist: Cutlist,
    *,
    project_name: str = "",
    event_name: str = "roughcut",
    include_markers: bool = True,
) -> str:
    """Render the cutlist as an FCPXML v1.9 document."""
    info = cutlist.media
    fps = info.fps
    segments = cutlist.segments
    source = Path(info.path)
    project = project_name or f"{source.stem} (rough cut)"

    asset_duration = _rational(info.duration, fps)
    total_frames = sum(
        max(1, frame_at(s.end, fps) - frame_at(s.start, fps)) for s in segments
    )
    timeline_duration = _frames_to_time(total_frames, fps)
    format_id = "r1"
    asset_id = "r2"

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<!DOCTYPE fcpxml>",
        f'<fcpxml version="{FCPXML_VERSION}">',
        "  <resources>",
    ]

    if info.has_video:
        lines.append(
            f'    <format id="{format_id}" name={quoteattr(_format_name(info))} '
            f'frameDuration={quoteattr(_frame_duration(fps))} '
            f'width="{info.width}" height="{info.height}" '
            'colorSpace="1-1-1 (Rec. 709)"/>'
        )
    else:
        lines.append(
            f'    <format id="{format_id}" name="FFAudioFormat" '
            f'frameDuration={quoteattr(_frame_duration(fps))}/>'
        )

    lines += [
        f'    <asset id="{asset_id}" name={quoteattr(source.stem)} start="0s" '
        f'duration={quoteattr(asset_duration)} '
        f'hasVideo="{1 if info.has_video else 0}" hasAudio="1" '
        f'format="{format_id}" audioSources="1" '
        f'audioChannels="{max(1, info.audio_channels)}" '
        f'audioRate="{info.audio_sample_rate or 48000}">',
        f'      <media-rep kind="original-media" src={quoteattr(source.as_uri())}/>',
        "    </asset>",
        "  </resources>",
        "  <library>",
        f"    <event name={quoteattr(event_name)}>",
        f"      <project name={quoteattr(project)}>",
        f'        <sequence format="{format_id}" duration={quoteattr(timeline_duration)} '
        f'tcStart="0s" tcFormat="NDF" audioLayout={quoteattr(_audio_layout(info))} '
        f'audioRate={quoteattr(_audio_rate(info))}>',
        "          <spine>",
    ]

    offset_frames = 0
    for index, segment in enumerate(segments, start=1):
        frames = max(1, frame_at(segment.end, fps) - frame_at(segment.start, fps))
        offset = _frames_to_time(offset_frames, fps)
        duration = _frames_to_time(frames, fps)
        name = segment.label or f"{source.stem} {index:03d}"
        attrs = (
            f'ref="{asset_id}" offset={quoteattr(offset)} name={quoteattr(name)} '
            f'start={quoteattr(_rational(segment.start, fps))} '
            f'duration={quoteattr(duration)} format="{format_id}" tcFormat="NDF"'
        )
        marker_lines = _markers(cutlist.optional_cuts, segment, fps, " " * 14) \
            if include_markers else []
        if marker_lines:
            lines.append(f"            <asset-clip {attrs}>")
            lines.extend(marker_lines)
            lines.append("            </asset-clip>")
        else:
            lines.append(f"            <asset-clip {attrs}/>")
        offset_frames += frames

    lines += [
        "          </spine>",
        "        </sequence>",
        "      </project>",
        "    </event>",
        "  </library>",
        "</fcpxml>",
    ]
    document = "\n".join(lines) + "\n"
    log.debug("rendered FCPXML with %d clips", len(segments))
    return document


def render_notes(cutlist: Cutlist) -> str:
    """Plain-text companion listing the flagged cuts, for reading beside Resolve."""
    rows = ["Flagged (NOT removed) - review these by hand:", ""]
    if not cutlist.optional_cuts:
        rows.append("  none")
        return "\n".join(rows) + "\n"
    for cut in cutlist.optional_cuts:
        rows.append(
            f"  {cut.start:9.3f} - {cut.end:9.3f}  {cut.kind:<7} "
            f"{escape(cut.text)[:60]}"
            + (f"   ({cut.note})" if cut.note else "")
        )
    return "\n".join(rows) + "\n"
