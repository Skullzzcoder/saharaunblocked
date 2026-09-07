"""CMX3600 EDL export - the universal fallback.

Every NLE ever built reads a CMX3600 EDL. It carries no effects and no
markers, so it is the safety net for when an FCPXML import goes sideways.
"""

from __future__ import annotations

from pathlib import Path

from ..logging_setup import get_logger
from ..models import Cutlist
from ..util import frame_at, seconds_to_timecode

log = get_logger("edl")

# EDL reel names are 8 characters of uppercase ASCII in practice; "AX" means
# "auxiliary / from the clip name below".
DEFAULT_REEL = "AX"


def _clean_reel(name: str) -> str:
    allowed = [c for c in name.upper() if c.isalnum()]
    reel = "".join(allowed)[:8]
    return reel or DEFAULT_REEL


def render_edl(
    cutlist: Cutlist,
    *,
    title: str = "",
    reel: str = DEFAULT_REEL,
    drop_frame: bool | None = None,
    source_start_timecode: float = 0.0,
) -> str:
    """Render the cutlist as a CMX3600 EDL with video and audio on every event."""
    info = cutlist.media
    fps = info.fps
    source = Path(info.path)
    name = title or f"{source.stem} ROUGH CUT"

    if drop_frame is None:
        # 29.97 and 59.94 are the only rates where drop-frame is conventional.
        drop_frame = abs(float(fps) - 29.97) < 0.01 or abs(float(fps) - 59.94) < 0.01

    channel = "AA/V" if info.has_video else "AA"
    lines = [
        f"TITLE: {name[:70]}",
        f"FCM: {'DROP FRAME' if drop_frame else 'NON-DROP FRAME'}",
        "",
    ]

    record_frames = 0
    for index, segment in enumerate(cutlist.segments, start=1):
        frames = max(1, frame_at(segment.end, fps) - frame_at(segment.start, fps))
        src_in = seconds_to_timecode(segment.start + source_start_timecode, fps,
                                     drop_frame=drop_frame)
        src_out = seconds_to_timecode(segment.end + source_start_timecode, fps,
                                      drop_frame=drop_frame)
        rec_in = seconds_to_timecode(record_frames / float(fps), fps, drop_frame=drop_frame)
        rec_out = seconds_to_timecode((record_frames + frames) / float(fps), fps,
                                      drop_frame=drop_frame)
        lines.append(
            f"{index:03d}  {_clean_reel(reel):<8} {channel:<5} C        "
            f"{src_in} {src_out} {rec_in} {rec_out}"
        )
        lines.append(f"* FROM CLIP NAME: {source.name}")
        if segment.label:
            lines.append(f"* COMMENT: {segment.label}")
        lines.append("")
        record_frames += frames

    for cut in cutlist.optional_cuts:
        lines.append(
            f"* FLAG {cut.kind.upper()} "
            f"{seconds_to_timecode(cut.start, fps, drop_frame=drop_frame)} "
            f"{cut.text[:48]}"
        )

    log.debug("rendered EDL with %d events", len(cutlist.segments))
    return "\n".join(lines).rstrip() + "\n"
