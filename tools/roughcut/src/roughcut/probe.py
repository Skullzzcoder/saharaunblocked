"""Media probing and input validation."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

from .errors import ProcessingError, UserError
from .ffmpeg import Toolchain, probe_json, run
from .logging_setup import get_logger
from .models import MediaInfo
from .util import parse_rate

log = get_logger("probe")

# Two declared rates this far apart mean the container is variable frame rate.
_VFR_TOLERANCE = 0.005


def validate_input_path(path: Path) -> Path:
    """Cheap filesystem checks before anything expensive runs."""
    path = Path(path).expanduser()
    if not path.exists():
        raise UserError(f"input file does not exist: {path}")
    if path.is_dir():
        raise UserError(f"input is a directory, not a media file: {path}")
    if not path.is_file():
        raise UserError(f"input is not a regular file: {path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise UserError(f"cannot read {path}: {exc}") from exc
    if size == 0:
        raise UserError(f"input file is zero bytes: {path}")
    return path.resolve()


def _stream_of(streams: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    for stream in streams:
        if stream.get("codec_type") == kind:
            return stream
    return None


def _float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if result != result:  # NaN
        return default
    return result


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _detect_vfr(video: dict[str, Any], duration: float) -> bool:
    r_rate = parse_rate(video.get("r_frame_rate"))
    avg_rate = parse_rate(video.get("avg_frame_rate"))
    if r_rate is not None and avg_rate is not None and avg_rate > 0:
        delta = abs(float(r_rate) - float(avg_rate)) / float(avg_rate)
        if delta > _VFR_TOLERANCE:
            return True
    nb_frames = _int(video.get("nb_frames"), 0)
    if nb_frames and duration > 0 and avg_rate is not None:
        implied = nb_frames / duration
        if abs(implied - float(avg_rate)) / float(avg_rate) > 0.02:
            return True
    return False


def probe(tools: Toolchain, path: Path) -> MediaInfo:
    """Probe a media file and validate that roughcut can work with it."""
    path = validate_input_path(path)
    payload = probe_json(tools, path)

    streams: list[dict[str, Any]] = payload.get("streams") or []
    fmt: dict[str, Any] = payload.get("format") or {}
    if not streams:
        raise UserError(
            f"{path} contains no media streams - ffprobe sees it, but there is "
            "nothing to edit"
        )

    video = _stream_of(streams, "video")
    audio = _stream_of(streams, "audio")

    # A cover-art JPEG inside an audio file is a video stream with one frame.
    if video is not None and video.get("disposition", {}).get("attached_pic"):
        log.debug("ignoring attached picture stream")
        video = None

    if audio is None:
        raise UserError(
            f"{path} has no audio stream",
            hint="roughcut cuts on speech and silence; a silent file has nothing to work with",
        )

    duration = _float(fmt.get("duration"))
    if duration <= 0:
        duration = max(
            (_float(s.get("duration")) for s in streams),
            default=0.0,
        )
    if duration <= 0:
        raise UserError(
            f"{path} reports a duration of zero",
            hint="the file is probably truncated; try remuxing it with "
                 "`ffmpeg -i broken.mp4 -c copy fixed.mp4`",
        )

    variable = bool(video is not None and _detect_vfr(video, duration))

    info = MediaInfo(
        path=str(path),
        duration=duration,
        size_bytes=_int(fmt.get("size"), path.stat().st_size),
        container=str(fmt.get("format_name", "")),
        has_video=video is not None,
        has_audio=True,
        width=_int((video or {}).get("width")),
        height=_int((video or {}).get("height")),
        video_codec=str((video or {}).get("codec_name", "")),
        pix_fmt=str((video or {}).get("pix_fmt", "")),
        r_frame_rate=str((video or {}).get("r_frame_rate", "")),
        avg_frame_rate=str((video or {}).get("avg_frame_rate", "")),
        variable_frame_rate=variable,
        audio_codec=str(audio.get("codec_name", "")),
        audio_channels=_int(audio.get("channels"), 0),
        audio_sample_rate=_int(audio.get("sample_rate"), 0),
        audio_layout=str(audio.get("channel_layout", "")),
        bit_rate=_int(fmt.get("bit_rate"), 0),
    )

    if info.variable_frame_rate:
        log.warning(
            "%s looks like variable frame rate footage (r_frame_rate=%s, "
            "avg_frame_rate=%s). Frame-accurate cuts are not reliable on VFR "
            "sources - screen recordings and phone footage are the usual culprits. "
            "Convert first with: ffmpeg -i %s -vsync cfr -r %.3f -c:v libx264 -crf 18 "
            "-c:a copy fixed.mp4",
            info.name, info.r_frame_rate or "?", info.avg_frame_rate or "?",
            info.name, float(info.fps),
        )
    if not info.has_video:
        log.info("%s is audio-only; timeline exports will use a %s fps stub timebase",
                 info.name, float(info.fps))
    return info


def describe(info: MediaInfo) -> str:
    """Human-readable one-block summary for ``roughcut analyze``."""
    lines = [
        f"file        : {info.path}",
        f"container   : {info.container or 'unknown'}",
        f"duration    : {info.duration:.3f}s",
        f"size        : {info.size_bytes / 1_048_576:.1f} MiB",
    ]
    if info.has_video:
        lines += [
            f"video       : {info.video_codec} {info.width}x{info.height} "
            f"{float(info.fps):.3f} fps ({info.r_frame_rate})",
            f"pixel format: {info.pix_fmt or 'unknown'}",
            f"frame rate  : {'VARIABLE (warning)' if info.variable_frame_rate else 'constant'}",
        ]
    else:
        lines.append("video       : none (audio-only source)")
    lines += [
        f"audio       : {info.audio_codec} {info.audio_channels}ch "
        f"{info.audio_sample_rate} Hz {info.audio_layout or ''}".rstrip(),
    ]
    if info.bit_rate:
        lines.append(f"bitrate     : {info.bit_rate / 1000:.0f} kbps")
    return "\n".join(lines)


def keyframe_times(tools: Toolchain, path: Path, *, limit: int = 200_000) -> list[float]:
    """Timestamps of every video keyframe, used to decide copy vs re-encode."""
    command = [
        tools.ffprobe, "-hide_banner", "-loglevel", "error",
        "-select_streams", "v:0", "-skip_frame", "nokey",
        "-show_entries", "frame=best_effort_timestamp_time,pts_time",
        "-of", "csv=print_section=0", str(path),
    ]
    result = run(command, context=f"listing keyframes in {path.name}", timeout=1800)
    times: list[float] = []
    for line in result.stdout.splitlines():
        for token in line.split(","):
            token = token.strip()
            if not token or token == "N/A":
                continue
            try:
                times.append(float(token))
            except ValueError:
                continue
            break
        if len(times) >= limit:
            log.debug("stopped collecting keyframes at %d entries", limit)
            break
    times.sort()
    if not times:
        raise ProcessingError(
            f"could not read any keyframe timestamps from {path.name}; "
            "stream-copy cutting is not possible for this file"
        )
    log.debug("%d keyframes in %s", len(times), path.name)
    return times


def nearest_keyframe_delta(times: list[float], moment: float) -> float:
    """Distance from ``moment`` to the closest keyframe at or before it."""
    if not times:
        return float("inf")
    low, high = 0, len(times)
    while low < high:
        mid = (low + high) // 2
        if times[mid] <= moment:
            low = mid + 1
        else:
            high = mid
    index = low - 1
    if index < 0:
        return abs(times[0] - moment)
    return abs(moment - times[index])


def sequence_timebase(info: MediaInfo) -> tuple[Fraction, int]:
    """Return (fps, timescale) used for frame-accurate FCPXML rational times."""
    fps = info.fps
    timescale = fps.numerator if fps.denominator != 1 else fps.numerator
    return fps, timescale
