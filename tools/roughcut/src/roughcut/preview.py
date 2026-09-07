"""Opt-in preview rendering.

This is the only command that produces a flattened video, and it never runs
unless asked for. The cutlist stays the source of truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .errors import ProcessingError, UserError
from .ffmpeg import (
    ProgressBar,
    Toolchain,
    escape_filter_path,
    format_concat_file,
    run_with_progress,
    verify_output,
)
from .logging_setup import get_logger
from .models import Cutlist, MediaInfo, Segment
from .probe import keyframe_times, nearest_keyframe_delta
from .util import TempWorkspace

log = get_logger("preview")

# A cut is "on a keyframe" when the source has an I-frame within this many
# seconds of it. Stream copy cannot start anywhere else.
KEYFRAME_TOLERANCE = 0.04


def decide_mode(
    tools: Toolchain,
    info: MediaInfo,
    segments: Sequence[Segment],
    *,
    requested: str = "auto",
    burn_subs: bool = False,
) -> str:
    """Return 'copy' or 'encode'.

    'auto' stream-copies only when every cut point already lands on a keyframe,
    which is the one case where copying is frame-accurate. Otherwise it
    re-encodes, because a preview whose cuts drift by half a second is worse
    than useless for judging pacing.
    """
    requested = requested.lower()
    if requested not in {"auto", "copy", "encode"}:
        raise UserError(f"unknown preview mode {requested!r} (use auto, copy or encode)")

    if burn_subs:
        if requested == "copy":
            raise UserError(
                "--burn-subs cannot be combined with --mode copy",
                hint="burning subtitles always requires re-encoding the video",
            )
        log.info("burning subtitles forces a re-encode")
        return "encode"
    if not info.has_video:
        return "copy" if requested in {"auto", "copy"} else "encode"
    if requested != "auto":
        return requested
    if info.variable_frame_rate:
        log.info("variable frame rate source: re-encoding for accurate cuts")
        return "encode"

    try:
        keyframes = keyframe_times(tools, Path(info.path))
    except ProcessingError as exc:
        log.debug("keyframe scan failed (%s); re-encoding", exc)
        return "encode"

    worst = 0.0
    for segment in segments:
        worst = max(worst, nearest_keyframe_delta(keyframes, segment.start))
        if worst > KEYFRAME_TOLERANCE:
            break
    if worst <= KEYFRAME_TOLERANCE:
        log.info("every cut lands on a keyframe (worst offset %.3fs): stream copying", worst)
        return "copy"
    log.info(
        "cuts do not align to keyframes (worst offset %.3fs): re-encoding for "
        "frame accuracy", worst,
    )
    return "encode"


def snap_back_to_keyframe(start: float, keyframes: Sequence[float]) -> float:
    """The last keyframe at or before ``start`` - where a stream copy must begin.

    Stream copy cannot start mid-GOP. Asking ffmpeg for an arbitrary in-point
    with -c copy makes it silently begin at the preceding keyframe while still
    measuring -t from the requested point, which produces segments seconds
    longer than the cutlist says. Snapping explicitly keeps the out-point right.
    """
    if not keyframes:
        return start
    best = keyframes[0] if keyframes[0] <= start else start
    for moment in keyframes:
        if moment > start + 1e-6:
            break
        best = moment
    return min(best, start)


def _copy_args(source: Path, segment: Segment, destination: Path,
               keyframes: Sequence[float] = ()) -> list[str]:
    start = snap_back_to_keyframe(segment.start, keyframes)
    return [
        "-y",
        "-ss", f"{start:.6f}",
        "-t", f"{max(0.001, segment.end - start):.6f}",
        "-i", str(source),
        "-map", "0",
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        str(destination),
    ]


def _encode_args(
    source: Path,
    segment: Segment,
    destination: Path,
    info: MediaInfo,
    *,
    video_codec: str,
    crf: int,
    preset: str,
    audio_codec: str,
    audio_bitrate: str,
) -> list[str]:
    """Every part is encoded with identical parameters so concat can copy."""
    args = [
        "-y",
        "-ss", f"{segment.start:.6f}",
        "-t", f"{segment.duration:.6f}",
        "-i", str(source),
    ]
    if info.has_video:
        args += [
            "-map", "0:v:0", "-map", "0:a:0",
            "-c:v", video_codec,
            "-crf", str(int(crf)),
            "-preset", preset,
            "-pix_fmt", "yuv420p",
            "-r", f"{float(info.fps):.6f}",
            "-video_track_timescale", "90000",
        ]
    else:
        args += ["-map", "0:a:0", "-vn"]
    args += [
        "-c:a", audio_codec,
        "-b:a", audio_bitrate,
        "-ar", str(info.audio_sample_rate or 48000),
        "-ac", str(max(1, info.audio_channels)),
        str(destination),
    ]
    return args


def _concat_args(concat_list: Path, destination: Path) -> list[str]:
    args = [
        "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-map", "0", "-c", "copy",
    ]
    if destination.suffix.lower() == ".mp4":
        args += ["-movflags", "+faststart"]
    args.append(str(destination))
    return args


def render_preview(
    tools: Toolchain,
    cutlist: Cutlist,
    output: Path,
    workspace: TempWorkspace,
    *,
    mode: str = "auto",
    video_codec: str = "libx264",
    crf: int = 18,
    preset: str = "medium",
    audio_codec: str = "aac",
    audio_bitrate: str = "192k",
    burn_subs: bool = False,
    subtitle_file: Path | None = None,
    show_progress: bool = True,
) -> Path:
    """Cut the segments, concatenate them, optionally burn in subtitles.

    Subtitles are burned in a second pass over the assembled cut, so the
    subtitle file must already be timed to the *cut* timeline - which is what
    ``roughcut subs --retime`` produces.
    """
    info = cutlist.media
    source = Path(info.path)
    segments = cutlist.segments
    if not segments:
        raise UserError("the cutlist has no segments to render")
    if burn_subs and subtitle_file is None:
        raise UserError(
            "--burn-subs needs a subtitle file",
            hint="run `roughcut subs <input> --retime` first, or pass --subs <file.ass>",
        )

    resolved = decide_mode(tools, info, segments, requested=mode, burn_subs=burn_subs)
    part_suffix = ".mkv" if resolved == "copy" else ".mp4"
    total = sum(s.duration for s in segments)

    keyframes: list[float] = []
    if resolved == "copy" and info.has_video:
        try:
            keyframes = keyframe_times(tools, source)
        except ProcessingError as exc:
            log.warning("could not read keyframes (%s); copied cuts may drift", exc)
        else:
            worst = max(
                (s.start - snap_back_to_keyframe(s.start, keyframes) for s in segments),
                default=0.0,
            )
            if worst > 1.0 / max(1.0, float(info.fps)):
                log.warning(
                    "stream copy starts each cut at the preceding keyframe, so this "
                    "preview keeps up to %.2fs of extra footage before a cut. Use "
                    "--mode encode for a frame-accurate preview.", worst,
                )

    bar = ProgressBar(total, "cutting  ", enabled=show_progress)
    parts: list[Path] = []
    elapsed = 0.0
    for index, segment in enumerate(segments):
        part = workspace.path(f"part-{index:05d}{part_suffix}")
        args = (
            _copy_args(source, segment, part, keyframes)
            if resolved == "copy"
            else _encode_args(
                source, segment, part, info,
                video_codec=video_codec, crf=crf, preset=preset,
                audio_codec=audio_codec, audio_bitrate=audio_bitrate,
            )
        )
        run_with_progress(
            tools, args,
            total_duration=segment.duration,
            label="cutting  ",
            context=(
                f"cutting segment {index + 1}/{len(segments)} "
                f"({segment.start:.2f}s-{segment.end:.2f}s)"
            ),
            show_progress=show_progress,
            bar=bar,
            progress_offset=elapsed,
        )
        verify_output(part, context=f"segment {index + 1}", min_bytes=256)
        parts.append(part)
        elapsed += segment.duration
    bar.finish(f"{len(parts)} segments")

    concat_list = workspace.path("concat.txt")
    concat_list.write_text(format_concat_file(parts), encoding="utf-8")

    joined = workspace.path(f"joined{part_suffix}") if burn_subs else output
    run_with_progress(
        tools, _concat_args(concat_list, joined),
        total_duration=total,
        label="joining  ",
        context="concatenating segments",
        show_progress=show_progress,
    )
    verify_output(joined, context="concatenation")

    if burn_subs:
        assert subtitle_file is not None
        log.info("burning subtitles from %s", subtitle_file.name)
        run_with_progress(
            tools,
            [
                "-y", "-i", str(joined),
                "-vf", f"subtitles={escape_filter_path(subtitle_file)}",
                "-c:v", video_codec, "-crf", str(int(crf)), "-preset", preset,
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                str(output),
            ],
            total_duration=total,
            label="subtitles",
            context="burning in subtitles",
            show_progress=show_progress,
        )
        verify_output(output, context="subtitle burn-in")

    log.info("preview written to %s (%s)", output, resolved)
    return output
