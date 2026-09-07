"""Editing proxies for slow machines.

ProRes Proxy and DNxHR LB are the two codecs Resolve scrubs through without
complaint on modest hardware.
"""

from __future__ import annotations

from pathlib import Path

from .errors import UserError
from .ffmpeg import Toolchain, run_with_progress, verify_output
from .logging_setup import get_logger
from .models import MediaInfo

log = get_logger("proxy")

CODECS = ("prores", "dnxhr")


def proxy_suffix(codec: str) -> str:
    return ".mov"


def build_proxy_args(
    source: Path,
    output: Path,
    info: MediaInfo,
    *,
    codec: str = "prores",
    height: int = 720,
    audio_codec: str = "pcm_s16le",
) -> list[str]:
    """Build the ffmpeg argument list for a proxy render."""
    codec = codec.lower()
    if codec not in CODECS:
        raise UserError(f"unknown proxy codec {codec!r} (choose from {', '.join(CODECS)})")
    if height <= 0:
        raise UserError("--height must be positive")
    if not info.has_video:
        raise UserError(f"{source.name} has no video stream to proxy")

    # -2 keeps the width even, which every hardware decoder insists on.
    scale = f"scale=-2:{int(height)}:flags=bicubic"
    args = ["-y", "-i", str(source), "-map", "0:v:0", "-map", "0:a?", "-vf", scale]

    if codec == "prores":
        args += [
            "-c:v", "prores_ks",
            "-profile:v", "0",          # 0 = ProRes 422 Proxy
            "-vendor", "apl0",
            "-pix_fmt", "yuv422p10le",
        ]
    else:
        args += [
            "-c:v", "dnxhd",
            "-profile:v", "dnxhr_lb",
            "-pix_fmt", "yuv422p",
        ]

    args += ["-c:a", audio_codec]
    if audio_codec.startswith("pcm"):
        args += ["-ar", str(info.audio_sample_rate or 48000)]
    else:
        args += ["-b:a", "192k"]
    args.append(str(output))
    return args


def render_proxy(
    tools: Toolchain,
    info: MediaInfo,
    output: Path,
    *,
    codec: str = "prores",
    height: int = 720,
    audio_codec: str = "pcm_s16le",
    show_progress: bool = True,
) -> Path:
    """Render a 720p editing proxy."""
    source = Path(info.path)
    args = build_proxy_args(source, output, info, codec=codec, height=height,
                            audio_codec=audio_codec)
    log.info("rendering %s proxy at %dp", codec, height)
    run_with_progress(
        tools, args,
        total_duration=info.duration,
        label="proxy    ",
        context=f"rendering {codec} proxy of {source.name}",
        show_progress=show_progress,
    )
    verify_output(output, context="proxy render")
    log.info("proxy written to %s (%.1f MiB)", output,
             output.stat().st_size / 1_048_576)
    return output
