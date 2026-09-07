"""Loudness normalisation, denoise and rumble filtering.

The loudnorm pass is genuinely two-pass: measure, then correct with the
measured values and ``linear=true``. Single-pass loudnorm is a dynamic
compressor with a target, and it audibly pumps on speech.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import ProcessingError, UserError
from .ffmpeg import Toolchain, run_with_progress, verify_output
from .logging_setup import get_logger
from .models import MediaInfo

log = get_logger("audio")

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


@dataclass(frozen=True)
class LoudnessMeasurement:
    """The numbers ffmpeg's loudnorm reports after its analysis pass."""

    input_i: float
    input_tp: float
    input_lra: float
    input_thresh: float
    target_offset: float

    @classmethod
    def from_json(cls, payload: dict[str, str]) -> "LoudnessMeasurement":
        def value(key: str) -> float:
            raw = payload.get(key, "0")
            try:
                number = float(raw)
            except (TypeError, ValueError) as exc:
                raise ProcessingError(f"loudnorm returned a bad {key}: {raw!r}") from exc
            # loudnorm reports -inf for pure digital silence.
            if number != number or number in (float("inf"), float("-inf")):
                return -70.0 if key != "target_offset" else 0.0
            return number

        return cls(
            input_i=value("input_i"),
            input_tp=value("input_tp"),
            input_lra=value("input_lra"),
            input_thresh=value("input_thresh"),
            target_offset=value("target_offset"),
        )

    def describe(self) -> str:
        return (
            f"measured: I={self.input_i:.2f} LUFS  TP={self.input_tp:.2f} dBTP  "
            f"LRA={self.input_lra:.2f} LU  thresh={self.input_thresh:.2f} LUFS"
        )


def build_filter_chain(
    *,
    highpass: bool,
    highpass_hz: int,
    denoise: bool,
    denoise_strength: float,
    loudnorm: str,
) -> str:
    """Order matters: rumble out, noise out, then measure and normalise."""
    stages: list[str] = []
    if highpass:
        stages.append(f"highpass=f={int(highpass_hz)}")
    if denoise:
        strength = max(0.01, min(97.0, float(denoise_strength)))
        stages.append(f"afftdn=nr={strength}:nf=-25")
    stages.append(loudnorm)
    return ",".join(stages)


def parse_loudnorm_json(stderr: str) -> dict[str, str]:
    """Pull loudnorm's JSON report out of ffmpeg's stderr."""
    match = None
    for match in _JSON_BLOCK_RE.finditer(stderr):
        pass  # the last block is the one for our filter instance
    if match is None:
        raise ProcessingError(
            "could not find loudnorm's measurement JSON in ffmpeg's output; "
            "the analysis pass produced:\n" + stderr.strip()[-1500:]
        )
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ProcessingError(f"loudnorm produced unparsable JSON: {exc}") from exc


def measure_loudness(
    tools: Toolchain,
    source: Path,
    *,
    info: MediaInfo,
    target_lufs: float,
    true_peak: float,
    lra: float,
    highpass: bool,
    highpass_hz: int,
    denoise: bool,
    denoise_strength: float,
    show_progress: bool = True,
) -> LoudnessMeasurement:
    """Pass one: analyse only, write nothing."""
    chain = build_filter_chain(
        highpass=highpass, highpass_hz=highpass_hz,
        denoise=denoise, denoise_strength=denoise_strength,
        loudnorm=(
            f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}:print_format=json"
        ),
    )
    stderr = run_with_progress(
        tools,
        ["-i", str(source), "-map", "0:a:0", "-af", chain, "-f", "null", "-"],
        total_duration=info.duration,
        label="measuring",
        context=f"loudness analysis of {source.name}",
        show_progress=show_progress,
        # loudnorm prints its measurement JSON through the log at info level.
        loglevel="info",
    )
    measurement = LoudnessMeasurement.from_json(parse_loudnorm_json(stderr))
    log.info("%s", measurement.describe())
    return measurement


def normalise_audio(
    tools: Toolchain,
    source: Path,
    output: Path,
    *,
    info: MediaInfo,
    target_lufs: float = -14.0,
    true_peak: float = -1.0,
    lra: float = 11.0,
    denoise: bool = False,
    denoise_strength: float = 12.0,
    highpass: bool = False,
    highpass_hz: int = 80,
    codec: str = "aac",
    bitrate: str = "192k",
    keep_video: bool = True,
    show_progress: bool = True,
) -> tuple[Path, LoudnessMeasurement]:
    """Two-pass EBU R128 normalisation to the YouTube target."""
    if target_lufs > 0:
        raise UserError(f"--lufs must be negative, got {target_lufs}")
    if true_peak > 0:
        raise UserError(f"--true-peak must be negative, got {true_peak}")

    measurement = measure_loudness(
        tools, source, info=info,
        target_lufs=target_lufs, true_peak=true_peak, lra=lra,
        highpass=highpass, highpass_hz=highpass_hz,
        denoise=denoise, denoise_strength=denoise_strength,
        show_progress=show_progress,
    )

    loudnorm = (
        f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}"
        f":measured_I={measurement.input_i}"
        f":measured_TP={measurement.input_tp}"
        f":measured_LRA={measurement.input_lra}"
        f":measured_thresh={measurement.input_thresh}"
        f":offset={measurement.target_offset}"
        ":linear=true:print_format=summary"
    )
    chain = build_filter_chain(
        highpass=highpass, highpass_hz=highpass_hz,
        denoise=denoise, denoise_strength=denoise_strength,
        loudnorm=loudnorm,
    )

    args = ["-y", "-i", str(source)]
    if info.has_video and keep_video:
        args += ["-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy"]
    else:
        args += ["-map", "0:a:0", "-vn"]
    args += [
        "-af", chain,
        "-c:a", codec,
        "-ar", "48000",
    ]
    if codec not in {"pcm_s16le", "pcm_s24le", "flac"}:
        args += ["-b:a", bitrate]
    if output.suffix.lower() == ".mp4":
        args += ["-movflags", "+faststart"]
    args.append(str(output))

    run_with_progress(
        tools, args,
        total_duration=info.duration,
        label="loudnorm ",
        context=f"loudness normalisation of {source.name}",
        show_progress=show_progress,
    )
    verify_output(output, context="loudness normalisation")
    log.info("wrote %s at %.1f LUFS / %.1f dBTP", output, target_lufs, true_peak)
    return output, measurement
