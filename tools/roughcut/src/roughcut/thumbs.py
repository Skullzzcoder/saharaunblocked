"""Thumbnail candidate extraction and scoring.

Frames are scored on Laplacian variance (sharpness) and mean luma
(exposure). Frames inside detected silence or near a cut point are skipped -
nobody wants a thumbnail of the speaker mid-blink between sentences.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

try:  # numpy is a hard dependency of the package, but keep the import soft so
    import numpy as np  # that `roughcut cut` still works in a stripped install.
except ImportError:  # pragma: no cover - depends on environment
    np = None  # type: ignore[assignment]

from .errors import DependencyError, FFmpegError, ProcessingError, UserError
from .ffmpeg import Toolchain, run, verify_output
from .logging_setup import get_logger
from .models import MediaInfo, SilenceSpan
from .util import ensure_output_path

log = get_logger("thumbs")

# The analysis frame is deliberately small: sharpness ranking survives
# downscaling and this keeps a 20-minute scan to a few seconds.
ANALYSIS_WIDTH = 320
ANALYSIS_HEIGHT = 180

_NUMPY_HINT = "install numpy:  pip install numpy"


def _require_numpy() -> None:
    if np is None:  # pragma: no cover - depends on environment
        raise DependencyError("numpy is required for thumbnail scoring", hint=_NUMPY_HINT)


@dataclass(frozen=True)
class FrameScore:
    """One scored candidate frame."""

    time: float
    sharpness: float
    brightness: float
    score: float

    def to_dict(self) -> dict[str, float]:
        return {
            "time": round(self.time, 3),
            "sharpness": round(self.sharpness, 2),
            "brightness": round(self.brightness, 2),
            "score": round(self.score, 4),
        }


def laplacian_variance(frame: "np.ndarray") -> float:
    """Variance of the 4-neighbour Laplacian: the standard focus measure."""
    _require_numpy()
    if frame.ndim != 2 or frame.shape[0] < 3 or frame.shape[1] < 3:
        return 0.0
    image = frame.astype(np.float32)
    laplacian = (
        -4.0 * image[1:-1, 1:-1]
        + image[:-2, 1:-1]
        + image[2:, 1:-1]
        + image[1:-1, :-2]
        + image[1:-1, 2:]
    )
    return float(laplacian.var())


def candidate_times(
    duration: float,
    *,
    count: int,
    silences: Sequence[SilenceSpan] = (),
    cut_points: Sequence[float] = (),
    avoid_cut_seconds: float = 1.0,
    edge_margin: float = 0.5,
) -> list[float]:
    """Evenly spread candidates, skipping silence and the area around cuts."""
    if duration <= 0:
        raise UserError("media duration must be positive")
    count = max(1, int(count))
    low = min(edge_margin, duration / 4.0)
    high = max(low, duration - low)
    step = (high - low) / count if count else high

    times: list[float] = []
    for index in range(count):
        moment = low + step * (index + 0.5)
        if any(s.start <= moment <= s.end for s in silences):
            continue
        if any(abs(moment - point) < avoid_cut_seconds for point in cut_points):
            continue
        times.append(round(moment, 3))

    if not times:
        log.warning("every candidate fell inside silence or next to a cut; "
                    "falling back to an unfiltered sweep")
        times = [round(low + step * (i + 0.5), 3) for i in range(count)]
    return times


def sample_frame(tools: Toolchain, source: Path, moment: float) -> "np.ndarray | None":
    """Decode one frame as raw 8-bit grayscale at analysis resolution."""
    _require_numpy()
    command = [
        tools.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error",
        "-ss", f"{moment:.3f}", "-i", str(source),
        "-frames:v", "1",
        "-vf", f"scale={ANALYSIS_WIDTH}:{ANALYSIS_HEIGHT}:flags=bilinear,format=gray",
        "-f", "rawvideo", "-",
    ]
    try:
        result = subprocess.run(command, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        log.warning("timed out sampling frame at %.2fs", moment)
        return None
    except OSError as exc:
        raise ProcessingError(f"cannot run ffmpeg to sample frames: {exc}") from exc

    expected = ANALYSIS_WIDTH * ANALYSIS_HEIGHT
    if result.returncode != 0 or len(result.stdout) < expected:
        log.debug("no frame at %.2fs (%d bytes, exit %d)", moment,
                  len(result.stdout), result.returncode)
        return None
    buffer = np.frombuffer(result.stdout[:expected], dtype=np.uint8)
    return buffer.reshape((ANALYSIS_HEIGHT, ANALYSIS_WIDTH))


def score_frames(
    tools: Toolchain,
    source: Path,
    times: Sequence[float],
    *,
    min_brightness: float = 25.0,
    max_brightness: float = 235.0,
) -> list[FrameScore]:
    """Score every candidate; badly exposed frames are penalised, not dropped."""
    scores: list[FrameScore] = []
    for moment in times:
        frame = sample_frame(tools, source, moment)
        if frame is None:
            continue
        sharpness = laplacian_variance(frame)
        brightness = float(frame.mean())
        penalty = 1.0
        if brightness < min_brightness or brightness > max_brightness:
            penalty = 0.25
        else:
            # Mild preference for mid-grey exposure.
            distance = abs(brightness - 128.0) / 128.0
            penalty = 1.0 - 0.35 * distance
        scores.append(FrameScore(moment, sharpness, brightness, sharpness * penalty))
    if not scores:
        raise ProcessingError(
            f"could not decode any frames from {source.name} for thumbnails"
        )
    return scores


def pick_best(scores: Sequence[FrameScore], count: int, *,
              min_separation: float = 0.0) -> list[FrameScore]:
    """Highest scoring frames, spread out so they are not near-duplicates."""
    chosen: list[FrameScore] = []
    for candidate in sorted(scores, key=lambda s: -s.score):
        if len(chosen) >= count:
            break
        if min_separation > 0 and any(
            abs(candidate.time - picked.time) < min_separation for picked in chosen
        ):
            continue
        chosen.append(candidate)
    if len(chosen) < count:
        for candidate in sorted(scores, key=lambda s: -s.score):
            if len(chosen) >= count:
                break
            if candidate not in chosen:
                chosen.append(candidate)
    chosen.sort(key=lambda s: s.time)
    return chosen


def extract_still(tools: Toolchain, source: Path, moment: float, destination: Path) -> Path:
    command = [
        tools.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-ss", f"{moment:.3f}", "-i", str(source),
        "-frames:v", "1", "-q:v", "1",
        str(destination),
    ]
    run(command, context=f"extracting still at {moment:.2f}s", timeout=180)
    return verify_output(destination, context="thumbnail extraction", min_bytes=512)


def build_contact_sheet(
    tools: Toolchain,
    stills: Sequence[Path],
    destination: Path,
    *,
    columns: int = 4,
    tile_width: int = 480,
) -> Path:
    """Tile the chosen stills into one PNG so they can be compared at a glance."""
    if not stills:
        raise ProcessingError("no stills to build a contact sheet from")
    columns = max(1, min(int(columns), len(stills)))
    rows = (len(stills) + columns - 1) // columns

    workdir = destination.parent / f".{destination.stem}-sheet"
    workdir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    try:
        for index, still in enumerate(stills):
            target = workdir / f"tile-{index:03d}.png"
            target.write_bytes(still.read_bytes())
            staged.append(target)
        command = [
            tools.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-framerate", "1",
            "-i", str(workdir / "tile-%03d.png"),
            "-vf", f"scale={tile_width}:-2,tile={columns}x{rows}:margin=8:padding=8",
            "-frames:v", "1",
            str(destination),
        ]
        run(command, context="building contact sheet", timeout=300)
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
        try:
            workdir.rmdir()
        except OSError:  # pragma: no cover - non-empty on unexpected failure
            pass
    return verify_output(destination, context="contact sheet", min_bytes=512)


def extract_thumbnails(
    tools: Toolchain,
    info: MediaInfo,
    output_dir: Path,
    *,
    count: int = 8,
    candidates: int = 120,
    silences: Sequence[SilenceSpan] = (),
    cut_points: Sequence[float] = (),
    avoid_cut_seconds: float = 1.0,
    sheet_columns: int = 4,
    min_brightness: float = 25.0,
    max_brightness: float = 235.0,
    force: bool = False,
) -> tuple[list[Path], Path, list[FrameScore]]:
    """Full thumbnail pipeline: sweep, score, extract stills, build the sheet."""
    if not info.has_video:
        raise UserError(f"{Path(info.path).name} has no video stream to grab frames from")
    _require_numpy()

    source = Path(info.path)
    output_dir.mkdir(parents=True, exist_ok=True)

    times = candidate_times(
        info.duration, count=candidates, silences=silences,
        cut_points=cut_points, avoid_cut_seconds=avoid_cut_seconds,
    )
    log.info("scoring %d candidate frames", len(times))
    scores = score_frames(
        tools, source, times,
        min_brightness=min_brightness, max_brightness=max_brightness,
    )
    best = pick_best(scores, count, min_separation=info.duration / (count * 3.0))
    log.info("picked %d frames (best sharpness %.1f)", len(best),
             max(s.sharpness for s in best))
    if len(best) < count:
        log.warning(
            "only %d of the %d requested frames survived the filters - silence and "
            "cut-point avoidance left few candidates. Raise --candidates, lower "
            "--avoid-cut, or ask for fewer frames.", len(best), count,
        )

    stills: list[Path] = []
    for index, frame in enumerate(best, start=1):
        destination = ensure_output_path(
            output_dir / f"thumb-{index:02d}-{frame.time:.2f}s.png",
            force=force, kind="thumbnail",
        )
        try:
            stills.append(extract_still(tools, source, frame.time, destination))
        except FFmpegError as exc:
            log.warning("could not extract the still at %.2fs: %s", frame.time, exc.stderr.strip())

    if not stills:
        raise ProcessingError("every thumbnail extraction failed")

    sheet = ensure_output_path(output_dir / "contact-sheet.png", force=force,
                               kind="contact sheet")
    build_contact_sheet(tools, stills, sheet, columns=sheet_columns)
    return stills, sheet, best
