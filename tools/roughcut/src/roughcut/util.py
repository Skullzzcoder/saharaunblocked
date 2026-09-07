"""Small pure helpers: hashing, timecode, frame snapping, safe file writes."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

from .errors import UserError
from .logging_setup import get_logger

log = get_logger("util")

# How much of a file we read when fingerprinting it. Reading a 40 GB camera
# original end to end just to name a cache directory is not worth it; size plus
# both ends is enough to distinguish real footage.
_HASH_CHUNK = 8 * 1024 * 1024


def file_fingerprint(path: Path, *, chunk: int = _HASH_CHUNK) -> str:
    """Return a stable short hash of a file's size and its head/tail bytes."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise UserError(f"cannot stat {path}: {exc}") from exc
    if size == 0:
        raise UserError(f"{path} is zero bytes long")

    digest = hashlib.sha256()
    digest.update(str(size).encode("utf-8"))
    with path.open("rb") as handle:
        head = handle.read(chunk)
        digest.update(head)
        if size > chunk * 2:
            handle.seek(-chunk, os.SEEK_END)
            digest.update(handle.read(chunk))
    return digest.hexdigest()[:16]


def params_key(**params: Any) -> str:
    """Short hash of analysis parameters, used to invalidate cache entries."""
    blob = json.dumps(params, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def parse_rate(value: str | float | int | None) -> Fraction | None:
    """Parse an ffprobe rate string such as '30000/1001' or '25'."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if value <= 0:
            return None
        return Fraction(value).limit_denominator(1000000)
    text = str(value).strip()
    if not text or text in {"0/0", "0", "N/A"}:
        return None
    try:
        frac = Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None
    if frac <= 0:
        return None
    return frac


def frame_at(seconds: float, fps: Fraction) -> int:
    """Frame index for a wall-clock time, rounded to the nearest frame."""
    if seconds <= 0:
        return 0
    return int(Fraction(seconds).limit_denominator(1000000) * fps + Fraction(1, 2))


def snap_to_frame(seconds: float, fps: Fraction) -> float:
    """Quantise a time to the nearest frame boundary."""
    return float(Fraction(frame_at(seconds, fps), 1) / fps)


def seconds_to_timecode(seconds: float, fps: Fraction, *, drop_frame: bool = False) -> str:
    """SMPTE timecode for EDL output.

    Drop-frame is only meaningful for 29.97 and 59.94; callers that ask for it
    at other rates get non-drop, which is what every NLE expects.
    """
    nominal = int(round(float(fps)))
    if nominal <= 0:
        nominal = 25
    frames = frame_at(max(0.0, seconds), fps)

    if drop_frame and nominal in (30, 60):
        drop = 2 * (nominal // 30)
        frames_per_10min = nominal * 60 * 10 - 9 * drop
        frames_per_min = nominal * 60 - drop
        d, m = divmod(frames, frames_per_10min)
        if m < drop:
            m += drop
        frames += 9 * drop * d + drop * ((m - drop) // frames_per_min)
        sep = ";"
    else:
        sep = ":"

    total_seconds, frame = divmod(frames, nominal)
    minutes, second = divmod(total_seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours % 24:02d}:{minute:02d}:{second:02d}{sep}{frame:02d}"


def format_duration(seconds: float) -> str:
    """Human duration: 1h 02m 03.4s / 2m 03.4s / 3.4s."""
    seconds = max(0.0, float(seconds))
    hours, rem = divmod(seconds, 3600.0)
    minutes, secs = divmod(rem, 60.0)
    if hours >= 1:
        return f"{int(hours)}h {int(minutes):02d}m {secs:04.1f}s"
    if minutes >= 1:
        return f"{int(minutes)}m {secs:04.1f}s"
    return f"{secs:.1f}s"


def format_timestamp(seconds: float, *, sep: str = ",", hours_digits: int = 2,
                     centiseconds: bool = False) -> str:
    """Subtitle timestamp. SRT uses 00:00:01,250; ASS uses 0:00:01.25."""
    seconds = max(0.0, float(seconds))
    if centiseconds:
        total = int(round(seconds * 100))
        hours, rem = divmod(total, 360000)
        minutes, rem = divmod(rem, 6000)
        secs, frac = divmod(rem, 100)
        return f"{hours:0{hours_digits}d}:{minutes:02d}:{secs:02d}{sep}{frac:02d}"
    total = int(round(seconds * 1000))
    hours, rem = divmod(total, 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:0{hours_digits}d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def ensure_output_path(path: Path, *, force: bool, kind: str = "output") -> Path:
    """Refuse to clobber an existing file unless --force was given."""
    path = Path(path)
    if path.exists() and not force:
        raise UserError(
            f"{kind} already exists: {path}",
            hint="re-run with --force to overwrite it",
        )
    if path.exists() and path.is_dir():
        raise UserError(f"{kind} path is a directory, not a file: {path}")
    parent = path.parent if str(path.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    return path


def write_text_atomic(path: Path, text: str, *, encoding: str = "utf-8",
                      newline: str = "\n") -> Path:
    """Write via a sibling temp file then rename, so failures leave no stub."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline=newline) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    log.debug("wrote %s (%d bytes)", path, len(text.encode(encoding)))
    return path


def write_json_atomic(path: Path, payload: Any, *, indent: int = 2) -> Path:
    text = json.dumps(payload, indent=indent, ensure_ascii=False, sort_keys=False)
    return write_text_atomic(path, text + "\n")


def read_json(path: Path) -> Any:
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise UserError(f"file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise UserError(f"{path} is not valid JSON: {exc}") from exc


@dataclass
class TempWorkspace:
    """A temp directory that is always removed, including on Ctrl-C."""

    root: Path
    keep: bool = False

    def path(self, name: str) -> Path:
        return self.root / name

    def cleanup(self) -> None:
        if self.keep:
            log.info("keeping temp directory %s", self.root)
            return
        shutil.rmtree(self.root, ignore_errors=True)
        log.debug("removed temp directory %s", self.root)


@contextlib.contextmanager
def temp_workspace(prefix: str = "roughcut-", *, keep: bool = False,
                   parent: Path | None = None) -> Iterator[TempWorkspace]:
    root = Path(tempfile.mkdtemp(prefix=prefix, dir=str(parent) if parent else None))
    workspace = TempWorkspace(root=root, keep=keep)
    log.debug("temp workspace %s", root)
    try:
        yield workspace
    finally:
        workspace.cleanup()


def clamp(value: float, low: float, high: float) -> float:
    if high < low:
        return low
    return max(low, min(high, value))


def is_close(a: float, b: float, tol: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=tol)
