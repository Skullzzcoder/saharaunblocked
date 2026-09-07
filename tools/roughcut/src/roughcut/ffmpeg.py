"""Every interaction with the ffmpeg toolchain lives here.

Rules enforced by this module:
  * the binaries are located and version-checked before any command runs;
  * stderr is always captured and the return code is always checked;
  * a non-zero exit raises FFmpegError carrying the real ffmpeg message;
  * a command that "succeeds" but leaves a zero-byte output is a failure.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .errors import DependencyError, FFmpegError, ProcessingError
from .logging_setup import get_logger

log = get_logger("ffmpeg")

_INSTALL_HINT = (
    "install ffmpeg (it ships ffprobe too):\n"
    "  macOS:          brew install ffmpeg\n"
    "  Debian/Ubuntu:  sudo apt install ffmpeg\n"
    "  Fedora:         sudo dnf install ffmpeg\n"
    "  Windows:        winget install Gyan.FFmpeg\n"
    "or point roughcut at it: roughcut --ffmpeg /path/to/ffmpeg --ffprobe /path/to/ffprobe"
)


@dataclass(frozen=True)
class Toolchain:
    """Resolved absolute paths to the external binaries, plus versions."""

    ffmpeg: str
    ffprobe: str
    ffmpeg_version: str
    ffprobe_version: str


def _resolve_binary(name: str, configured: str) -> str:
    candidate = Path(configured).expanduser()
    if candidate.is_absolute() or os.sep in configured:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        raise DependencyError(
            f"{name} not found or not executable at {candidate}", hint=_INSTALL_HINT
        )
    found = shutil.which(configured)
    if not found:
        raise DependencyError(f"{name} not found on PATH", hint=_INSTALL_HINT)
    return found


def _version_of(binary: str) -> str:
    try:
        result = subprocess.run(
            [binary, "-version"], capture_output=True, text=True, timeout=30,
            encoding="utf-8", errors="replace",
        )
    except OSError as exc:
        raise DependencyError(f"cannot execute {binary}: {exc}", hint=_INSTALL_HINT) from exc
    except subprocess.TimeoutExpired as exc:
        raise DependencyError(f"{binary} -version timed out", hint=_INSTALL_HINT) from exc
    if result.returncode != 0:
        raise DependencyError(
            f"{binary} -version exited {result.returncode}: {result.stderr.strip()}",
            hint=_INSTALL_HINT,
        )
    first = (result.stdout or result.stderr).splitlines()
    return first[0].strip() if first else "unknown"


def detect_toolchain(ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> Toolchain:
    """Locate ffmpeg and ffprobe or raise DependencyError (exit code 2)."""
    ffmpeg_path = _resolve_binary("ffmpeg", ffmpeg)
    ffprobe_path = _resolve_binary("ffprobe", ffprobe)
    tools = Toolchain(
        ffmpeg=ffmpeg_path,
        ffprobe=ffprobe_path,
        ffmpeg_version=_version_of(ffmpeg_path),
        ffprobe_version=_version_of(ffprobe_path),
    )
    log.debug("ffmpeg:  %s (%s)", tools.ffmpeg, tools.ffmpeg_version)
    log.debug("ffprobe: %s (%s)", tools.ffprobe, tools.ffprobe_version)
    return tools


def has_filter(tools: Toolchain, name: str) -> bool:
    """True when this ffmpeg build exposes the named filter."""
    try:
        result = subprocess.run(
            [tools.ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True,
            timeout=30, encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if result.returncode != 0:
        return False
    needle = f" {name} "
    return any(needle in line for line in result.stdout.splitlines())


def run(
    command: Sequence[str],
    *,
    context: str,
    timeout: float | None = None,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command, capture both streams, and raise on failure."""
    log.debug("run: %s", " ".join(command))
    started = time.monotonic()
    try:
        result = subprocess.run(
            list(command),
            input=stdin_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise DependencyError(f"{command[0]} disappeared: {exc}", hint=_INSTALL_HINT) from exc
    except subprocess.TimeoutExpired as exc:
        raise ProcessingError(f"{context}: timed out after {timeout}s") from exc
    except OSError as exc:
        raise ProcessingError(f"{context}: cannot run {command[0]}: {exc}") from exc

    log.debug("%s finished in %.2fs (exit %d)", context, time.monotonic() - started,
              result.returncode)
    if result.returncode != 0:
        raise FFmpegError(command, result.returncode, result.stderr, context=context)
    return result


def probe_json(tools: Toolchain, path: Path, *extra: str) -> dict:
    """Run ffprobe with JSON output and parse it."""
    command = [
        tools.ffprobe, "-hide_banner", "-loglevel", "error",
        "-print_format", "json", "-show_format", "-show_streams", *extra, str(path),
    ]
    result = run(command, context=f"probing {path.name}", timeout=120)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ProcessingError(
            f"ffprobe returned unparsable JSON for {path}: {exc}\n{result.stdout[:500]}"
        ) from exc


def verify_output(path: Path, *, context: str, min_bytes: int = 1024) -> Path:
    """Guarantee an ffmpeg run actually produced something usable."""
    if not path.exists():
        raise ProcessingError(f"{context}: ffmpeg reported success but {path} does not exist")
    size = path.stat().st_size
    if size < min_bytes:
        path.unlink(missing_ok=True)
        raise ProcessingError(
            f"{context}: ffmpeg produced a {size}-byte file, which cannot be valid "
            f"(removed {path})"
        )
    return path


class ProgressBar:
    """A real progress bar fed by ffmpeg's -progress stream."""

    WIDTH = 34

    def __init__(self, total: float, label: str, *, enabled: bool = True,
                 stream=None) -> None:
        self.total = max(0.001, float(total))
        self.label = label
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = enabled and self.stream.isatty()
        self._last_render = 0.0
        self._done = False

    def update(self, seconds: float, *, speed: str = "") -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if now - self._last_render < 0.1 and seconds < self.total:
            return
        self._last_render = now
        fraction = min(1.0, max(0.0, seconds / self.total))
        filled = int(self.WIDTH * fraction)
        bar = "#" * filled + "-" * (self.WIDTH - filled)
        suffix = f" {speed}" if speed else ""
        self.stream.write(
            f"\r{self.label} [{bar}] {fraction * 100:5.1f}%  "
            f"{seconds:7.1f}s/{self.total:.1f}s{suffix}   "
        )
        self.stream.flush()

    def finish(self, message: str = "done") -> None:
        if self._done:
            return
        self._done = True
        if not self.enabled:
            return
        bar = "#" * self.WIDTH
        self.stream.write(f"\r{self.label} [{bar}] 100.0%  {message}{' ' * 12}\n")
        self.stream.flush()


def _drain(stream, sink: list[str]) -> None:
    for line in iter(stream.readline, ""):
        sink.append(line)
    stream.close()


def run_with_progress(
    tools: Toolchain,
    args: Sequence[str],
    *,
    total_duration: float,
    label: str,
    context: str,
    show_progress: bool = True,
    on_progress: Callable[[float], None] | None = None,
    bar: "ProgressBar | None" = None,
    progress_offset: float = 0.0,
    loglevel: str = "error",
) -> str:
    """Run ffmpeg with -progress on stdout and draw a real progress bar.

    ``args`` must not include the ffmpeg binary itself or -progress flags.
    Returns the captured stderr. Raises FFmpegError on a non-zero exit.

    Pass ``bar`` and ``progress_offset`` to feed one shared bar from a series
    of invocations, as the preview renderer does across its segments.

    ``loglevel`` has to be raised to "info" for filters that report their
    findings through the log - silencedetect is the one that matters here.
    """
    command = [
        tools.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", loglevel,
        "-progress", "pipe:1", "-nostats", *args,
    ]
    log.debug("run: %s", " ".join(command))

    owns_bar = bar is None
    if owns_bar:
        bar = ProgressBar(total_duration, label, enabled=show_progress)
    stderr_lines: list[str] = []

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except FileNotFoundError as exc:
        raise DependencyError(f"{tools.ffmpeg} disappeared: {exc}", hint=_INSTALL_HINT) from exc
    except OSError as exc:
        raise ProcessingError(f"{context}: cannot run ffmpeg: {exc}") from exc

    stderr_thread = threading.Thread(
        target=_drain, args=(process.stderr, stderr_lines), daemon=True
    )
    stderr_thread.start()

    speed = ""
    try:
        assert process.stdout is not None
        for line in process.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" or key == "out_time_ms":
                # out_time_ms is microseconds in every ffmpeg release to date;
                # both keys are handled the same way on purpose.
                try:
                    seconds = max(0.0, int(value) / 1_000_000.0)
                except ValueError:
                    continue
                bar.update(progress_offset + seconds, speed=speed)
                if on_progress is not None:
                    on_progress(seconds)
            elif key == "speed":
                speed = value.strip()
            elif key == "progress" and value.strip() == "end":
                bar.update(progress_offset + total_duration, speed=speed)
        process.stdout.close()
        returncode = process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            process.kill()
        if owns_bar:
            bar.finish("interrupted")
        raise
    finally:
        stderr_thread.join(timeout=5)

    stderr = "".join(stderr_lines)
    if returncode != 0:
        if owns_bar:
            bar.finish("failed")
        raise FFmpegError(command, returncode, stderr, context=context)
    if owns_bar:
        bar.finish()
    return stderr


def escape_filter_path(path: Path | str) -> str:
    """Escape a path for use inside an ffmpeg filtergraph argument.

    Filtergraphs treat ``\\``, ``:``, ``'``, ``[`` and ``]`` specially, which
    is exactly what breaks unicode paths with spaces on Windows shares.
    """
    text = str(path)
    text = text.replace("\\", "\\\\")
    for char in (":", "'", "[", "]", ","):
        text = text.replace(char, "\\" + char)
    return text


def format_concat_file(paths: Iterable[Path]) -> str:
    """Build a concat demuxer list. Single quotes inside names are escaped."""
    lines = []
    for path in paths:
        text = str(Path(path).resolve()).replace("'", "'\\''")
        lines.append(f"file '{text}'")
    return "\n".join(lines) + "\n"
