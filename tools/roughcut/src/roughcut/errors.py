"""Exception hierarchy for roughcut.

Every exception carries the process exit code the CLI should return:

    0  success
    1  user error (bad flag, missing file, refused overwrite)
    2  dependency missing (ffmpeg, ffprobe, faster-whisper)
    3  processing failure (ffmpeg died, unparsable output, empty cutlist)
"""

from __future__ import annotations

from typing import Sequence


class RoughcutError(Exception):
    """Base class for every error roughcut raises deliberately."""

    exit_code: int = 3

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:  # pragma: no cover - trivial
        if self.hint:
            return f"{self.message}\n\nHint: {self.hint}"
        return self.message


class UserError(RoughcutError):
    """The invocation was wrong: bad path, bad value, refused overwrite."""

    exit_code = 1


class DependencyError(RoughcutError):
    """A required external binary or optional Python package is missing."""

    exit_code = 2


class ProcessingError(RoughcutError):
    """Something failed while doing real work."""

    exit_code = 3


class FFmpegError(ProcessingError):
    """An ffmpeg/ffprobe invocation returned non-zero.

    The actual stderr from the tool is preserved verbatim - a silent ffmpeg
    failure must never be mistaken for success.
    """

    def __init__(
        self,
        command: Sequence[str],
        returncode: int,
        stderr: str,
        *,
        context: str | None = None,
    ) -> None:
        self.command = list(command)
        self.returncode = returncode
        self.stderr = stderr or "<no stderr captured>"
        self.context = context
        rendered = " ".join(_shell_quote(part) for part in self.command)
        head = context or "ffmpeg failed"
        message = (
            f"{head} (exit code {returncode})\n"
            f"command: {rendered}\n"
            f"--- ffmpeg stderr ---\n{_tail(self.stderr)}"
        )
        super().__init__(message)


def _tail(text: str, max_lines: int = 40) -> str:
    lines = text.strip().splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    kept = lines[-max_lines:]
    return "\n".join([f"... ({len(lines) - max_lines} earlier lines omitted)", *kept])


def _shell_quote(part: str) -> str:
    if part and all(c.isalnum() or c in "-_./:=" for c in part):
        return part
    return "'" + part.replace("'", "'\"'\"'") + "'"
