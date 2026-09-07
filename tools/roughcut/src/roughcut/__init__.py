"""roughcut - turn raw talking-head footage into a rough cut you can polish.

The primary output is always a cutlist, never a rendered video. Rendering is
opt-in via ``roughcut preview``.
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = [
    "__version__",
    "Analysis",
    "Caption",
    "Cutlist",
    "FlaggedCut",
    "MediaInfo",
    "Segment",
    "SilenceSpan",
    "Transcript",
    "Word",
    "build_segments",
    "main",
]

from .models import (  # noqa: E402
    Analysis,
    Caption,
    Cutlist,
    FlaggedCut,
    MediaInfo,
    Segment,
    SilenceSpan,
    Transcript,
    Word,
)
from .cutlist import build_segments  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Entry point kept out of module import time so ``-h`` stays fast."""
    from .cli import main as _main

    return _main(argv)
