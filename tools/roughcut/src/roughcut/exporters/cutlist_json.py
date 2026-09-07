"""The canonical cutlist format.

Deliberately boring JSON: an editor can open it, delete a segment, change a
timestamp, and hand it back to ``roughcut preview`` or ``roughcut subs``.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..cutlist import validate_segments
from ..errors import UserError
from ..models import Cutlist
from ..util import read_json


def render_cutlist_json(cutlist: Cutlist) -> str:
    return json.dumps(cutlist.to_dict(), indent=2, ensure_ascii=False) + "\n"


def load_cutlist(path: Path, *, validate: bool = True) -> Cutlist:
    """Load a cutlist, including one a human has edited by hand."""
    payload = read_json(path)
    if not isinstance(payload, dict) or "segments" not in payload:
        raise UserError(
            f"{path} does not look like a roughcut cutlist",
            hint="it needs at least a 'media' object and a 'segments' array",
        )
    if "media" not in payload:
        raise UserError(f"{path} is missing its 'media' block")
    try:
        cutlist = Cutlist.from_dict(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise UserError(f"{path} is malformed: {exc}") from exc
    if validate:
        validate_segments(cutlist.segments, cutlist.media.duration)
    return cutlist
