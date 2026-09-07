"""Configuration: built-in defaults <- roughcut.toml <- CLI flags.

A bare ``roughcut cut video.mp4`` works with no config file at all. When a
``roughcut.toml`` sits in the working directory (or any parent), it overrides
the built-in defaults; explicit CLI flags override both.
"""

from __future__ import annotations

import copy
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .errors import UserError
from .logging_setup import get_logger

log = get_logger("config")

CONFIG_FILENAME = "roughcut.toml"

DEFAULTS: dict[str, dict[str, Any]] = {
    "general": {
        "cache_dir": ".roughcut",
        "output_dir": ".",
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffprobe",
        "keep_temp": False,
    },
    "analyze": {
        "silence_threshold": "-32dB",
        "min_silence": 0.35,
        "model": "small",
        "device": "auto",
        "compute_type": "auto",
        "language": "",
        "beam_size": 5,
        "vad_filter": True,
    },
    "cut": {
        "max_silence": 0.6,
        "padding": 0.15,
        "min_gap": 0.25,
        "min_clip": 0.4,
        "retake_window": 30.0,
        "retake_threshold": 0.86,
        "retake_min_words": 4,
        "head_trim": 0.0,
        "tail_trim": 0.0,
        "fillers": ["um", "uh", "erm", "ah", "hmm", "like", "you know",
                    "i mean", "sort of", "kind of", "basically", "literally"],
    },
    "preview": {
        "mode": "auto",
        "video_codec": "libx264",
        "crf": 18,
        "preset": "medium",
        "audio_codec": "aac",
        "audio_bitrate": "192k",
        "burn_subs": False,
    },
    "audio": {
        "target_lufs": -14.0,
        "true_peak": -1.0,
        "lra": 11.0,
        "denoise": False,
        "denoise_strength": 12.0,
        "highpass": False,
        "highpass_hz": 80,
        "codec": "aac",
        "bitrate": "192k",
    },
    "subs": {
        "chars_per_line": 42,
        "max_lines": 2,
        "max_duration": 6.0,
        "min_duration": 0.8,
        "pause_threshold": 0.45,
        "font": "DejaVu Sans",
        "font_size": 54,
        "outline": 3.0,
        "shadow": 2.0,
        "margin_v": 90,
        "primary_colour": "&H00FFFFFF",
        "outline_colour": "&H00000000",
    },
    "thumbs": {
        "count": 8,
        "candidates": 120,
        "avoid_cut_seconds": 1.0,
        "sheet_columns": 4,
        "min_brightness": 25.0,
        "max_brightness": 235.0,
    },
    "proxy": {
        "codec": "prores",
        "height": 720,
        "audio_codec": "pcm_s16le",
    },
}

DEFAULT_CONFIG_TEXT = '''\
# roughcut.toml - every value here is optional; CLI flags win over this file.
# Delete anything you do not want to override.

[general]
cache_dir = ".roughcut"   # where analysis JSON is cached, keyed by file hash
output_dir = "."          # where cutlist.json / timeline.fcpxml / cuts.edl land
ffmpeg = "ffmpeg"         # absolute path if ffmpeg is not on PATH
ffprobe = "ffprobe"
keep_temp = false         # true keeps the scratch dir for debugging

[analyze]
silence_threshold = "-32dB"  # anything quieter than this counts as silence
min_silence = 0.35           # seconds; silencedetect ignores shorter dips
model = "small"              # faster-whisper model: tiny/base/small/medium/large-v3
device = "auto"              # auto | cpu | cuda
compute_type = "auto"        # auto | int8 | int8_float16 | float16 | float32
language = ""                # "" = autodetect, or "en", "de", ...
beam_size = 5
vad_filter = true            # skip non-speech before transcribing (faster, cleaner)

[cut]
max_silence = 0.6      # silence longer than this gets cut
padding = 0.15         # breathing room left on each side of a kept segment
min_gap = 0.25         # kept segments closer than this are merged
min_clip = 0.4         # kept segments shorter than this are dropped
retake_window = 30.0   # seconds to look back for a repeated phrase
retake_threshold = 0.86  # 0-1 fuzzy similarity needed to call it a retake
retake_min_words = 4     # ignore repeats shorter than this
head_trim = 0.0        # seconds to always drop from the start of the source
tail_trim = 0.0        # seconds to always drop from the end of the source
fillers = ["um", "uh", "erm", "ah", "hmm", "like", "you know",
           "i mean", "sort of", "kind of", "basically", "literally"]

[preview]
mode = "auto"          # auto | copy | encode. auto = stream copy when cuts land
                       # on keyframes, otherwise re-encode for frame accuracy
video_codec = "libx264"
crf = 18
preset = "medium"
audio_codec = "aac"
audio_bitrate = "192k"
burn_subs = false

[audio]
target_lufs = -14.0    # YouTube's integrated loudness target
true_peak = -1.0       # dBTP ceiling
lra = 11.0             # loudness range
denoise = false
denoise_strength = 12.0  # afftdn noise reduction in dB
highpass = false
highpass_hz = 80       # kills room rumble
codec = "aac"
bitrate = "192k"

[subs]
chars_per_line = 42
max_lines = 2
max_duration = 6.0     # seconds a single caption may stay on screen
min_duration = 0.8
pause_threshold = 0.45 # a gap this long between words forces a caption break
font = "DejaVu Sans"
font_size = 54
outline = 3.0
shadow = 2.0
margin_v = 90          # bottom safe-area margin in pixels
primary_colour = "&H00FFFFFF"
outline_colour = "&H00000000"

[thumbs]
count = 8              # how many stills to keep
candidates = 120       # how many frames to score before picking
avoid_cut_seconds = 1.0  # stay this far away from a cut point
sheet_columns = 4
min_brightness = 25.0  # reject crushed frames
max_brightness = 235.0 # reject blown frames

[proxy]
codec = "prores"       # prores | dnxhr
height = 720
audio_codec = "pcm_s16le"
'''


@dataclass
class Config:
    """Merged configuration, addressed as ``config.get("cut.padding")``."""

    data: dict[str, dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(DEFAULTS))
    source_path: Path | None = None

    def section(self, name: str) -> dict[str, Any]:
        return self.data.get(name, {})

    def get(self, dotted: str, default: Any = None) -> Any:
        section, _, key = dotted.partition(".")
        if not key:
            raise ValueError(f"config key must be 'section.key', got {dotted!r}")
        return self.data.get(section, {}).get(key, default)

    def resolve(self, dotted: str, override: Any = None, default: Any = None) -> Any:
        """CLI override wins when it is not None, otherwise the config value."""
        if override is not None:
            return override
        value = self.get(dotted, None)
        return default if value is None else value

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)


def _deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def find_config(start: Path | None = None) -> Path | None:
    """Walk up from ``start`` looking for roughcut.toml."""
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        path = candidate / CONFIG_FILENAME
        if path.is_file():
            return path
    return None


def load_config(explicit: Path | None = None, *, search_from: Path | None = None) -> Config:
    """Load configuration, raising UserError on a malformed or missing file."""
    path = explicit
    if path is not None:
        path = Path(path)
        if not path.is_file():
            raise UserError(f"config file not found: {path}")
    else:
        path = find_config(search_from)

    config = Config()
    if path is None:
        log.debug("no %s found, using built-in defaults", CONFIG_FILENAME)
        return config

    try:
        with path.open("rb") as handle:
            parsed = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise UserError(f"{path} is not valid TOML: {exc}") from exc
    except OSError as exc:
        raise UserError(f"cannot read {path}: {exc}") from exc

    unknown = sorted(set(parsed) - set(DEFAULTS))
    if unknown:
        log.warning("%s: ignoring unknown section(s): %s", path, ", ".join(unknown))

    _deep_merge(config.data, {k: v for k, v in parsed.items() if k in DEFAULTS})
    config.source_path = path
    log.info("loaded config from %s", path)
    return config
