"""Analysis orchestration and the on-disk cache.

Everything expensive - silence detection and transcription - is cached under
``<cache_dir>/<fingerprint>/``. The fingerprint is content-derived, so a
re-run on the same footage is instant and a re-encode of it is not mistaken
for the original.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Config
from .errors import ProcessingError
from .ffmpeg import Toolchain
from .logging_setup import get_logger
from .models import Analysis, MediaInfo, SilenceSpan, Transcript
from .probe import probe
from .silence import detect_silence
from .transcribe import transcribe
from .util import file_fingerprint, params_key, read_json, temp_workspace, write_json_atomic

log = get_logger("analyze")

ANALYSIS_FILENAME = "analysis.json"


def cache_dir_for(cache_root: Path, fingerprint: str) -> Path:
    path = Path(cache_root) / fingerprint
    path.mkdir(parents=True, exist_ok=True)
    return path


def analysis_path(cache_root: Path, fingerprint: str) -> Path:
    return cache_dir_for(cache_root, fingerprint) / ANALYSIS_FILENAME


def _load_cached(path: Path, expected_key: str, label: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except Exception as exc:  # noqa: BLE001 - a corrupt cache is not fatal
        log.warning("ignoring unreadable %s cache %s: %s", label, path, exc)
        return None
    if not isinstance(payload, dict) or payload.get("key") != expected_key:
        log.debug("%s cache miss (settings changed)", label)
        return None
    log.info("reusing cached %s from %s", label, path)
    return payload


def analyse(
    tools: Toolchain,
    source: Path,
    config: Config,
    *,
    cache_root: Path,
    silence_threshold: str | float,
    min_silence: float,
    model: str,
    device: str,
    compute_type: str,
    language: str,
    beam_size: int,
    vad_filter: bool,
    skip_transcribe: bool = False,
    refresh: bool = False,
    show_progress: bool = True,
    keep_temp: bool = False,
) -> Analysis:
    """Probe, detect silence and transcribe, using the cache where possible."""
    info: MediaInfo = probe(tools, source)
    fingerprint = file_fingerprint(Path(info.path))
    cache = cache_dir_for(cache_root, fingerprint)
    log.info("cache directory: %s", cache)

    silence_key = params_key(threshold=str(silence_threshold), min_silence=min_silence)
    silence_file = cache / f"silence-{silence_key}.json"
    cached = None if refresh else _load_cached(silence_file, silence_key, "silence")
    if cached is not None:
        silences = [SilenceSpan.from_dict(s) for s in cached.get("silences", [])]
    else:
        silences = detect_silence(
            tools, Path(info.path),
            duration=info.duration,
            threshold=silence_threshold,
            min_duration=min_silence,
            show_progress=show_progress,
        )
        write_json_atomic(silence_file, {
            "key": silence_key,
            "source": info.path,
            "silences": [s.to_dict() for s in silences],
        })

    transcript_key = params_key(
        model=model, device=device, compute_type=compute_type,
        language=language, beam_size=beam_size, vad_filter=vad_filter,
    )
    transcript_file = cache / f"transcript-{transcript_key}.json"
    transcript = Transcript()
    if skip_transcribe:
        cached = _load_cached(transcript_file, transcript_key, "transcript")
        if cached is not None:
            transcript = Transcript.from_dict(cached.get("transcript", {}))
        else:
            log.warning("skipping transcription: filler and retake detection and "
                        "subtitle export will be unavailable")
    else:
        cached = None if refresh else _load_cached(transcript_file, transcript_key, "transcript")
        if cached is not None:
            transcript = Transcript.from_dict(cached.get("transcript", {}))
        else:
            with temp_workspace("roughcut-asr-", keep=keep_temp) as workspace:
                transcript = transcribe(
                    tools, Path(info.path), workspace.root,
                    model_size=model, device=device, compute_type=compute_type,
                    language=language, beam_size=beam_size, vad_filter=vad_filter,
                    duration=info.duration, show_progress=show_progress,
                )
            write_json_atomic(transcript_file, {
                "key": transcript_key,
                "source": info.path,
                "transcript": transcript.to_dict(),
            })

    analysis = Analysis(
        source=info.path,
        fingerprint=fingerprint,
        media=info,
        silences=silences,
        transcript=transcript,
        settings={
            "silence_threshold": str(silence_threshold),
            "min_silence": min_silence,
            "model": model,
            "device": device,
            "compute_type": compute_type,
            "language": language,
            "beam_size": beam_size,
            "vad_filter": vad_filter,
            "transcribed": not skip_transcribe or bool(transcript.segments),
        },
    )
    write_json_atomic(analysis_path(cache_root, fingerprint), analysis.to_dict())
    return analysis


def load_analysis(cache_root: Path, source: Path) -> Analysis:
    """Load a previously written analysis for a source file."""
    fingerprint = file_fingerprint(Path(source))
    path = analysis_path(cache_root, fingerprint)
    if not path.is_file():
        raise ProcessingError(
            f"no cached analysis for {Path(source).name}",
            hint=f"run: roughcut analyze {Path(source).name}",
        )
    return Analysis.from_dict(read_json(path))
