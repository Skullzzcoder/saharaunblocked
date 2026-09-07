"""Local speech-to-text with faster-whisper.

Nothing leaves the machine. The model is downloaded once by faster-whisper
itself into its own cache; roughcut only caches the resulting transcript JSON.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .errors import DependencyError, ProcessingError
from .ffmpeg import ProgressBar, Toolchain, run, verify_output
from .logging_setup import get_logger
from .models import Transcript, TranscriptSegment, Word

log = get_logger("transcribe")

_INSTALL_HINT = (
    "install the transcription extra:\n"
    "  pip install 'roughcut[transcribe]'\n"
    "or directly:\n"
    "  pip install faster-whisper"
)

MODEL_SIZES = (
    "tiny", "tiny.en", "base", "base.en", "small", "small.en",
    "medium", "medium.en", "large-v1", "large-v2", "large-v3", "distil-large-v3",
)


def _load_whisper():
    try:
        from faster_whisper import WhisperModel  # type: ignore import-not-found
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise DependencyError(
            f"faster-whisper is not installed ({exc})", hint=_INSTALL_HINT
        ) from exc
    return WhisperModel


def extract_audio(tools: Toolchain, source: Path, destination: Path) -> Path:
    """Decode the first audio stream to 16 kHz mono WAV for the recogniser.

    Feeding whisper a normalised WAV instead of the original container avoids a
    whole class of decoder surprises with phone and screen-recording footage.
    """
    command = [
        tools.ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(source),
        "-map", "0:a:0",
        "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(destination),
    ]
    run(command, context=f"extracting audio from {source.name}", timeout=None)
    return verify_output(destination, context="audio extraction", min_bytes=128)


def transcribe(
    tools: Toolchain,
    source: Path,
    workdir: Path,
    *,
    model_size: str = "small",
    device: str = "auto",
    compute_type: str = "auto",
    language: str = "",
    beam_size: int = 5,
    vad_filter: bool = True,
    duration: float = 0.0,
    show_progress: bool = True,
) -> Transcript:
    """Transcribe with word-level timestamps."""
    WhisperModel = _load_whisper()

    if model_size not in MODEL_SIZES:
        log.warning("unrecognised model size %r - passing it to faster-whisper anyway "
                    "(known sizes: %s)", model_size, ", ".join(MODEL_SIZES))

    resolved_compute = compute_type
    if compute_type == "auto":
        resolved_compute = "float16" if device == "cuda" else "int8"

    log.info("loading whisper model %r (device=%s, compute_type=%s)",
             model_size, device, resolved_compute)
    try:
        model = WhisperModel(model_size, device=device, compute_type=resolved_compute)
    except Exception as exc:  # noqa: BLE001 - ctranslate2 raises bare RuntimeError
        raise ProcessingError(
            f"could not load whisper model {model_size!r}: {exc}",
            hint="try a smaller model (--model tiny) or force CPU with --device cpu",
        ) from exc

    workdir.mkdir(parents=True, exist_ok=True)
    wav = extract_audio(tools, source, workdir / "speech-16k.wav")

    log.info("transcribing %s", source.name)
    bar = ProgressBar(duration or 1.0, "transcribe", enabled=show_progress and duration > 0)
    try:
        segments_iter, info = model.transcribe(
            str(wav),
            language=language or None,
            beam_size=max(1, int(beam_size)),
            word_timestamps=True,
            vad_filter=bool(vad_filter),
        )
        segments: list[TranscriptSegment] = []
        for raw in segments_iter:
            words = [
                Word(
                    start=float(w.start),
                    end=float(w.end),
                    text=str(w.word).strip(),
                    probability=float(getattr(w, "probability", 1.0) or 0.0),
                )
                for w in (getattr(raw, "words", None) or [])
                if w.start is not None and w.end is not None and str(w.word).strip()
            ]
            segment = TranscriptSegment(
                start=float(raw.start),
                end=float(raw.end),
                text=str(raw.text).strip(),
                words=words,
            )
            segments.append(segment)
            bar.update(segment.end)
    except KeyboardInterrupt:
        bar.finish("interrupted")
        raise
    except Exception as exc:  # noqa: BLE001 - surface whatever the backend threw
        bar.finish("failed")
        raise ProcessingError(f"transcription failed: {exc}") from exc
    bar.finish()

    transcript = Transcript(
        segments=segments,
        language=str(getattr(info, "language", "") or language or ""),
        language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
        model=model_size,
        duration=float(getattr(info, "duration", duration) or duration),
    )
    log.info("transcribed %d segments / %d words (language=%s)",
             len(transcript.segments), len(transcript.words), transcript.language or "?")
    if not transcript.segments:
        log.warning("the transcript is empty - filler and retake detection will find "
                    "nothing. Check that %s actually contains speech.", source.name)
    return transcript


def transcript_settings(**kwargs: Any) -> dict[str, Any]:
    """The subset of settings that invalidates a cached transcript."""
    keys = ("model", "device", "compute_type", "language", "beam_size", "vad_filter")
    return {k: kwargs.get(k) for k in keys}
