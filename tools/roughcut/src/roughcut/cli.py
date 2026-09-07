"""Command line interface.

Exit codes:
    0  success
    1  user error
    2  dependency missing
    3  processing failure
  130  interrupted (Ctrl-C)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .analyze import analyse
from .config import CONFIG_FILENAME, Config, DEFAULT_CONFIG_TEXT, load_config
from .cutlist import (
    build_segments,
    cut_points,
    snap_segments,
    validate_segments,
)
from .errors import DependencyError, ProcessingError, RoughcutError, UserError
from .exporters import load_cutlist, render_cutlist_json, render_edl, render_fcpxml
from .exporters.fcpxml import render_notes
from .ffmpeg import Toolchain, detect_toolchain
from .fillers import find_fillers, summarise_fillers
from .logging_setup import configure_logging, get_logger
from .models import Analysis, Cutlist
from .probe import describe, probe, validate_input_path
from .retakes import find_retakes
from .subtitles import chunk_words, render_ass, render_srt, retime_captions
from .util import (
    ensure_output_path,
    format_duration,
    temp_workspace,
    write_text_atomic,
)

log = get_logger("cli")

EXIT_OK = 0
EXIT_USER = 1
EXIT_DEPENDENCY = 2
EXIT_PROCESSING = 3
EXIT_INTERRUPTED = 130

SUPPRESS = argparse.SUPPRESS


def _g(args: argparse.Namespace, name: str, default: Any = None) -> Any:
    """Read a possibly-suppressed argument."""
    return getattr(args, name, default)


# --------------------------------------------------------------------------- #
# argument parsing
# --------------------------------------------------------------------------- #

def _global_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-v", "--verbose", action="count", default=SUPPRESS,
                        help="-v for info, -vv for debug output")
    parser.add_argument("--quiet", action="store_true", default=SUPPRESS,
                        help="only report errors")
    parser.add_argument("--force", action="store_true", default=SUPPRESS,
                        help="overwrite existing output files")
    parser.add_argument("--config", metavar="PATH", default=SUPPRESS,
                        help=f"path to {CONFIG_FILENAME} (default: search upwards)")
    parser.add_argument("--cache-dir", metavar="DIR", default=SUPPRESS,
                        help="where cached analysis lives (default: .roughcut)")
    parser.add_argument("--ffmpeg", metavar="PATH", default=SUPPRESS,
                        help="path to the ffmpeg binary")
    parser.add_argument("--ffprobe", metavar="PATH", default=SUPPRESS,
                        help="path to the ffprobe binary")
    parser.add_argument("--no-progress", action="store_true", default=SUPPRESS,
                        help="disable progress bars")
    parser.add_argument("--keep-temp", action="store_true", default=SUPPRESS,
                        help="keep the scratch directory for debugging")
    return parser


def _analysis_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("analysis")
    group.add_argument("--silence-threshold", metavar="DB", default=SUPPRESS,
                       help="silence threshold, e.g. -32dB (default: -32dB)")
    group.add_argument("--min-silence", type=float, metavar="SEC", default=SUPPRESS,
                       help="shortest dip silencedetect will report (default: 0.35)")
    group.add_argument("--model", metavar="NAME", default=SUPPRESS,
                       help="faster-whisper model size (default: small)")
    group.add_argument("--device", choices=("auto", "cpu", "cuda"), default=SUPPRESS,
                       help="transcription device (default: auto)")
    group.add_argument("--compute-type", metavar="TYPE", default=SUPPRESS,
                       help="ctranslate2 compute type (default: auto)")
    group.add_argument("--language", metavar="CODE", default=SUPPRESS,
                       help="force a language instead of autodetecting")
    group.add_argument("--beam-size", type=int, metavar="N", default=SUPPRESS,
                       help="whisper beam size (default: 5)")
    group.add_argument("--no-vad", action="store_true", default=SUPPRESS,
                       help="disable the voice-activity filter before transcription")
    group.add_argument("--no-transcribe", action="store_true", default=SUPPRESS,
                       help="skip transcription (no fillers, retakes or subtitles)")
    group.add_argument("--refresh", action="store_true", default=SUPPRESS,
                       help="ignore cached analysis and redo the work")


def _cut_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("cutting")
    group.add_argument("--max-silence", type=float, metavar="SEC", default=SUPPRESS,
                       help="silence longer than this is cut (default: 0.6)")
    group.add_argument("--padding", type=float, metavar="SEC", default=SUPPRESS,
                       help="breathing room kept on each side of a cut (default: 0.15)")
    group.add_argument("--min-gap", type=float, metavar="SEC", default=SUPPRESS,
                       help="merge kept segments closer than this (default: 0.25)")
    group.add_argument("--min-clip", type=float, metavar="SEC", default=SUPPRESS,
                       help="drop kept segments shorter than this (default: 0.4)")
    group.add_argument("--head-trim", type=float, metavar="SEC", default=SUPPRESS,
                       help="always drop this much from the start")
    group.add_argument("--tail-trim", type=float, metavar="SEC", default=SUPPRESS,
                       help="always drop this much from the end")
    group.add_argument("--retake-window", type=float, metavar="SEC", default=SUPPRESS,
                       help="how far back to look for a repeated phrase (default: 30)")
    group.add_argument("--retake-threshold", type=float, metavar="0-1", default=SUPPRESS,
                       help="fuzzy match ratio needed to flag a retake (default: 0.86)")
    group.add_argument("--retake-min-words", type=int, metavar="N", default=SUPPRESS,
                       help="ignore repeated phrases shorter than this (default: 4)")
    group.add_argument("--filler", action="append", metavar="WORD", default=SUPPRESS,
                       help="add a filler word or phrase (repeatable)")
    group.add_argument("--no-fillers", action="store_true", default=SUPPRESS,
                       help="skip filler-word flagging")
    group.add_argument("--no-retakes", action="store_true", default=SUPPRESS,
                       help="skip retake flagging")
    group.add_argument("--no-snap", action="store_true", default=SUPPRESS,
                       help="do not snap cut points to frame boundaries")
    group.add_argument("-o", "--out-dir", metavar="DIR", default=SUPPRESS,
                       help="where to write cutlist.json / timeline.fcpxml / cuts.edl")


def _subs_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("subtitles")
    group.add_argument("--chars-per-line", type=int, metavar="N", default=SUPPRESS,
                       help="maximum characters per caption line (default: 42)")
    group.add_argument("--max-lines", type=int, metavar="N", default=SUPPRESS,
                       help="maximum lines per caption (default: 2)")
    group.add_argument("--max-duration", type=float, metavar="SEC", default=SUPPRESS,
                       help="longest a caption stays on screen (default: 6)")
    group.add_argument("--min-duration", type=float, metavar="SEC", default=SUPPRESS,
                       help="shortest a caption stays on screen (default: 0.8)")
    group.add_argument("--pause-threshold", type=float, metavar="SEC", default=SUPPRESS,
                       help="a word gap this long forces a caption break (default: 0.45)")
    group.add_argument("--font", metavar="NAME", default=SUPPRESS,
                       help="ASS font family (default: DejaVu Sans)")
    group.add_argument("--font-size", type=int, metavar="PX", default=SUPPRESS,
                       help="ASS font size at 1080p (default: 54)")
    group.add_argument("--outline", type=float, metavar="PX", default=SUPPRESS,
                       help="ASS outline thickness (default: 3)")
    group.add_argument("--shadow", type=float, metavar="PX", default=SUPPRESS,
                       help="ASS drop shadow distance (default: 2)")
    group.add_argument("--margin-v", type=int, metavar="PX", default=SUPPRESS,
                       help="bottom safe-area margin at 1080p (default: 90)")
    group.add_argument("--retime", action="store_true", default=SUPPRESS,
                       help="time the captions to the cut, not the source")
    group.add_argument("--cutlist", metavar="PATH", default=SUPPRESS,
                       help="cutlist to retime against (default: cutlist.json)")
    group.add_argument("-o", "--out-dir", metavar="DIR", default=SUPPRESS,
                       help="where to write the .srt and .ass")


def build_parser() -> argparse.ArgumentParser:
    globals_parser = _global_parser()
    parser = argparse.ArgumentParser(
        prog="roughcut",
        parents=[globals_parser],
        description="Turn raw talking-head footage into a rough cut for YouTube. "
                    "The default output is a cutlist, not a rendered video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "typical run:\n"
            "  roughcut analyze talk.mp4\n"
            "  roughcut cut talk.mp4\n"
            "  roughcut subs talk.mp4\n"
            "  roughcut preview talk.mp4 --burn-subs   # optional flattened MP4\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"roughcut {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    init_p = sub.add_parser("init", parents=[globals_parser],
                            help=f"write a commented {CONFIG_FILENAME}")
    init_p.add_argument("path", nargs="?", default=None,
                        help=f"where to write it (default: ./{CONFIG_FILENAME})")

    analyze_p = sub.add_parser("analyze", parents=[globals_parser],
                               help="probe, detect silence and transcribe")
    analyze_p.add_argument("input", help="source media file")
    _analysis_args(analyze_p)

    cut_p = sub.add_parser("cut", parents=[globals_parser],
                           help="build a cutlist and timeline exports")
    cut_p.add_argument("input", help="source media file")
    _analysis_args(cut_p)
    _cut_args(cut_p)

    preview_p = sub.add_parser("preview", parents=[globals_parser],
                               help="render the cutlist to an MP4 (opt-in)")
    preview_p.add_argument("input", help="source media file")
    _analysis_args(preview_p)
    _cut_args(preview_p)
    preview_p.add_argument("--cutlist", metavar="PATH", default=SUPPRESS,
                           help="cutlist to render (default: cutlist.json, else built)")
    preview_p.add_argument("--output", "-O", metavar="PATH", default=SUPPRESS,
                           help="output MP4 (default: <name>-preview.mp4)")
    preview_p.add_argument("--mode", choices=("auto", "copy", "encode"), default=SUPPRESS,
                           help="stream copy or re-encode (default: auto)")
    preview_p.add_argument("--crf", type=int, metavar="N", default=SUPPRESS,
                           help="x264 quality, lower is better (default: 18)")
    preview_p.add_argument("--preset", metavar="NAME", default=SUPPRESS,
                           help="x264 preset (default: medium)")
    preview_p.add_argument("--video-codec", metavar="NAME", default=SUPPRESS,
                           help="video encoder (default: libx264)")
    preview_p.add_argument("--audio-codec", metavar="NAME", default=SUPPRESS,
                           help="audio encoder (default: aac)")
    preview_p.add_argument("--audio-bitrate", metavar="RATE", default=SUPPRESS,
                           help="audio bitrate (default: 192k)")
    preview_p.add_argument("--burn-subs", action="store_true", default=SUPPRESS,
                           help="burn styled subtitles into the picture")
    preview_p.add_argument("--subs", metavar="PATH", default=SUPPRESS,
                           help="subtitle file to burn (default: generate one)")

    audio_p = sub.add_parser("audio", parents=[globals_parser],
                             help="two-pass loudness normalisation for YouTube")
    audio_p.add_argument("input", help="source media file")
    audio_p.add_argument("--output", "-O", metavar="PATH", default=SUPPRESS,
                         help="output file (default: <name>-normalized<ext>)")
    audio_p.add_argument("--lufs", type=float, metavar="LUFS", default=SUPPRESS,
                         help="integrated loudness target (default: -14)")
    audio_p.add_argument("--true-peak", type=float, metavar="DBTP", default=SUPPRESS,
                         help="true peak ceiling (default: -1.0)")
    audio_p.add_argument("--lra", type=float, metavar="LU", default=SUPPRESS,
                         help="target loudness range (default: 11)")
    audio_p.add_argument("--denoise", action="store_true", default=SUPPRESS,
                         help="run afftdn noise reduction before normalising")
    audio_p.add_argument("--denoise-strength", type=float, metavar="DB", default=SUPPRESS,
                         help="afftdn noise reduction in dB (default: 12)")
    audio_p.add_argument("--highpass", action="store_true", default=SUPPRESS,
                         help="high-pass filter to kill room rumble")
    audio_p.add_argument("--highpass-hz", type=int, metavar="HZ", default=SUPPRESS,
                         help="high-pass corner frequency (default: 80)")
    audio_p.add_argument("--audio-codec", metavar="NAME", default=SUPPRESS,
                         help="output audio codec (default: aac)")
    audio_p.add_argument("--audio-bitrate", metavar="RATE", default=SUPPRESS,
                         help="output audio bitrate (default: 192k)")
    audio_p.add_argument("--audio-only", action="store_true", default=SUPPRESS,
                         help="drop the video stream from the output")

    subs_p = sub.add_parser("subs", parents=[globals_parser],
                            help="export SRT and styled ASS subtitles")
    subs_p.add_argument("input", help="source media file")
    _analysis_args(subs_p)
    _subs_args(subs_p)

    thumbs_p = sub.add_parser("thumbs", parents=[globals_parser],
                              help="extract and score candidate thumbnail frames")
    thumbs_p.add_argument("input", help="source media file")
    _analysis_args(thumbs_p)
    thumbs_p.add_argument("-n", "--count", type=int, metavar="N", default=SUPPRESS,
                          help="how many stills to keep (default: 8)")
    thumbs_p.add_argument("--candidates", type=int, metavar="N", default=SUPPRESS,
                          help="how many frames to score (default: 120)")
    thumbs_p.add_argument("--avoid-cut", type=float, metavar="SEC", default=SUPPRESS,
                          help="stay this far from a cut point (default: 1.0)")
    thumbs_p.add_argument("--columns", type=int, metavar="N", default=SUPPRESS,
                          help="contact sheet columns (default: 4)")
    thumbs_p.add_argument("-o", "--out-dir", metavar="DIR", default=SUPPRESS,
                          help="output directory (default: <name>-thumbs)")

    proxy_p = sub.add_parser("proxy", parents=[globals_parser],
                             help="render a 720p editing proxy")
    proxy_p.add_argument("input", help="source media file")
    proxy_p.add_argument("--output", "-O", metavar="PATH", default=SUPPRESS,
                         help="output file (default: <name>-proxy.mov)")
    proxy_p.add_argument("--codec", choices=("prores", "dnxhr"), default=SUPPRESS,
                         help="proxy codec (default: prores)")
    proxy_p.add_argument("--height", type=int, metavar="PX", default=SUPPRESS,
                         help="proxy height in pixels (default: 720)")
    proxy_p.add_argument("--proxy-audio-codec", metavar="NAME", default=SUPPRESS,
                         help="proxy audio codec (default: pcm_s16le)")
    return parser


# --------------------------------------------------------------------------- #
# shared plumbing
# --------------------------------------------------------------------------- #

def _verbosity(args: argparse.Namespace) -> int:
    if _g(args, "quiet", False):
        return -1
    return int(_g(args, "verbose", 0) or 0)


def _show_progress(args: argparse.Namespace) -> bool:
    return not _g(args, "no_progress", False) and not _g(args, "quiet", False)


def _toolchain(args: argparse.Namespace, config: Config) -> Toolchain:
    return detect_toolchain(
        ffmpeg=config.resolve("general.ffmpeg", _g(args, "ffmpeg"), "ffmpeg"),
        ffprobe=config.resolve("general.ffprobe", _g(args, "ffprobe"), "ffprobe"),
    )


def _cache_root(args: argparse.Namespace, config: Config) -> Path:
    return Path(config.resolve("general.cache_dir", _g(args, "cache_dir"), ".roughcut"))


def _out_dir(args: argparse.Namespace, config: Config, default: Path | None = None) -> Path:
    value = _g(args, "out_dir")
    if value is None:
        value = default if default is not None else config.get("general.output_dir", ".")
    path = Path(value)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _run_analysis(args: argparse.Namespace, config: Config, tools: Toolchain,
                  source: Path) -> Analysis:
    return analyse(
        tools, source, config,
        cache_root=_cache_root(args, config),
        silence_threshold=config.resolve("analyze.silence_threshold",
                                         _g(args, "silence_threshold"), "-32dB"),
        min_silence=float(config.resolve("analyze.min_silence",
                                         _g(args, "min_silence"), 0.35)),
        model=config.resolve("analyze.model", _g(args, "model"), "small"),
        device=config.resolve("analyze.device", _g(args, "device"), "auto"),
        compute_type=config.resolve("analyze.compute_type",
                                    _g(args, "compute_type"), "auto"),
        language=config.resolve("analyze.language", _g(args, "language"), ""),
        beam_size=int(config.resolve("analyze.beam_size", _g(args, "beam_size"), 5)),
        vad_filter=False if _g(args, "no_vad", False)
        else bool(config.get("analyze.vad_filter", True)),
        skip_transcribe=bool(_g(args, "no_transcribe", False)),
        refresh=bool(_g(args, "refresh", False)),
        show_progress=_show_progress(args),
        keep_temp=bool(_g(args, "keep_temp", False)),
    )


def _build_cutlist(args: argparse.Namespace, config: Config,
                   analysis: Analysis) -> Cutlist:
    """Turn an analysis into a cutlist using the merged settings."""
    max_silence = float(config.resolve("cut.max_silence", _g(args, "max_silence"), 0.6))
    padding = float(config.resolve("cut.padding", _g(args, "padding"), 0.15))
    min_gap = float(config.resolve("cut.min_gap", _g(args, "min_gap"), 0.25))
    min_clip = float(config.resolve("cut.min_clip", _g(args, "min_clip"), 0.4))
    head_trim = float(config.resolve("cut.head_trim", _g(args, "head_trim"), 0.0))
    tail_trim = float(config.resolve("cut.tail_trim", _g(args, "tail_trim"), 0.0))

    segments = build_segments(
        analysis.media.duration, analysis.silences,
        max_silence=max_silence, padding=padding, min_gap=min_gap,
        min_clip=min_clip, head_trim=head_trim, tail_trim=tail_trim,
    )
    if not _g(args, "no_snap", False):
        segments = snap_segments(segments, float(analysis.media.fps))
    validate_segments(segments, analysis.media.duration)

    optional: list = []
    fillers = list(config.get("cut.fillers", []) or [])
    fillers.extend(_g(args, "filler", []) or [])
    if not _g(args, "no_fillers", False) and analysis.transcript.words:
        optional.extend(find_fillers(analysis.transcript.words, fillers))
    if not _g(args, "no_retakes", False) and analysis.transcript.segments:
        optional.extend(find_retakes(
            analysis.transcript,
            window=float(config.resolve("cut.retake_window",
                                        _g(args, "retake_window"), 30.0)),
            threshold=float(config.resolve("cut.retake_threshold",
                                           _g(args, "retake_threshold"), 0.86)),
            min_words=int(config.resolve("cut.retake_min_words",
                                         _g(args, "retake_min_words"), 4)),
        ))
    optional.sort(key=lambda cut: cut.start)

    return Cutlist(
        source=analysis.source,
        media=analysis.media,
        segments=segments,
        optional_cuts=optional,
        settings={
            "max_silence": max_silence,
            "padding": padding,
            "min_gap": min_gap,
            "min_clip": min_clip,
            "head_trim": head_trim,
            "tail_trim": tail_trim,
            "snapped_to_frames": not _g(args, "no_snap", False),
            "fillers": fillers,
            "analysis": analysis.settings,
        },
    )


def _obtain_cutlist(args: argparse.Namespace, config: Config, tools: Toolchain,
                    source: Path) -> Cutlist:
    """Use an explicit cutlist, an existing cutlist.json, or build a fresh one."""
    explicit = _g(args, "cutlist")
    if explicit:
        path = Path(explicit)
        log.info("using cutlist %s", path)
        return load_cutlist(path)
    default_path = _out_dir(args, config) / "cutlist.json"
    if default_path.is_file():
        log.info("using existing cutlist %s", default_path)
        cutlist = load_cutlist(default_path)
        if Path(cutlist.media.path) != source:
            log.warning("%s was built from %s, not %s", default_path,
                        Path(cutlist.media.path).name, source.name)
        return cutlist
    log.info("no cutlist found; building one from the analysis")
    return _build_cutlist(args, config, _run_analysis(args, config, tools, source))


def _print(text: str = "") -> None:
    sys.stdout.write(text + "\n")


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def cmd_init(args: argparse.Namespace, config: Config) -> int:
    target = Path(_g(args, "path") or CONFIG_FILENAME)
    ensure_output_path(target, force=bool(_g(args, "force", False)), kind="config file")
    write_text_atomic(target, DEFAULT_CONFIG_TEXT)
    _print(f"wrote {target}")
    _print("every value is optional - delete what you do not want to override")
    return EXIT_OK


def cmd_analyze(args: argparse.Namespace, config: Config) -> int:
    tools = _toolchain(args, config)
    source = validate_input_path(Path(args.input))
    analysis = _run_analysis(args, config, tools, source)

    cache = _cache_root(args, config) / analysis.fingerprint / "analysis.json"
    _print(describe(analysis.media))
    _print()
    quiet = sum(s.duration for s in analysis.silences)
    _print(f"silences    : {len(analysis.silences)} spans, "
           f"{format_duration(quiet)} total "
           f"({100.0 * quiet / analysis.media.duration:.0f}% of the file)")
    if analysis.transcript.segments:
        _print(f"transcript  : {len(analysis.transcript.segments)} segments, "
               f"{len(analysis.transcript.words)} words, "
               f"language={analysis.transcript.language or '?'} "
               f"(model {analysis.transcript.model})")
    else:
        _print("transcript  : none")
    _print(f"analysis    : {cache}")
    return EXIT_OK


def cmd_cut(args: argparse.Namespace, config: Config) -> int:
    tools = _toolchain(args, config)
    source = validate_input_path(Path(args.input))
    analysis = _run_analysis(args, config, tools, source)
    cutlist = _build_cutlist(args, config, analysis)

    out_dir = _out_dir(args, config)
    force = bool(_g(args, "force", False))
    json_path = ensure_output_path(out_dir / "cutlist.json", force=force, kind="cutlist")
    fcpxml_path = ensure_output_path(out_dir / "timeline.fcpxml", force=force,
                                     kind="FCPXML timeline")
    edl_path = ensure_output_path(out_dir / "cuts.edl", force=force, kind="EDL")
    notes_path = ensure_output_path(out_dir / "flagged.txt", force=force, kind="notes")

    write_text_atomic(json_path, render_cutlist_json(cutlist))
    write_text_atomic(fcpxml_path, render_fcpxml(cutlist))
    write_text_atomic(edl_path, render_edl(cutlist))
    write_text_atomic(notes_path, render_notes(cutlist))

    fillers = cutlist.flagged("filler")
    retakes = cutlist.flagged("retake")
    saved_pct = 100.0 * cutlist.time_saved / cutlist.source_duration \
        if cutlist.source_duration else 0.0

    _print()
    _print("=" * 62)
    _print(f"  original    : {format_duration(cutlist.source_duration)}")
    _print(f"  rough cut   : {format_duration(cutlist.kept_duration)}")
    _print(f"  time saved  : {format_duration(cutlist.time_saved)} ({saved_pct:.0f}%)")
    _print(f"  segments    : {len(cutlist.segments)}")
    _print(f"  cuts made   : {cutlist.cut_count}")
    _print(f"  fillers     : {len(fillers)} flagged (not removed)")
    _print(f"  retakes     : {len(retakes)} flagged (not removed)")
    _print("=" * 62)
    if fillers:
        top = summarise_fillers(fillers)[:5]
        _print("  top fillers : " + ", ".join(f"{word} x{count}" for word, count, _ in top))
    for cut in retakes[:5]:
        _print(f"  retake      : {cut.start:7.2f}s  \"{cut.text[:48]}\"  {cut.note}")
    if len(retakes) > 5:
        _print(f"  ... and {len(retakes) - 5} more in {notes_path}")
    _print()
    _print(f"  cutlist     : {json_path}")
    _print(f"  timeline    : {fcpxml_path}   <- import this into Resolve")
    _print(f"  edl         : {edl_path}")
    _print(f"  flagged     : {notes_path}")
    return EXIT_OK


def cmd_preview(args: argparse.Namespace, config: Config) -> int:
    from .preview import render_preview

    tools = _toolchain(args, config)
    source = validate_input_path(Path(args.input))
    cutlist = _obtain_cutlist(args, config, tools, source)

    output = Path(_g(args, "output") or _out_dir(args, config) /
                  f"{source.stem}-preview.mp4")
    ensure_output_path(output, force=bool(_g(args, "force", False)), kind="preview")

    burn = bool(_g(args, "burn_subs", False)) or bool(config.get("preview.burn_subs", False))
    subtitle_file: Path | None = None
    keep_temp = bool(_g(args, "keep_temp", False))

    with temp_workspace("roughcut-preview-", keep=keep_temp) as workspace:
        if burn:
            explicit_subs = _g(args, "subs")
            if explicit_subs:
                subtitle_file = Path(explicit_subs)
                if not subtitle_file.is_file():
                    raise UserError(f"subtitle file not found: {subtitle_file}")
            else:
                analysis = _run_analysis(args, config, tools, source)
                if not analysis.transcript.words:
                    raise UserError(
                        "cannot burn subtitles without a transcript",
                        hint="drop --no-transcribe, or pass --subs with your own file",
                    )
                captions = retime_captions(
                    _captions_from(analysis, config, args), cutlist.segments
                )
                subtitle_file = workspace.path("burn.ass")
                write_text_atomic(subtitle_file, render_ass(
                    captions, info=cutlist.media,
                    **_ass_style(config, args),
                ))
                log.info("generated %d retimed captions for burn-in", len(captions))

        render_preview(
            tools, cutlist, output, workspace,
            mode=config.resolve("preview.mode", _g(args, "mode"), "auto"),
            video_codec=config.resolve("preview.video_codec",
                                       _g(args, "video_codec"), "libx264"),
            crf=int(config.resolve("preview.crf", _g(args, "crf"), 18)),
            preset=config.resolve("preview.preset", _g(args, "preset"), "medium"),
            audio_codec=config.resolve("preview.audio_codec",
                                       _g(args, "audio_codec"), "aac"),
            audio_bitrate=config.resolve("preview.audio_bitrate",
                                         _g(args, "audio_bitrate"), "192k"),
            burn_subs=burn,
            subtitle_file=subtitle_file,
            show_progress=_show_progress(args),
        )

    size = output.stat().st_size / 1_048_576
    # Report what actually landed on disk: a stream-copied preview can be
    # longer than the cutlist, because copy cannot start mid-GOP.
    try:
        rendered = probe(tools, output).duration
    except RoughcutError as exc:  # pragma: no cover - the render already passed
        log.debug("could not re-probe the preview: %s", exc)
        rendered = cutlist.kept_duration

    _print()
    _print(f"  preview     : {output} ({size:.1f} MiB, {format_duration(rendered)})")
    if rendered > cutlist.kept_duration + 0.5:
        _print(f"  note        : the cutlist is {format_duration(cutlist.kept_duration)}; "
               "stream copy kept whole GOPs. Use --mode encode for an exact preview.")
    _print("  this is a preview - keep editing from the cutlist, not this file")
    return EXIT_OK


def cmd_audio(args: argparse.Namespace, config: Config) -> int:
    from .audio import normalise_audio

    tools = _toolchain(args, config)
    source = validate_input_path(Path(args.input))
    info = probe(tools, source)

    default_name = f"{source.stem}-normalized{source.suffix or '.mp4'}"
    output = Path(_g(args, "output") or _out_dir(args, config) / default_name)
    if output.resolve() == source.resolve():
        raise UserError("the output would overwrite the input; pass --output")
    ensure_output_path(output, force=bool(_g(args, "force", False)),
                       kind="normalised audio")

    _, measurement = normalise_audio(
        tools, source, output, info=info,
        target_lufs=float(config.resolve("audio.target_lufs", _g(args, "lufs"), -14.0)),
        true_peak=float(config.resolve("audio.true_peak", _g(args, "true_peak"), -1.0)),
        lra=float(config.resolve("audio.lra", _g(args, "lra"), 11.0)),
        denoise=bool(_g(args, "denoise", False)) or bool(config.get("audio.denoise", False)),
        denoise_strength=float(config.resolve("audio.denoise_strength",
                                              _g(args, "denoise_strength"), 12.0)),
        highpass=bool(_g(args, "highpass", False)) or bool(config.get("audio.highpass", False)),
        highpass_hz=int(config.resolve("audio.highpass_hz", _g(args, "highpass_hz"), 80)),
        codec=config.resolve("audio.codec", _g(args, "audio_codec"), "aac"),
        bitrate=config.resolve("audio.bitrate", _g(args, "audio_bitrate"), "192k"),
        keep_video=not bool(_g(args, "audio_only", False)),
        show_progress=_show_progress(args),
    )
    _print()
    _print(f"  {measurement.describe()}")
    _print(f"  normalised  : {output}")
    return EXIT_OK


def _ass_style(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "font": config.resolve("subs.font", _g(args, "font"), "DejaVu Sans"),
        "font_size": int(config.resolve("subs.font_size", _g(args, "font_size"), 54)),
        "outline": float(config.resolve("subs.outline", _g(args, "outline"), 3.0)),
        "shadow": float(config.resolve("subs.shadow", _g(args, "shadow"), 2.0)),
        "margin_v": int(config.resolve("subs.margin_v", _g(args, "margin_v"), 90)),
        "primary_colour": config.get("subs.primary_colour", "&H00FFFFFF"),
        "outline_colour": config.get("subs.outline_colour", "&H00000000"),
    }


def _captions_from(analysis: Analysis, config: Config, args: argparse.Namespace):
    return chunk_words(
        analysis.transcript.words,
        chars_per_line=int(config.resolve("subs.chars_per_line",
                                          _g(args, "chars_per_line"), 42)),
        max_lines=int(config.resolve("subs.max_lines", _g(args, "max_lines"), 2)),
        max_duration=float(config.resolve("subs.max_duration",
                                          _g(args, "max_duration"), 6.0)),
        min_duration=float(config.resolve("subs.min_duration",
                                          _g(args, "min_duration"), 0.8)),
        pause_threshold=float(config.resolve("subs.pause_threshold",
                                             _g(args, "pause_threshold"), 0.45)),
    )


def cmd_subs(args: argparse.Namespace, config: Config) -> int:
    tools = _toolchain(args, config)
    source = validate_input_path(Path(args.input))
    analysis = _run_analysis(args, config, tools, source)
    if not analysis.transcript.words:
        raise UserError(
            "the transcript has no word timestamps to build subtitles from",
            hint="run without --no-transcribe, or use a larger --model",
        )

    captions = _captions_from(analysis, config, args)
    suffix = ""
    if _g(args, "retime", False):
        cutlist = _obtain_cutlist(args, config, tools, source)
        captions = retime_captions(captions, cutlist.segments)
        suffix = ".cut"
        log.info("retimed captions onto the cut timeline")

    out_dir = _out_dir(args, config)
    force = bool(_g(args, "force", False))
    srt_path = ensure_output_path(out_dir / f"{source.stem}{suffix}.srt", force=force,
                                  kind="SRT")
    ass_path = ensure_output_path(out_dir / f"{source.stem}{suffix}.ass", force=force,
                                  kind="ASS")
    write_text_atomic(srt_path, render_srt(captions))
    write_text_atomic(ass_path, render_ass(captions, info=analysis.media,
                                           **_ass_style(config, args)))

    longest = max((c.duration for c in captions), default=0.0)
    _print()
    _print(f"  captions    : {len(captions)} (longest {longest:.1f}s)")
    _print(f"  srt         : {srt_path}")
    _print(f"  ass         : {ass_path}")
    return EXIT_OK


def cmd_thumbs(args: argparse.Namespace, config: Config) -> int:
    from .thumbs import extract_thumbnails

    tools = _toolchain(args, config)
    source = validate_input_path(Path(args.input))
    analysis = _run_analysis(args, config, tools, source)

    points: list[float] = []
    try:
        cutlist = _build_cutlist(args, config, analysis)
        points = cut_points(cutlist.segments)
    except RoughcutError as exc:
        log.debug("no cutlist for thumbnail avoidance: %s", exc)

    out_dir = Path(_g(args, "out_dir") or f"{source.stem}-thumbs")
    stills, sheet, scores = extract_thumbnails(
        tools, analysis.media, out_dir,
        count=int(config.resolve("thumbs.count", _g(args, "count"), 8)),
        candidates=int(config.resolve("thumbs.candidates", _g(args, "candidates"), 120)),
        silences=analysis.silences,
        cut_points=points,
        avoid_cut_seconds=float(config.resolve("thumbs.avoid_cut_seconds",
                                               _g(args, "avoid_cut"), 1.0)),
        sheet_columns=int(config.resolve("thumbs.sheet_columns", _g(args, "columns"), 4)),
        min_brightness=float(config.get("thumbs.min_brightness", 25.0)),
        max_brightness=float(config.get("thumbs.max_brightness", 235.0)),
        force=bool(_g(args, "force", False)),
    )
    _print()
    for still, score in zip(stills, scores):
        _print(f"  {still.name:<34} sharpness {score.sharpness:8.1f}  "
               f"brightness {score.brightness:5.1f}")
    _print(f"  contact sheet: {sheet}")
    return EXIT_OK


def cmd_proxy(args: argparse.Namespace, config: Config) -> int:
    from .proxy import render_proxy

    tools = _toolchain(args, config)
    source = validate_input_path(Path(args.input))
    info = probe(tools, source)

    output = Path(_g(args, "output") or _out_dir(args, config) /
                  f"{source.stem}-proxy.mov")
    ensure_output_path(output, force=bool(_g(args, "force", False)), kind="proxy")

    render_proxy(
        tools, info, output,
        codec=config.resolve("proxy.codec", _g(args, "codec"), "prores"),
        height=int(config.resolve("proxy.height", _g(args, "height"), 720)),
        audio_codec=config.resolve("proxy.audio_codec",
                                   _g(args, "proxy_audio_codec"), "pcm_s16le"),
        show_progress=_show_progress(args),
    )
    _print()
    _print(f"  proxy       : {output} "
           f"({output.stat().st_size / 1_048_576:.1f} MiB)")
    return EXIT_OK


COMMANDS = {
    "init": cmd_init,
    "analyze": cmd_analyze,
    "cut": cmd_cut,
    "preview": cmd_preview,
    "audio": cmd_audio,
    "subs": cmd_subs,
    "thumbs": cmd_thumbs,
    "proxy": cmd_proxy,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_USER

    configure_logging(_verbosity(args))

    try:
        if args.command == "init":
            # `init` exists to create a config file, so it must work even when
            # the one already on disk is broken. It never reads config.
            config = Config()
        else:
            config_arg = _g(args, "config")
            config = load_config(Path(config_arg) if config_arg else None)
        return COMMANDS[args.command](args, config)
    except KeyboardInterrupt:
        log.error("interrupted")
        return EXIT_INTERRUPTED
    except UserError as exc:
        log.error("%s", exc)
        return exc.exit_code
    except DependencyError as exc:
        log.error("%s", exc)
        return exc.exit_code
    except ProcessingError as exc:
        log.error("%s", exc)
        return exc.exit_code
    except RoughcutError as exc:  # pragma: no cover - future subclasses
        log.error("%s", exc)
        return exc.exit_code
    except BrokenPipeError:  # pragma: no cover - piping into head
        return EXIT_OK
    except Exception:  # noqa: BLE001 - last resort, still a clean exit code
        log.exception("unexpected failure")
        return EXIT_PROCESSING
