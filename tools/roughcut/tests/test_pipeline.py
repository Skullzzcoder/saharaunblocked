"""Pure parsing and argument-building logic from the ffmpeg-facing modules.

No ffmpeg process is ever started here: only the code that builds command
lines and parses their output is exercised.
"""

from __future__ import annotations

import pytest

from conftest import make_cutlist, make_media
from roughcut.audio import LoudnessMeasurement, build_filter_chain, parse_loudnorm_json
from roughcut.errors import ProcessingError, UserError
from roughcut.ffmpeg import escape_filter_path, format_concat_file
from roughcut.models import Segment, SilenceSpan
from roughcut.preview import _concat_args, _copy_args, _encode_args
from roughcut.probe import _detect_vfr, nearest_keyframe_delta
from roughcut.proxy import build_proxy_args
from roughcut.silence import normalise_threshold, parse_silencedetect
from roughcut.thumbs import candidate_times, laplacian_variance, pick_best, FrameScore

STDERR = """\
[silencedetect @ 0x1] silence_start: 1.5
[silencedetect @ 0x1] silence_end: 3.25 | silence_duration: 1.75
[silencedetect @ 0x1] silence_start: 10.0
[silencedetect @ 0x1] silence_end: 12.5 | silence_duration: 2.5
"""


class TestSilenceParsing:
    def test_parses_pairs(self):
        spans = parse_silencedetect(STDERR, 20.0)
        assert [(s.start, s.end) for s in spans] == [(1.5, 3.25), (10.0, 12.5)]

    def test_closes_a_trailing_silence_at_the_duration(self):
        spans = parse_silencedetect(STDERR + "[silencedetect] silence_start: 18.0\n", 20.0)
        assert spans[-1].end == 20.0

    def test_clamps_an_end_past_the_duration(self):
        text = "silence_start: 1.0\nsilence_end: 99.0 | silence_duration: 98.0\n"
        assert parse_silencedetect(text, 20.0)[0].end == 20.0

    def test_ignores_unrelated_output(self):
        assert parse_silencedetect("frame= 100 fps=25 q=-1.0\n", 20.0) == []

    def test_thresholds(self):
        assert normalise_threshold("-32dB") == "-32.0dB"
        assert normalise_threshold(-30) == "-30.0dB"
        assert normalise_threshold("0.02") == "0.02"
        with pytest.raises(UserError):
            normalise_threshold("loud")


class TestLoudnorm:
    REPORT = """
[Parsed_loudnorm_0 @ 0x5] 
{
	"input_i" : "-23.45",
	"input_tp" : "-3.21",
	"input_lra" : "7.10",
	"input_thresh" : "-33.99",
	"output_i" : "-14.01",
	"target_offset" : "0.12"
}
"""

    def test_extracts_the_measurement(self):
        measurement = LoudnessMeasurement.from_json(parse_loudnorm_json(self.REPORT))
        assert measurement.input_i == -23.45
        assert measurement.input_tp == -3.21
        assert measurement.target_offset == 0.12

    def test_missing_json_is_a_processing_error(self):
        with pytest.raises(ProcessingError, match="loudnorm"):
            parse_loudnorm_json("no json here")

    def test_infinite_silence_is_clamped(self):
        payload = {"input_i": "-inf", "input_tp": "-inf", "input_lra": "0",
                   "input_thresh": "-inf", "target_offset": "0"}
        measurement = LoudnessMeasurement.from_json(payload)
        assert measurement.input_i == -70.0

    def test_filter_chain_order_is_rumble_noise_loudness(self):
        chain = build_filter_chain(highpass=True, highpass_hz=80, denoise=True,
                                   denoise_strength=12.0, loudnorm="loudnorm=I=-14")
        assert chain.split(",") == ["highpass=f=80", "afftdn=nr=12.0:nf=-25",
                                    "loudnorm=I=-14"]

    def test_filter_chain_is_just_loudnorm_by_default(self):
        assert build_filter_chain(highpass=False, highpass_hz=80, denoise=False,
                                  denoise_strength=12.0,
                                  loudnorm="loudnorm=I=-14") == "loudnorm=I=-14"

    def test_denoise_strength_is_clamped_to_the_filter_range(self):
        chain = build_filter_chain(highpass=False, highpass_hz=80, denoise=True,
                                   denoise_strength=500.0, loudnorm="x")
        assert "afftdn=nr=97.0" in chain


class TestPathEscaping:
    def test_concat_list_quotes_paths(self, tmp_path):
        path = tmp_path / "a b.mp4"
        path.touch()
        assert format_concat_file([path]).strip() == f"file '{path}'"

    def test_concat_list_escapes_single_quotes(self, tmp_path):
        path = tmp_path / "it's.mp4"
        path.touch()
        assert "'\\''" in format_concat_file([path])

    def test_filter_path_escapes_colons_and_backslashes(self):
        assert escape_filter_path("C:\\subs\\a.ass") == "C\\:\\\\subs\\\\a.ass"

    def test_filter_path_escapes_brackets(self):
        assert escape_filter_path("/tmp/[take 1].ass") == "/tmp/\\[take 1\\].ass"


class TestPreviewArguments:
    SEGMENT = Segment(10.0, 20.0)

    def test_copy_args_seek_before_input_and_stream_copy(self, tmp_path):
        args = _copy_args(tmp_path / "in.mp4", self.SEGMENT, tmp_path / "out.mkv")
        assert args[:2] == ["-y", "-ss"]
        assert args.index("-ss") < args.index("-i")
        assert "-c" in args and "copy" in args
        assert args[args.index("-t") + 1] == "10.000000"

    def test_encode_args_pin_every_parameter_for_a_clean_concat(self, tmp_path):
        args = _encode_args(
            tmp_path / "in.mp4", self.SEGMENT, tmp_path / "out.mp4", make_media(),
            video_codec="libx264", crf=18, preset="medium",
            audio_codec="aac", audio_bitrate="192k",
        )
        assert args[args.index("-c:v") + 1] == "libx264"
        assert args[args.index("-crf") + 1] == "18"
        assert args[args.index("-pix_fmt") + 1] == "yuv420p"
        assert args[args.index("-ar") + 1] == "48000"
        assert "-r" in args

    def test_encode_args_drop_video_for_audio_only_sources(self, tmp_path):
        args = _encode_args(
            tmp_path / "in.wav", self.SEGMENT, tmp_path / "out.mp4",
            make_media(has_video=False),
            video_codec="libx264", crf=18, preset="medium",
            audio_codec="aac", audio_bitrate="192k",
        )
        assert "-vn" in args
        assert "-c:v" not in args

    def test_concat_args_add_faststart_for_mp4_only(self, tmp_path):
        mp4 = _concat_args(tmp_path / "list.txt", tmp_path / "out.mp4")
        mkv = _concat_args(tmp_path / "list.txt", tmp_path / "out.mkv")
        assert "-movflags" in mp4
        assert "-movflags" not in mkv


class TestProxyArguments:
    def test_prores_proxy_profile(self, tmp_path):
        args = build_proxy_args(tmp_path / "in.mp4", tmp_path / "out.mov",
                                make_media(), codec="prores", height=720)
        assert args[args.index("-c:v") + 1] == "prores_ks"
        assert args[args.index("-profile:v") + 1] == "0"
        assert "scale=-2:720:flags=bicubic" in args

    def test_dnxhr_lb_profile(self, tmp_path):
        args = build_proxy_args(tmp_path / "in.mp4", tmp_path / "out.mov",
                                make_media(), codec="dnxhr", height=720)
        assert args[args.index("-profile:v") + 1] == "dnxhr_lb"

    def test_unknown_codec_is_a_user_error(self, tmp_path):
        with pytest.raises(UserError, match="unknown proxy codec"):
            build_proxy_args(tmp_path / "in.mp4", tmp_path / "out.mov",
                             make_media(), codec="h265")

    def test_audio_only_source_is_rejected(self, tmp_path):
        with pytest.raises(UserError, match="no video stream"):
            build_proxy_args(tmp_path / "in.wav", tmp_path / "out.mov",
                             make_media(has_video=False))

    def test_negative_height_is_rejected(self, tmp_path):
        with pytest.raises(UserError):
            build_proxy_args(tmp_path / "in.mp4", tmp_path / "out.mov",
                             make_media(), height=0)


class TestVfrDetection:
    def test_matching_rates_are_constant(self):
        assert _detect_vfr({"r_frame_rate": "30000/1001",
                            "avg_frame_rate": "30000/1001"}, 60.0) is False

    def test_mismatched_rates_are_variable(self):
        assert _detect_vfr({"r_frame_rate": "60/1",
                            "avg_frame_rate": "29.5"}, 60.0) is True

    def test_frame_count_that_disagrees_is_variable(self):
        assert _detect_vfr({"r_frame_rate": "30/1", "avg_frame_rate": "30/1",
                            "nb_frames": "900"}, 60.0) is True


class TestKeyframeSearch:
    KEYS = [0.0, 2.0, 4.0, 6.0, 8.0]

    def test_exact_hit_is_zero(self):
        assert nearest_keyframe_delta(self.KEYS, 4.0) == 0.0

    def test_distance_to_the_preceding_keyframe(self):
        assert nearest_keyframe_delta(self.KEYS, 5.5) == pytest.approx(1.5)

    def test_before_the_first_keyframe(self):
        assert nearest_keyframe_delta([2.0, 4.0], 0.0) == pytest.approx(2.0)

    def test_empty_list_is_infinite(self):
        assert nearest_keyframe_delta([], 1.0) == float("inf")


class TestThumbnailSelection:
    def test_candidates_are_spread_across_the_file(self):
        times = candidate_times(100.0, count=10)
        assert len(times) == 10
        assert times == sorted(times)
        assert all(0 < t < 100 for t in times)

    def test_candidates_skip_silence(self):
        times = candidate_times(100.0, count=10,
                                silences=[SilenceSpan(0.0, 50.0)])
        assert all(t > 50.0 for t in times)

    def test_candidates_avoid_cut_points(self):
        times = candidate_times(100.0, count=10, cut_points=[50.0],
                                avoid_cut_seconds=10.0)
        assert all(abs(t - 50.0) >= 10.0 for t in times)

    def test_falls_back_when_everything_is_excluded(self):
        times = candidate_times(100.0, count=5,
                                silences=[SilenceSpan(0.0, 100.0)])
        assert len(times) == 5

    def test_zero_duration_is_a_user_error(self):
        with pytest.raises(UserError):
            candidate_times(0.0, count=5)

    def test_pick_best_takes_the_highest_scores(self):
        scores = [FrameScore(float(i), i * 10.0, 128.0, i * 10.0) for i in range(5)]
        best = pick_best(scores, 2)
        assert [s.time for s in best] == [3.0, 4.0]

    def test_pick_best_enforces_separation(self):
        scores = [FrameScore(float(i), 100.0 - i, 128.0, 100.0 - i) for i in range(10)]
        best = pick_best(scores, 3, min_separation=4.0)
        for a, b in zip(best, best[1:]):
            assert b.time - a.time >= 4.0

    def test_pick_best_returns_sorted_by_time(self):
        scores = [FrameScore(9.0, 1, 128, 1), FrameScore(1.0, 5, 128, 5)]
        assert [s.time for s in pick_best(scores, 2)] == [1.0, 9.0]


class TestLaplacian:
    def test_a_flat_frame_has_no_detail(self):
        numpy = pytest.importorskip("numpy")
        assert laplacian_variance(numpy.full((32, 32), 128, dtype=numpy.uint8)) == 0.0

    def test_a_noisy_frame_scores_higher_than_a_blurred_one(self):
        numpy = pytest.importorskip("numpy")
        rng = numpy.random.default_rng(0)
        sharp = rng.integers(0, 255, size=(64, 64), dtype=numpy.uint8)
        blurred = numpy.repeat(numpy.repeat(sharp[::8, ::8], 8, axis=0), 8, axis=1)
        assert laplacian_variance(sharp) > laplacian_variance(blurred)

    def test_tiny_frames_are_safe(self):
        numpy = pytest.importorskip("numpy")
        assert laplacian_variance(numpy.zeros((2, 2), dtype=numpy.uint8)) == 0.0


class TestCutlistSummaryIntegration:
    def test_a_full_cutlist_reports_consistent_totals(self):
        cutlist = make_cutlist([Segment(0, 10), Segment(20, 30)])
        assert cutlist.kept_duration == 20.0
        assert cutlist.time_saved == 40.0
        assert cutlist.cut_count == 2
