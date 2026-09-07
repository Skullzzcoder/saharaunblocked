"""Cutlist generation - the logic that decides what survives."""

from __future__ import annotations

import pytest

from conftest import make_media
from roughcut.cutlist import (
    build_segments,
    cut_points,
    drop_short_segments,
    invert_spans,
    map_to_timeline,
    merge_close_segments,
    merge_spans,
    silence_to_cut_spans,
    snap_segments,
    spans_between,
    timeline_offsets,
    validate_segments,
)
from roughcut.errors import UserError
from roughcut.models import Segment, SilenceSpan, count_removals, total_duration


def approx(value: float, expected: float, tol: float = 1e-6) -> bool:
    return abs(value - expected) <= tol


class TestSpanAlgebra:
    def test_merge_spans_joins_touching(self):
        assert merge_spans([(0, 1), (1, 2), (5, 6)]) == [(0.0, 2.0), (5.0, 6.0)]

    def test_merge_spans_respects_gap(self):
        assert merge_spans([(0, 1), (1.2, 2)], gap=0.5) == [(0.0, 2.0)]
        assert merge_spans([(0, 1), (1.2, 2)], gap=0.1) == [(0.0, 1.0), (1.2, 2.0)]

    def test_merge_spans_drops_empty(self):
        assert merge_spans([(1, 1), (2, 3)]) == [(2.0, 3.0)]

    def test_invert_spans_complements(self):
        assert invert_spans([(2, 4)], (0, 10)) == [(0.0, 2.0), (4.0, 10.0)]

    def test_invert_spans_clips_to_bounds(self):
        assert invert_spans([(-5, 2), (8, 20)], (0, 10)) == [(2.0, 8.0)]

    def test_invert_full_coverage_is_empty(self):
        assert invert_spans([(0, 10)], (0, 10)) == []


class TestSilenceToCuts:
    def test_short_silence_is_kept(self):
        assert silence_to_cut_spans([SilenceSpan(1.0, 1.5)], max_silence=0.6,
                                    padding=0.0) == []

    def test_long_silence_becomes_a_cut(self):
        cuts = silence_to_cut_spans([SilenceSpan(1.0, 3.0)], max_silence=0.6, padding=0.15)
        assert cuts == [(1.15, 2.85)]

    def test_padding_larger_than_silence_cuts_nothing(self):
        cuts = silence_to_cut_spans([SilenceSpan(1.0, 1.7)], max_silence=0.6, padding=0.4)
        assert cuts == []

    def test_negative_settings_are_rejected(self):
        with pytest.raises(UserError):
            silence_to_cut_spans([], max_silence=-1, padding=0.1)
        with pytest.raises(UserError):
            silence_to_cut_spans([], max_silence=0.5, padding=-0.1)


class TestBuildSegments:
    def test_no_silence_keeps_everything(self):
        segments = build_segments(30.0, [])
        assert segments == [Segment(0.0, 30.0)]

    def test_single_long_silence_splits_with_padding(self):
        segments = build_segments(
            20.0, [SilenceSpan(5.0, 8.0)],
            max_silence=0.6, padding=0.15, min_gap=0.0, min_clip=0.0,
        )
        assert len(segments) == 2
        assert approx(segments[0].end, 5.15)
        assert approx(segments[1].start, 7.85)

    def test_padding_leaves_breathing_room_on_both_sides(self):
        """The cut must never start exactly where speech stopped."""
        silence = SilenceSpan(10.0, 12.0)
        segments = build_segments(20.0, [silence], padding=0.25, min_gap=0.0, min_clip=0.0)
        assert segments[0].end > silence.start
        assert segments[1].start < silence.end
        assert approx(segments[0].end - silence.start, 0.25)
        assert approx(silence.end - segments[1].start, 0.25)

    def test_short_silences_are_left_alone(self):
        segments = build_segments(20.0, [SilenceSpan(5.0, 5.4)], max_silence=0.6)
        assert segments == [Segment(0.0, 20.0)]

    def test_min_gap_merges_machine_gun_cuts(self):
        silences = [SilenceSpan(t, t + 0.9) for t in (2.0, 3.5, 5.0)]
        loose = build_segments(20.0, silences, padding=0.3, min_gap=0.0, min_clip=0.0)
        tight = build_segments(20.0, silences, padding=0.3, min_gap=1.0, min_clip=0.0)
        assert len(loose) > len(tight)

    def test_min_clip_drops_slivers(self):
        # Two long silences 0.2s apart leave a 0.2s sliver between them.
        silences = [SilenceSpan(2.0, 5.0), SilenceSpan(5.2, 9.0)]
        segments = build_segments(
            15.0, silences, padding=0.0, min_gap=0.0, min_clip=0.4,
        )
        assert all(s.duration >= 0.4 for s in segments)
        assert not any(approx(s.start, 5.0) for s in segments)

    def test_min_clip_zero_keeps_slivers(self):
        silences = [SilenceSpan(2.0, 5.0), SilenceSpan(5.2, 9.0)]
        segments = build_segments(15.0, silences, padding=0.0, min_gap=0.0, min_clip=0.0)
        assert any(approx(s.duration, 0.2) for s in segments)

    def test_head_and_tail_trim(self):
        segments = build_segments(30.0, [], head_trim=2.0, tail_trim=3.0)
        assert segments == [Segment(2.0, 27.0)]

    def test_trim_that_eats_the_file_is_a_user_error(self):
        with pytest.raises(UserError):
            build_segments(10.0, [], head_trim=6.0, tail_trim=6.0)

    def test_zero_duration_is_a_user_error(self):
        with pytest.raises(UserError):
            build_segments(0.0, [])

    def test_silence_at_the_head_is_removed(self):
        segments = build_segments(20.0, [SilenceSpan(0.0, 4.0)], padding=0.15,
                                  min_gap=0.0, min_clip=0.0)
        assert len(segments) == 1
        assert approx(segments[0].start, 3.85)

    def test_silence_at_the_tail_is_removed(self):
        segments = build_segments(20.0, [SilenceSpan(16.0, 20.0)], padding=0.15,
                                  min_gap=0.0, min_clip=0.0)
        assert len(segments) == 1
        assert approx(segments[0].end, 16.15)

    def test_entirely_silent_file_yields_nothing(self):
        segments = build_segments(20.0, [SilenceSpan(0.0, 20.0)], padding=0.0)
        assert segments == []

    def test_segments_never_overlap_and_stay_ordered(self, silences):
        segments = build_segments(60.0, silences)
        for previous, current in zip(segments, segments[1:]):
            assert current.start >= previous.end

    def test_kept_duration_never_exceeds_source(self, silences):
        segments = build_segments(60.0, silences)
        assert total_duration(segments) <= 60.0 + 1e-9

    def test_overlapping_silences_are_handled(self):
        segments = build_segments(
            20.0, [SilenceSpan(4.0, 9.0), SilenceSpan(6.0, 12.0)],
            padding=0.1, min_gap=0.0, min_clip=0.0,
        )
        assert len(segments) == 2
        assert approx(segments[0].end, 4.1)
        assert approx(segments[1].start, 11.9)

    def test_unsorted_silences_are_handled(self):
        ordered = build_segments(20.0, [SilenceSpan(2.0, 4.0), SilenceSpan(10.0, 13.0)])
        shuffled = build_segments(20.0, [SilenceSpan(10.0, 13.0), SilenceSpan(2.0, 4.0)])
        assert ordered == shuffled


class TestHelpers:
    def test_merge_close_segments(self):
        merged = merge_close_segments([Segment(0, 1), Segment(1.1, 2)], min_gap=0.25)
        assert merged == [Segment(0.0, 2.0)]

    def test_merge_close_segments_noop_when_disabled(self):
        segments = [Segment(0, 1), Segment(1.1, 2)]
        assert merge_close_segments(segments, min_gap=0.0) == segments

    def test_drop_short_segments(self):
        assert drop_short_segments([Segment(0, 0.2), Segment(1, 3)], 0.4) == [Segment(1, 3)]

    def test_snap_segments_quantises_to_frames(self):
        snapped = snap_segments([Segment(1.017, 2.004)], fps=25.0)
        assert approx(snapped[0].start, 1.0, tol=1e-9)
        assert approx(snapped[0].end, 2.0, tol=1e-9)

    def test_snap_drops_segments_that_collapse(self):
        assert snap_segments([Segment(1.0, 1.001)], fps=25.0) == []

    def test_timeline_offsets_are_cumulative(self):
        offsets = timeline_offsets([Segment(0, 2), Segment(5, 6), Segment(10, 13)])
        assert offsets == [0.0, 2.0, 3.0]

    def test_map_to_timeline_inside_a_segment(self):
        segments = [Segment(0, 2), Segment(10, 12)]
        assert approx(map_to_timeline(segments, 1.0), 1.0)
        assert approx(map_to_timeline(segments, 11.0), 3.0)

    def test_map_to_timeline_returns_none_in_a_gap(self):
        assert map_to_timeline([Segment(0, 2), Segment(10, 12)], 5.0) is None

    def test_spans_between_reports_removals(self):
        removed = spans_between([Segment(0, 2), Segment(5, 10)], 12.0)
        assert removed == [(2.0, 5.0), (10.0, 12.0)]

    def test_cut_points_are_the_boundaries(self):
        assert cut_points([Segment(0, 2), Segment(5, 10)]) == [0.0, 2.0, 5.0, 10.0]

    def test_count_removals(self):
        assert count_removals([Segment(0, 2), Segment(5, 10)], 10.0) == 1
        assert count_removals([Segment(1, 2)], 10.0) == 2
        assert count_removals([], 10.0) == 1


class TestValidation:
    def test_empty_cutlist_is_rejected(self):
        with pytest.raises(UserError, match="no segments"):
            validate_segments([], 10.0)

    def test_overlapping_segments_are_rejected(self):
        with pytest.raises(UserError, match="overlaps"):
            validate_segments([Segment(0, 5), Segment(3, 8)], 10.0)

    def test_segment_past_the_end_is_rejected(self):
        with pytest.raises(UserError, match="past the"):
            validate_segments([Segment(0, 30)], 10.0)

    def test_valid_segments_pass(self):
        validate_segments([Segment(0, 5), Segment(6, 9)], 10.0)


class TestCutlistSummary:
    def test_summary_numbers_add_up(self, silences):
        from conftest import make_cutlist

        segments = build_segments(60.0, silences)
        cutlist = make_cutlist(segments, media=make_media(duration=60.0))
        assert approx(cutlist.kept_duration, total_duration(segments))
        assert approx(cutlist.time_saved, 60.0 - cutlist.kept_duration)
        assert cutlist.cut_count == 2
