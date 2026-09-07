"""Timecode, hashing, and safe file writing."""

from __future__ import annotations

from fractions import Fraction

import pytest

from roughcut.errors import UserError
from roughcut.util import (
    clamp,
    ensure_output_path,
    file_fingerprint,
    format_duration,
    format_timestamp,
    frame_at,
    params_key,
    parse_rate,
    read_json,
    seconds_to_timecode,
    snap_to_frame,
    temp_workspace,
    write_json_atomic,
    write_text_atomic,
)

NTSC = Fraction(30000, 1001)
PAL = Fraction(25, 1)


class TestRates:
    def test_parses_a_rational_string(self):
        assert parse_rate("30000/1001") == NTSC

    def test_parses_an_integer_string(self):
        assert parse_rate("25") == PAL

    def test_rejects_nonsense(self):
        assert parse_rate("N/A") is None
        assert parse_rate("0/0") is None
        assert parse_rate("") is None
        assert parse_rate(None) is None
        assert parse_rate("-5") is None


class TestFrames:
    def test_frame_at_rounds_to_the_nearest(self):
        assert frame_at(1.0, PAL) == 25
        assert frame_at(1.019, PAL) == 25
        assert frame_at(1.021, PAL) == 26

    def test_frame_at_clamps_negative(self):
        assert frame_at(-3.0, PAL) == 0

    def test_snap_to_frame(self):
        assert snap_to_frame(1.019, PAL) == 1.0
        assert snap_to_frame(1.021, PAL) == 1.04


class TestTimecode:
    def test_non_drop_at_25(self):
        assert seconds_to_timecode(0.0, PAL) == "00:00:00:00"
        assert seconds_to_timecode(1.0, PAL) == "00:00:01:00"
        assert seconds_to_timecode(3661.0, PAL) == "01:01:01:00"

    def test_non_drop_at_2997(self):
        assert seconds_to_timecode(10.0, NTSC) == "00:00:10:00"

    def test_drop_frame_uses_semicolons(self):
        assert ";" in seconds_to_timecode(60.0, NTSC, drop_frame=True)

    def test_drop_frame_skips_two_labels_each_minute(self):
        # Labels 00:01:00;00 and ;01 do not exist in drop-frame, so the count
        # jumps straight from 00:00:59;29 to 00:01:00;02.
        assert seconds_to_timecode(60.0, NTSC, drop_frame=True) == "00:00:59;28"
        assert seconds_to_timecode(60.07, NTSC, drop_frame=True) == "00:01:00;02"

    def test_drop_frame_does_not_skip_the_tenth_minute(self):
        assert seconds_to_timecode(600.0, NTSC, drop_frame=True) == "00:10:00;00"

    def test_drop_frame_is_ignored_at_25fps(self):
        assert ":" in seconds_to_timecode(60.0, PAL, drop_frame=True)
        assert ";" not in seconds_to_timecode(60.0, PAL, drop_frame=True)

    def test_negative_times_clamp_to_zero(self):
        assert seconds_to_timecode(-5.0, PAL) == "00:00:00:00"


class TestFormatting:
    def test_duration_seconds(self):
        assert format_duration(3.44) == "3.4s"

    def test_duration_minutes(self):
        assert format_duration(125.0) == "2m 05.0s"

    def test_duration_hours(self):
        assert format_duration(3725.0) == "1h 02m 05.0s"

    def test_srt_timestamp(self):
        assert format_timestamp(3661.5) == "01:01:01,500"

    def test_ass_timestamp(self):
        assert format_timestamp(61.25, sep=".", hours_digits=1,
                                centiseconds=True) == "0:01:01.25"


class TestFingerprint:
    def test_same_content_same_hash(self, tmp_path):
        a, b = tmp_path / "a.bin", tmp_path / "b.bin"
        a.write_bytes(b"x" * 4096)
        b.write_bytes(b"x" * 4096)
        assert file_fingerprint(a) == file_fingerprint(b)

    def test_different_content_different_hash(self, tmp_path):
        a, b = tmp_path / "a.bin", tmp_path / "b.bin"
        a.write_bytes(b"x" * 4096)
        b.write_bytes(b"y" * 4096)
        assert file_fingerprint(a) != file_fingerprint(b)

    def test_zero_length_file_is_rejected(self, tmp_path):
        empty = tmp_path / "empty.bin"
        empty.touch()
        with pytest.raises(UserError, match="zero bytes"):
            file_fingerprint(empty)

    def test_missing_file_is_rejected(self, tmp_path):
        with pytest.raises(UserError):
            file_fingerprint(tmp_path / "nope.bin")

    def test_params_key_is_order_independent(self):
        assert params_key(a=1, b=2) == params_key(b=2, a=1)

    def test_params_key_changes_with_values(self):
        assert params_key(model="small") != params_key(model="medium")


class TestOutputGuards:
    def test_refuses_to_overwrite(self, tmp_path):
        target = tmp_path / "out.json"
        target.write_text("{}", encoding="utf-8")
        with pytest.raises(UserError, match="already exists"):
            ensure_output_path(target, force=False)

    def test_force_allows_overwrite(self, tmp_path):
        target = tmp_path / "out.json"
        target.write_text("{}", encoding="utf-8")
        assert ensure_output_path(target, force=True) == target

    def test_creates_missing_parents(self, tmp_path):
        target = tmp_path / "deep" / "nested" / "out.json"
        ensure_output_path(target, force=False)
        assert target.parent.is_dir()

    def test_directory_target_is_rejected(self, tmp_path):
        with pytest.raises(UserError):
            ensure_output_path(tmp_path, force=True)


class TestAtomicWrites:
    def test_writes_content(self, tmp_path):
        path = write_text_atomic(tmp_path / "a.txt", "héllo")
        assert path.read_text(encoding="utf-8") == "héllo"

    def test_leaves_no_temp_files_behind(self, tmp_path):
        write_text_atomic(tmp_path / "a.txt", "x")
        assert [p.name for p in tmp_path.iterdir()] == ["a.txt"]

    def test_json_round_trip(self, tmp_path):
        path = write_json_atomic(tmp_path / "a.json", {"k": [1, 2, 3]})
        assert read_json(path) == {"k": [1, 2, 3]}

    def test_read_json_rejects_garbage(self, tmp_path):
        path = tmp_path / "a.json"
        path.write_text("nope", encoding="utf-8")
        with pytest.raises(UserError):
            read_json(path)


class TestTempWorkspace:
    def test_cleans_up_on_success(self):
        with temp_workspace() as workspace:
            root = workspace.root
            (root / "scratch").write_text("x", encoding="utf-8")
            assert root.is_dir()
        assert not root.exists()

    def test_cleans_up_on_exception(self):
        try:
            with temp_workspace() as workspace:
                root = workspace.root
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert not root.exists()

    def test_cleans_up_on_keyboard_interrupt(self):
        try:
            with temp_workspace() as workspace:
                root = workspace.root
                raise KeyboardInterrupt
        except KeyboardInterrupt:
            pass
        assert not root.exists()

    def test_keep_preserves_the_directory(self):
        with temp_workspace(keep=True) as workspace:
            root = workspace.root
        assert root.exists()
        import shutil

        shutil.rmtree(root)


def test_clamp():
    assert clamp(5, 0, 10) == 5
    assert clamp(-1, 0, 10) == 0
    assert clamp(99, 0, 10) == 10
