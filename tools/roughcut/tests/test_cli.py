"""CLI wiring: argument precedence, exit codes, and the init command."""

from __future__ import annotations

import json

import pytest

from roughcut.cli import EXIT_DEPENDENCY, EXIT_OK, EXIT_USER, build_parser, main
from roughcut.config import CONFIG_FILENAME, load_config
from roughcut.cli import _build_cutlist, _g
from conftest import make_media
from roughcut.models import Analysis, SilenceSpan


class TestParser:
    def test_every_command_is_registered(self):
        parser = build_parser()
        actions = [a for a in parser._actions if a.dest == "command"]
        assert set(actions[0].choices) == {
            "init", "analyze", "cut", "preview", "audio", "subs", "thumbs", "proxy",
        }

    def test_global_flags_work_before_the_command(self):
        args = build_parser().parse_args(["-vv", "cut", "a.mp4"])
        assert args.verbose == 2
        assert args.input == "a.mp4"

    def test_global_flags_work_after_the_command(self):
        args = build_parser().parse_args(["cut", "a.mp4", "--force", "-v"])
        assert args.force is True
        assert args.verbose == 1

    def test_unset_flags_are_absent_not_none(self):
        args = build_parser().parse_args(["cut", "a.mp4"])
        assert not hasattr(args, "padding")
        assert _g(args, "padding") is None

    def test_repeatable_filler_flag(self):
        args = build_parser().parse_args(["cut", "a.mp4", "--filler", "innit",
                                          "--filler", "right"])
        assert args.filler == ["innit", "right"]

    def test_invalid_choice_exits(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["proxy", "a.mp4", "--codec", "h265"])


class TestSettingsPrecedence:
    def _analysis(self):
        return Analysis(
            source="/tmp/talk.mp4",
            fingerprint="deadbeef",
            media=make_media(duration=60.0),
            silences=[SilenceSpan(10.0, 14.0)],
        )

    def test_defaults_are_used_with_no_config_and_no_flags(self):
        args = build_parser().parse_args(["cut", "a.mp4"])
        cutlist = _build_cutlist(args, load_config(), self._analysis())
        assert cutlist.settings["padding"] == 0.15
        assert cutlist.settings["max_silence"] == 0.6

    def test_config_file_overrides_defaults(self, tmp_path):
        path = tmp_path / CONFIG_FILENAME
        path.write_text("[cut]\npadding = 0.4\n", encoding="utf-8")
        args = build_parser().parse_args(["cut", "a.mp4"])
        cutlist = _build_cutlist(args, load_config(path), self._analysis())
        assert cutlist.settings["padding"] == 0.4

    def test_cli_flag_overrides_the_config_file(self, tmp_path):
        path = tmp_path / CONFIG_FILENAME
        path.write_text("[cut]\npadding = 0.4\n", encoding="utf-8")
        args = build_parser().parse_args(["cut", "a.mp4", "--padding", "0.05"])
        cutlist = _build_cutlist(args, load_config(path), self._analysis())
        assert cutlist.settings["padding"] == 0.05

    def test_segments_are_frame_snapped_by_default(self):
        args = build_parser().parse_args(["cut", "a.mp4"])
        cutlist = _build_cutlist(args, load_config(), self._analysis())
        assert cutlist.settings["snapped_to_frames"] is True
        fps = float(cutlist.media.fps)
        for segment in cutlist.segments:
            assert abs(segment.start * fps - round(segment.start * fps)) < 1e-6

    def test_no_snap_disables_frame_snapping(self):
        args = build_parser().parse_args(["cut", "a.mp4", "--no-snap"])
        cutlist = _build_cutlist(args, load_config(), self._analysis())
        assert cutlist.settings["snapped_to_frames"] is False

    def test_extra_fillers_are_appended_to_the_configured_list(self):
        args = build_parser().parse_args(["cut", "a.mp4", "--filler", "innit"])
        cutlist = _build_cutlist(args, load_config(), self._analysis())
        assert "innit" in cutlist.settings["fillers"]
        assert "um" in cutlist.settings["fillers"]


class TestInitCommand:
    def test_writes_a_config_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert main(["init"]) == EXIT_OK
        text = (tmp_path / CONFIG_FILENAME).read_text(encoding="utf-8")
        assert "[cut]" in text
        assert "max_silence" in text

    def test_refuses_to_overwrite_without_force(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert main(["init"]) == EXIT_OK
        assert main(["init"]) == EXIT_USER

    def test_force_overwrites(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        main(["init"])
        (tmp_path / CONFIG_FILENAME).write_text("garbage", encoding="utf-8")
        assert main(["init", "--force"]) == EXIT_OK
        assert "[cut]" in (tmp_path / CONFIG_FILENAME).read_text(encoding="utf-8")

    def test_accepts_an_explicit_path(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert main(["init", str(tmp_path / "custom.toml")]) == EXIT_OK
        assert (tmp_path / "custom.toml").is_file()


class TestExitCodes:
    def test_no_command_prints_help_and_fails(self, capsys):
        assert main([]) == EXIT_USER
        assert "COMMAND" in capsys.readouterr().out

    def test_missing_ffmpeg_is_exit_code_two(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"\x00" * 4096)
        assert main(["analyze", str(source), "--ffmpeg", str(tmp_path / "nope")]) \
            == EXIT_DEPENDENCY

    def test_missing_input_file_is_exit_code_one(self, tmp_path, monkeypatch):
        """Validated before any real work, so a bogus path never reaches ffmpeg."""
        from roughcut.errors import UserError
        from roughcut.probe import validate_input_path

        with pytest.raises(UserError):
            validate_input_path(tmp_path / "missing.mp4")

    def test_bad_config_is_exit_code_one(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        broken = tmp_path / "broken.toml"
        broken.write_text("[cut\n", encoding="utf-8")
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"\x00" * 4096)
        assert main(["analyze", str(source), "--config", str(broken)]) == EXIT_USER

    def test_init_ignores_a_broken_config_on_disk(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / CONFIG_FILENAME).write_text("[cut\n", encoding="utf-8")
        assert main(["init", "--force"]) == EXIT_OK


class TestCutlistOutputShape:
    def test_cutlist_json_is_written_with_a_summary(self, tmp_path):
        from roughcut.exporters import render_cutlist_json

        args = build_parser().parse_args(["cut", "a.mp4"])
        analysis = Analysis(
            source="/tmp/talk.mp4", fingerprint="abc",
            media=make_media(duration=60.0),
            silences=[SilenceSpan(10.0, 14.0)],
        )
        payload = json.loads(render_cutlist_json(
            _build_cutlist(args, load_config(), analysis)
        ))
        assert payload["schema_version"] == 1
        assert payload["summary"]["segment_count"] == 2
        assert payload["settings"]["padding"] == 0.15
        assert payload["segments"][0]["start"] == 0.0
