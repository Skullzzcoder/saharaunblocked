"""Config loading and the defaults <- file <- flag precedence chain."""

from __future__ import annotations

import pytest

from roughcut.config import (
    CONFIG_FILENAME,
    DEFAULT_CONFIG_TEXT,
    DEFAULTS,
    Config,
    find_config,
    load_config,
)
from roughcut.errors import UserError


class TestDefaults:
    def test_bare_config_has_the_documented_defaults(self):
        config = load_config()
        assert config.get("cut.max_silence") == 0.6
        assert config.get("cut.padding") == 0.15
        assert config.get("cut.min_gap") == 0.25
        assert config.get("cut.min_clip") == 0.4
        assert config.get("cut.retake_window") == 30.0
        assert config.get("subs.chars_per_line") == 42
        assert config.get("audio.target_lufs") == -14.0
        assert config.get("audio.true_peak") == -1.0

    def test_shipped_template_parses_and_matches_the_defaults(self, tmp_path):
        path = tmp_path / CONFIG_FILENAME
        path.write_text(DEFAULT_CONFIG_TEXT, encoding="utf-8")
        config = load_config(path)
        for section, values in DEFAULTS.items():
            for key, value in values.items():
                assert config.get(f"{section}.{key}") == value, f"{section}.{key}"

    def test_dotted_key_must_have_a_section(self):
        with pytest.raises(ValueError):
            Config().get("padding")

    def test_missing_key_returns_the_fallback(self):
        assert load_config().get("cut.nonexistent", "fallback") == "fallback"


class TestFileLoading:
    def test_values_from_the_file_win_over_defaults(self, tmp_path):
        path = tmp_path / CONFIG_FILENAME
        path.write_text("[cut]\npadding = 0.5\n", encoding="utf-8")
        config = load_config(path)
        assert config.get("cut.padding") == 0.5
        assert config.get("cut.min_gap") == 0.25  # untouched

    def test_missing_explicit_file_is_a_user_error(self, tmp_path):
        with pytest.raises(UserError, match="not found"):
            load_config(tmp_path / "nope.toml")

    def test_malformed_toml_is_a_user_error(self, tmp_path):
        path = tmp_path / CONFIG_FILENAME
        path.write_text("[cut\npadding =", encoding="utf-8")
        with pytest.raises(UserError, match="not valid TOML"):
            load_config(path)

    def test_unknown_sections_are_ignored_not_fatal(self, tmp_path):
        path = tmp_path / CONFIG_FILENAME
        path.write_text("[nonsense]\nfoo = 1\n[cut]\npadding = 0.2\n", encoding="utf-8")
        config = load_config(path)
        assert config.get("cut.padding") == 0.2
        assert "nonsense" not in config.data

    def test_lists_are_replaced_wholesale(self, tmp_path):
        path = tmp_path / CONFIG_FILENAME
        path.write_text('[cut]\nfillers = ["ehm"]\n', encoding="utf-8")
        assert load_config(path).get("cut.fillers") == ["ehm"]

    def test_search_walks_up_the_tree(self, tmp_path):
        (tmp_path / CONFIG_FILENAME).write_text("[cut]\npadding = 0.9\n", encoding="utf-8")
        nested = tmp_path / "a" / "b" / "c"
        nested.mkdir(parents=True)
        assert find_config(nested) == tmp_path / CONFIG_FILENAME
        assert load_config(search_from=nested).get("cut.padding") == 0.9

    def test_search_returns_none_when_nothing_is_found(self, tmp_path):
        assert find_config(tmp_path) is None


class TestResolution:
    def test_cli_override_wins(self):
        config = load_config()
        assert config.resolve("cut.padding", 0.42) == 0.42

    def test_none_override_falls_back_to_the_config(self):
        config = load_config()
        assert config.resolve("cut.padding", None) == 0.15

    def test_zero_is_a_real_override_not_a_falsy_miss(self):
        config = load_config()
        assert config.resolve("cut.padding", 0.0) == 0.0

    def test_false_is_a_real_override(self):
        config = load_config()
        assert config.resolve("analyze.vad_filter", False) is False

    def test_default_is_used_when_the_key_is_absent(self):
        config = load_config()
        assert config.resolve("cut.missing", None, "fallback") == "fallback"

    def test_to_dict_is_a_copy(self):
        config = load_config()
        snapshot = config.to_dict()
        snapshot["cut"]["padding"] = 99
        assert config.get("cut.padding") == 0.15
