"""Filler-word flagging."""

from __future__ import annotations

from conftest import make_words
from roughcut.fillers import (
    find_fillers,
    normalise_token,
    prepare_filler_phrases,
    summarise_fillers,
)
from roughcut.models import Word

DEFAULT = ["um", "uh", "like", "you know", "i mean"]


class TestNormalisation:
    def test_strips_punctuation_and_case(self):
        assert normalise_token("Um,") == "um"
        assert normalise_token("YOU!") == "you"

    def test_handles_smart_apostrophes(self):
        assert normalise_token("don’t") == "don't"

    def test_handles_unicode(self):
        assert normalise_token("Café,") == "café"

    def test_phrases_are_deduplicated_and_sorted_longest_first(self):
        phrases = prepare_filler_phrases(["um", "you know", "um", "i mean"])
        assert phrases[0] == ("you", "know") or phrases[0] == ("i", "mean")
        assert ("um",) in phrases
        assert len(phrases) == 3


class TestFindFillers:
    def test_finds_a_single_word(self):
        words = make_words("um hello there")
        found = find_fillers(words, DEFAULT)
        assert len(found) == 1
        assert found[0].kind == "filler"
        assert found[0].start == words[0].start
        assert found[0].end == words[0].end

    def test_matches_multiword_phrases(self):
        words = make_words("so you know it works")
        found = find_fillers(words, DEFAULT)
        assert [f.text for f in found] == ["you know"]
        assert found[0].end == words[2].end

    def test_longest_phrase_wins(self):
        words = make_words("i mean really")
        found = find_fillers(words, ["mean", "i mean"])
        assert len(found) == 1
        assert found[0].text == "i mean"

    def test_ambiguous_words_get_a_lower_score_and_a_note(self):
        found = find_fillers(make_words("it is like huge"), DEFAULT)
        assert len(found) == 1
        assert found[0].score < 0.9
        assert "ambiguous" in found[0].note

    def test_empty_filler_list_finds_nothing(self):
        assert find_fillers(make_words("um uh like"), []) == []

    def test_no_words_finds_nothing(self):
        assert find_fillers([], DEFAULT) == []

    def test_padding_widens_the_flag(self):
        words = [Word(2.0, 2.3, "um")]
        found = find_fillers(words, DEFAULT, padding=0.1)
        assert found[0].start == 1.9
        assert found[0].end == 2.4

    def test_padding_never_goes_negative(self):
        found = find_fillers([Word(0.05, 0.2, "um")], DEFAULT, padding=0.5)
        assert found[0].start == 0.0

    def test_fillers_are_flags_not_cuts(self):
        """The detector returns flags only; it never touches the segment list."""
        found = find_fillers(make_words("um so uh yes"), DEFAULT)
        assert all(f.kind == "filler" for f in found)
        assert all(f.duration >= 0 for f in found)


class TestSummary:
    def test_counts_by_normalised_text(self):
        words = make_words("um yes um no um maybe")
        rows = summarise_fillers(find_fillers(words, DEFAULT))
        assert rows[0][0] == "um"
        assert rows[0][1] == 3
