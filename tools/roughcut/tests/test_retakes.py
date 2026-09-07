"""Retake detection - fuzzy repeated phrases inside a time window."""

from __future__ import annotations

from conftest import make_transcript
from roughcut.models import Transcript
from roughcut.retakes import find_retakes, phrases_from_words, similarity
from conftest import make_words

LINE = "welcome back to the channel today we are building something."


class TestSimilarity:
    def test_identical_is_one(self):
        assert similarity(["a", "b"], ["a", "b"]) == 1.0

    def test_disjoint_is_zero(self):
        assert similarity(["a"], ["z"]) == 0.0

    def test_empty_is_zero(self):
        assert similarity([], ["a"]) == 0.0


class TestPhraseSplitting:
    def test_splits_on_sentence_endings(self):
        words = make_words("hello there. how are you?")
        phrases = phrases_from_words(words)
        assert len(phrases) == 2

    def test_caps_runaway_sentences(self):
        words = make_words(" ".join(["word"] * 70))
        phrases = phrases_from_words(words, max_words=30)
        assert len(phrases) == 3


class TestFindRetakes:
    def test_exact_repeat_flags_the_earlier_take(self):
        transcript = make_transcript((0.0, LINE), (10.0, LINE))
        flagged = find_retakes(transcript, window=30.0)
        assert len(flagged) == 1
        assert flagged[0].start == 0.0
        assert flagged[0].kind == "retake"
        assert "repeated at" in flagged[0].note

    def test_near_repeat_is_flagged(self):
        transcript = make_transcript(
            (0.0, "welcome back to the channel today."),
            (8.0, "welcome back to the channel today folks."),
        )
        flagged = find_retakes(transcript, window=30.0, threshold=0.8)
        assert len(flagged) == 1

    def test_repeat_outside_the_window_is_ignored(self):
        transcript = make_transcript((0.0, LINE), (200.0, LINE))
        assert find_retakes(transcript, window=30.0) == []

    def test_below_threshold_is_ignored(self):
        transcript = make_transcript(
            (0.0, "the quick brown fox jumps over."),
            (5.0, "completely different words entirely here."),
        )
        assert find_retakes(transcript, window=30.0, threshold=0.86) == []

    def test_short_phrases_are_ignored(self):
        transcript = make_transcript((0.0, "okay so."), (3.0, "okay so."))
        assert find_retakes(transcript, min_words=4) == []

    def test_empty_transcript_is_safe(self):
        assert find_retakes(Transcript()) == []

    def test_three_takes_flag_the_first_two(self):
        transcript = make_transcript((0.0, LINE), (10.0, LINE), (20.0, LINE))
        flagged = find_retakes(transcript, window=30.0)
        assert len(flagged) == 2
        assert [round(f.start) for f in flagged] == [0, 10]

    def test_score_is_reported(self):
        transcript = make_transcript((0.0, LINE), (10.0, LINE))
        assert find_retakes(transcript)[0].score == 1.0

    def test_zero_window_disables_detection(self):
        transcript = make_transcript((0.0, LINE), (10.0, LINE))
        assert find_retakes(transcript, window=0.0) == []
