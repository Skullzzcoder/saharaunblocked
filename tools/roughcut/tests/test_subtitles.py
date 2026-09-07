"""Caption chunking and subtitle rendering."""

from __future__ import annotations

import re

from conftest import make_media, make_words
from roughcut.models import Caption, Segment, Word
from roughcut.subtitles import (
    chunk_words,
    render_ass,
    render_srt,
    retime_captions,
    wrap_lines,
)


class TestWrapping:
    def test_short_text_stays_on_one_line(self):
        assert wrap_lines(["hello", "there"], 42, 2) == ["hello there"]

    def test_long_text_is_balanced_across_two_lines(self):
        words = "the quick brown fox jumps over the lazy dog again".split()
        lines = wrap_lines(words, 30, 2)
        assert len(lines) == 2
        assert all(len(line) <= 30 for line in lines)
        assert abs(len(lines[0]) - len(lines[1])) <= 8

    def test_never_exceeds_max_lines(self):
        words = ["word"] * 40
        assert len(wrap_lines(words, 20, 2)) <= 2

    def test_a_single_huge_word_is_not_split(self):
        lines = wrap_lines(["supercalifragilisticexpialidocious"], 10, 2)
        assert lines == ["supercalifragilisticexpialidocious"]

    def test_empty_input(self):
        assert wrap_lines([], 42, 2) == []


class TestChunking:
    def test_breaks_on_a_pause(self):
        words = [
            Word(0.0, 0.4, "one"), Word(0.5, 0.9, "two"),
            Word(3.0, 3.4, "three"), Word(3.5, 3.9, "four"),
        ]
        captions = chunk_words(words, pause_threshold=0.45)
        assert len(captions) == 2
        assert captions[0].text == "one two"

    def test_breaks_on_a_sentence_ending(self):
        words = make_words("this is done. now something else")
        captions = chunk_words(words, pause_threshold=5.0, chars_per_line=200)
        assert len(captions) == 2
        assert captions[0].text.endswith("done.")

    def test_respects_the_character_budget(self):
        words = make_words(" ".join(["alpha"] * 40), gap=0.0)
        captions = chunk_words(words, chars_per_line=20, max_lines=2,
                               pause_threshold=10.0, max_duration=1000.0)
        assert all(len(c.text.replace("\n", " ")) <= 41 for c in captions)

    def test_respects_max_duration(self):
        words = make_words(" ".join(["x"] * 30), word_duration=0.5, gap=0.0)
        captions = chunk_words(words, max_duration=3.0, pause_threshold=10.0,
                               chars_per_line=500)
        assert all(c.duration <= 3.6 for c in captions)

    def test_never_produces_more_than_max_lines(self):
        words = make_words(" ".join(["alpha"] * 30), gap=0.0)
        captions = chunk_words(words, chars_per_line=20, max_lines=2)
        assert all(len(c.lines) <= 2 for c in captions)

    def test_short_caption_is_extended_but_not_into_the_next(self):
        words = [Word(0.0, 0.2, "hi."), Word(1.0, 1.4, "there")]
        captions = chunk_words(words, min_duration=2.0)
        assert captions[0].end <= captions[1].start + 1e-9

    def test_no_words_no_captions(self):
        assert chunk_words([]) == []

    def test_captions_are_ordered_and_non_overlapping(self):
        captions = chunk_words(make_words(" ".join(["word"] * 60)))
        for previous, current in zip(captions, captions[1:]):
            assert previous.end <= current.start + 1e-9


class TestSrt:
    def test_format_is_well_formed(self):
        captions = [Caption(1.0, 2.5, ("hello",)), Caption(3.0, 4.0, ("world",))]
        text = render_srt(captions)
        assert text.startswith("1\n00:00:01,000 --> 00:00:02,500\nhello")
        assert "\n2\n00:00:03,000 --> 00:00:04,000\nworld" in text

    def test_hours_are_rendered(self):
        text = render_srt([Caption(3661.5, 3662.0, ("late",))])
        assert "01:01:01,500" in text

    def test_two_line_caption_keeps_the_break(self):
        text = render_srt([Caption(0.0, 1.0, ("first", "second"))])
        assert "first\nsecond" in text


class TestAss:
    def test_has_a_style_block_and_events(self):
        text = render_ass([Caption(0.0, 1.0, ("hi",))], info=make_media())
        assert "[V4+ Styles]" in text
        assert "Style: Roughcut," in text
        assert re.search(r"Dialogue: 0,0:00:00\.00,0:00:01\.00,Roughcut", text)

    def test_uses_line_breaks_ass_understands(self):
        text = render_ass([Caption(0.0, 1.0, ("one", "two"))])
        assert "one\\Ntwo" in text

    def test_style_is_bold_outlined_and_bottom_centred(self):
        style = [l for l in render_ass([]).splitlines() if l.startswith("Style:")][0]
        fields = style.split(",")
        assert fields[7] == "-1"        # Bold
        assert float(fields[16]) > 0    # Outline
        assert float(fields[17]) > 0    # Shadow
        assert fields[18] == "2"        # bottom-centre alignment
        assert int(fields[21]) > 0      # vertical safe-area margin

    def test_font_size_scales_with_resolution(self):
        hd = render_ass([], info=make_media(width=1920, height=1080), font_size=54)
        uhd = render_ass([], info=make_media(width=3840, height=2160), font_size=54)
        hd_size = int(hd.split("Style: Roughcut,")[1].split(",")[1])
        uhd_size = int(uhd.split("Style: Roughcut,")[1].split(",")[1])
        assert uhd_size == hd_size * 2

    def test_braces_are_escaped_so_they_are_not_override_tags(self):
        text = render_ass([Caption(0.0, 1.0, ("{not a tag}",))])
        assert "\\{not a tag\\}" in text

    def test_playres_matches_the_source(self):
        text = render_ass([], info=make_media(width=1280, height=720))
        assert "PlayResX: 1280" in text
        assert "PlayResY: 720" in text


class TestRetiming:
    SEGMENTS = [Segment(0.0, 10.0), Segment(20.0, 30.0)]

    def test_caption_inside_the_first_segment_is_unchanged(self):
        retimed = retime_captions([Caption(1.0, 2.0, ("a",))], self.SEGMENTS)
        assert retimed[0].start == 1.0

    def test_caption_in_the_second_segment_shifts_back(self):
        retimed = retime_captions([Caption(21.0, 22.0, ("b",))], self.SEGMENTS)
        assert retimed[0].start == 11.0
        assert retimed[0].end == 12.0

    def test_caption_in_a_removed_region_disappears(self):
        assert retime_captions([Caption(12.0, 13.0, ("gone",))], self.SEGMENTS) == []

    def test_caption_straddling_a_cut_survives_across_the_join(self):
        """Both ends survived the cut, so the caption spans the join."""
        retimed = retime_captions([Caption(9.0, 21.0, ("half",))], self.SEGMENTS)
        assert len(retimed) == 1
        assert retimed[0].start == 9.0
        assert retimed[0].end == 11.0

    def test_caption_ending_inside_a_removed_region_is_clipped(self):
        retimed = retime_captions([Caption(9.0, 15.0, ("half",))], self.SEGMENTS)
        assert len(retimed) == 1
        assert retimed[0].start == 9.0
        assert retimed[0].end <= 10.0 + 1e-9

    def test_no_segments_passes_through(self):
        captions = [Caption(1.0, 2.0, ("x",))]
        assert retime_captions(captions, []) == captions
