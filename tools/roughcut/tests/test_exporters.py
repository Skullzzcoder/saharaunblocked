"""Timeline exporters: cutlist JSON, FCPXML v1.9, CMX3600 EDL."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from fractions import Fraction

import pytest

from conftest import make_cutlist, make_media
from roughcut.errors import UserError
from roughcut.exporters import load_cutlist, render_cutlist_json, render_edl, render_fcpxml
from roughcut.models import Cutlist, FlaggedCut, Segment

SEGMENTS = [Segment(0.0, 10.0), Segment(20.0, 35.0), Segment(40.0, 50.0)]


def parse(document: str) -> ET.Element:
    return ET.fromstring(document)


class TestCutlistJson:
    def test_round_trips(self, tmp_path):
        cutlist = make_cutlist(SEGMENTS, optional=[FlaggedCut(5.0, 5.4, "filler", "um")])
        path = tmp_path / "cutlist.json"
        path.write_text(render_cutlist_json(cutlist), encoding="utf-8")
        loaded = load_cutlist(path)
        assert [s.start for s in loaded.segments] == [s.start for s in cutlist.segments]
        assert loaded.optional_cuts[0].text == "um"
        assert loaded.media.duration == cutlist.media.duration

    def test_summary_block_is_present_and_correct(self):
        payload = json.loads(render_cutlist_json(make_cutlist(SEGMENTS)))
        summary = payload["summary"]
        assert summary["cut_duration"] == 35.0
        assert summary["source_duration"] == 60.0
        assert summary["time_saved"] == 25.0
        assert summary["segment_count"] == 3

    def test_is_hand_editable_indented_json(self):
        text = render_cutlist_json(make_cutlist(SEGMENTS))
        assert text.startswith("{\n  ")
        assert text.endswith("\n")

    def test_rejects_a_non_cutlist_file(self, tmp_path):
        path = tmp_path / "junk.json"
        path.write_text('{"hello": 1}', encoding="utf-8")
        with pytest.raises(UserError):
            load_cutlist(path)

    def test_rejects_broken_json(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(UserError):
            load_cutlist(path)

    def test_validates_hand_edited_overlaps(self, tmp_path):
        cutlist = make_cutlist([Segment(0, 10), Segment(5, 20)])
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(cutlist.to_dict()), encoding="utf-8")
        with pytest.raises(UserError, match="overlaps"):
            load_cutlist(path)


class TestFcpxml:
    def test_is_valid_xml_with_the_right_version(self):
        root = parse(render_fcpxml(make_cutlist(SEGMENTS)))
        assert root.tag == "fcpxml"
        assert root.attrib["version"] == "1.9"

    def test_one_asset_clip_per_segment(self):
        root = parse(render_fcpxml(make_cutlist(SEGMENTS)))
        clips = root.findall(".//spine/asset-clip")
        assert len(clips) == len(SEGMENTS)

    def test_clip_offsets_are_contiguous(self):
        root = parse(render_fcpxml(make_cutlist(SEGMENTS)))
        cursor = Fraction(0)
        for clip in root.findall(".//spine/asset-clip"):
            offset = Fraction(clip.attrib["offset"].rstrip("s"))
            duration = Fraction(clip.attrib["duration"].rstrip("s"))
            assert offset == cursor
            cursor += duration
        assert cursor > 0

    def test_times_are_exact_multiples_of_the_frame_duration(self):
        root = parse(render_fcpxml(make_cutlist(SEGMENTS)))
        frame = Fraction(root.find(".//format").attrib["frameDuration"].rstrip("s"))
        for clip in root.findall(".//spine/asset-clip"):
            for key in ("offset", "start", "duration"):
                value = Fraction(clip.attrib[key].rstrip("s"))
                assert (value / frame).denominator == 1

    def test_frame_duration_matches_2997(self):
        root = parse(render_fcpxml(make_cutlist(SEGMENTS)))
        assert root.find(".//format").attrib["frameDuration"] == "1001/30000s"

    def test_media_rep_is_a_file_uri(self):
        media = make_media(path="/tmp/My Vidéo.mp4")
        root = parse(render_fcpxml(make_cutlist(SEGMENTS, media=media)))
        src = root.find(".//media-rep").attrib["src"]
        assert src.startswith("file:///")
        assert "%20" in src

    def test_flagged_cuts_become_markers(self):
        cutlist = make_cutlist(
            SEGMENTS,
            optional=[FlaggedCut(5.0, 5.4, "retake", "hello again", 0.9, "repeated at 25s")],
        )
        root = parse(render_fcpxml(cutlist))
        markers = root.findall(".//marker")
        assert len(markers) == 1
        assert markers[0].attrib["value"].startswith("RETAKE: hello again")

    def test_markers_can_be_disabled(self):
        cutlist = make_cutlist(SEGMENTS, optional=[FlaggedCut(5.0, 5.4, "filler", "um")])
        root = parse(render_fcpxml(cutlist, include_markers=False))
        assert root.findall(".//marker") == []

    def test_markers_outside_a_segment_are_skipped(self):
        cutlist = make_cutlist(SEGMENTS, optional=[FlaggedCut(15.0, 15.4, "filler", "um")])
        assert parse(render_fcpxml(cutlist)).findall(".//marker") == []

    def test_audio_only_source_still_exports(self):
        media = make_media(has_video=False, path="/tmp/voice.wav")
        root = parse(render_fcpxml(make_cutlist([Segment(0, 5)], media=media)))
        asset = root.find(".//asset")
        assert asset.attrib["hasVideo"] == "0"
        assert asset.attrib["hasAudio"] == "1"

    def test_integer_frame_rate_uses_whole_seconds(self):
        media = make_media(fps="25/1")
        root = parse(render_fcpxml(make_cutlist([Segment(0, 10)], media=media)))
        assert root.find(".//spine/asset-clip").attrib["duration"] == "10s"

    def test_unicode_names_survive(self):
        media = make_media(path="/tmp/Ünïcode Tãlk.mp4")
        document = render_fcpxml(make_cutlist(SEGMENTS, media=media))
        parse(document)
        assert "Ünïcode Tãlk" in document


class TestEdl:
    EVENT_RE = re.compile(
        r"^(\d{3})  (\S+)\s+(\S+)\s+C\s+"
        r"(\d{2}:\d{2}:\d{2}[:;]\d{2}) (\d{2}:\d{2}:\d{2}[:;]\d{2}) "
        r"(\d{2}:\d{2}:\d{2}[:;]\d{2}) (\d{2}:\d{2}:\d{2}[:;]\d{2})$"
    )

    def test_header_is_cmx3600(self):
        text = render_edl(make_cutlist(SEGMENTS))
        assert text.startswith("TITLE: ")
        assert "FCM: " in text

    def test_one_event_per_segment_in_the_expected_shape(self):
        text = render_edl(make_cutlist(SEGMENTS))
        events = [line for line in text.splitlines() if self.EVENT_RE.match(line)]
        assert len(events) == len(SEGMENTS)

    def test_record_timecodes_are_contiguous(self):
        text = render_edl(make_cutlist(SEGMENTS), drop_frame=False)
        events = [self.EVENT_RE.match(l) for l in text.splitlines() if self.EVENT_RE.match(l)]
        assert events[0].group(6) == "00:00:00:00"
        assert events[1].group(6) == events[0].group(7)
        assert events[2].group(6) == events[1].group(7)

    def test_source_timecodes_match_the_segments(self):
        text = render_edl(make_cutlist(SEGMENTS), drop_frame=False)
        first = self.EVENT_RE.match(text.splitlines()[3])
        assert first.group(4) == "00:00:00:00"
        # CMX3600 out-points are exclusive: a 10s clip ends at 00:00:10:00.
        assert first.group(5) == "00:00:10:00"

    def test_drop_frame_is_selected_for_2997(self):
        assert "FCM: DROP FRAME" in render_edl(make_cutlist(SEGMENTS))

    def test_non_drop_for_25fps(self):
        media = make_media(fps="25/1")
        text = render_edl(make_cutlist(SEGMENTS, media=media))
        assert "FCM: NON-DROP FRAME" in text
        assert ";" not in text.split("FCM")[1]

    def test_clip_name_comment_is_present(self):
        text = render_edl(make_cutlist(SEGMENTS))
        assert text.count("* FROM CLIP NAME: talk.mp4") == len(SEGMENTS)

    def test_flags_are_written_as_comments(self):
        cutlist = make_cutlist(SEGMENTS, optional=[FlaggedCut(5.0, 5.4, "filler", "um")])
        assert "* FLAG FILLER" in render_edl(cutlist)

    def test_reel_name_is_sanitised(self):
        text = render_edl(make_cutlist(SEGMENTS), reel="my reel name!")
        assert "MYREELNA" in text

    def test_empty_segments_still_produce_a_header(self):
        text = render_edl(Cutlist(source="x", media=make_media(), segments=[]))
        assert "TITLE:" in text
