from app.parser import TranscriptFormatError, parse_transcript
import pytest


def test_bracket_dash_and_name_first_formats():
    raw = """
# Title: Billing
# Date: 2026-03-04

[00:01:12] Priya: We decided to use Postgres.
This stays with Priya.
00:02:02 - Luis: I'll migrate the schema by Thursday.
Mei [00:02:20]: I will confirm the freeze by Wednesday.
"""
    parsed = parse_transcript(raw)
    assert parsed.title == "Billing"
    assert parsed.date == "2026-03-04"
    assert parsed.timed is True
    assert [turn.speaker for turn in parsed.turns] == ["Priya", "Luis", "Mei"]
    assert "This stays with Priya." in parsed.turns[0].text
    assert parsed.turns[1].seconds == 2 * 60 + 2
    assert parsed.turns[2].timestamp == "00:02:20"


def test_plain_speaker_lines_get_synthetic_times():
    parsed = parse_transcript("Priya: Hello there.\nLuis: Morning.")
    assert parsed.timed is False
    assert parsed.turns[0].speaker == "Priya"
    assert parsed.turns[0].timestamp == "00:00:00"
    assert parsed.turns[1].seconds == 5


def test_prose_without_speakers_is_one_turn():
    parsed = parse_transcript("We should ship the billing service on Friday.")
    assert len(parsed.turns) == 1
    assert parsed.turns[0].speaker == "Speaker"


def test_empty_transcript_is_rejected():
    with pytest.raises(TranscriptFormatError):
        parse_transcript("   \n  ")
