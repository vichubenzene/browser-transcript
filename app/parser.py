"""Parse meeting transcripts into speaker turns.

Accepted layouts:

    # Title: Product sync
    # Date: 2026-03-04
    [00:01:12] Priya: We decided to use Postgres.
    00:01:38 - Mei: I will confirm the freeze window.
    Luis [00:02:02]: I'll migrate the schema by Thursday.

Plain lines without timestamps (voice notes, for example) are kept.
Each paragraph becomes a turn labeled Speaker, with a synthetic timestamp,
so the rest of the pipeline still has something to cite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    speaker: str
    timestamp: str
    seconds: int
    text: str


@dataclass(frozen=True)
class Transcript:
    title: str | None
    date: str | None
    turns: list[Turn]
    timed: bool


class TranscriptFormatError(ValueError):
    """Raised when a file has no usable dialogue."""


_TITLE = re.compile(r"^#\s*title\s*:\s*(.+)$", re.IGNORECASE)
_DATE = re.compile(r"^#\s*date\s*:\s*(.+)$", re.IGNORECASE)

# [00:01:12] Priya: text    or    00:01:12 Priya: text
_BRACKET = re.compile(
    r"^\[?(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\]?\s+(?P<speaker>[^:\n]{1,80}):\s*(?P<text>.+)$"
)
# 00:01:12 - Priya: text
_DASH = re.compile(
    r"^(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\s*[-–—]\s*(?P<speaker>[^:\n]{1,80}):\s*(?P<text>.+)$"
)
# Priya [00:01:12]: text
_NAME_FIRST = re.compile(
    r"^(?P<speaker>[^\[\]:\n]{1,80})\s*\[(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\]\s*:\s*(?P<text>.+)$"
)
# Priya: text   (no clock — used only when the file has zero timed lines)
_SPEAKER_ONLY = re.compile(
    r"^(?P<speaker>[A-Za-z][A-Za-z .'\-]{0,40}):\s*(?P<text>\S.+)$"
)

_TIMED = (_DASH, _NAME_FIRST, _BRACKET)


def parse_transcript(raw: str, *, fallback_title: str | None = None) -> Transcript:
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise TranscriptFormatError("The transcript is empty.")

    title: str | None = None
    date: str | None = None
    body: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.split("\n"), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        title_match = _TITLE.match(stripped)
        if title_match:
            title = title_match.group(1).strip()
            continue
        date_match = _DATE.match(stripped)
        if date_match:
            date = date_match.group(1).strip()
            continue
        if stripped.startswith("#"):
            continue
        body.append((lineno, stripped))

    timed_turns, leftovers = _parse_timed(body)
    if timed_turns:
        turns = _attach_continuations(timed_turns, leftovers)
        return Transcript(
            title=title or fallback_title,
            date=date,
            turns=turns,
            timed=True,
        )

    plain_turns = _parse_plain(body)
    if not plain_turns:
        raise TranscriptFormatError(
            "No speaker turns found. Use lines like "
            "[00:01:12] Priya: We decided to ship Friday."
        )
    return Transcript(
        title=title or fallback_title,
        date=date,
        turns=plain_turns,
        timed=False,
    )


def _parse_timed(
    body: list[tuple[int, str]],
) -> tuple[list[tuple[int, Turn]], list[tuple[int, str]]]:
    turns: list[tuple[int, Turn]] = []
    leftovers: list[tuple[int, str]] = []
    for lineno, line in body:
        parsed = _match_timed(line)
        if parsed is None:
            leftovers.append((lineno, line))
            continue
        speaker, timestamp, text = parsed
        turns.append(
            (
                lineno,
                Turn(
                    speaker=_clean_speaker(speaker),
                    timestamp=timestamp,
                    seconds=timestamp_to_seconds(timestamp),
                    text=text.strip(),
                ),
            )
        )
    return turns, leftovers


def _match_timed(line: str) -> tuple[str, str, str] | None:
    for pattern in _TIMED:
        match = pattern.match(line)
        if match:
            return match.group("speaker"), match.group("ts"), match.group("text")
    return None


def _attach_continuations(
    turns: list[tuple[int, Turn]], leftovers: list[tuple[int, str]]
) -> list[Turn]:
    """Append unmatched lines to the preceding turn. A leading unmatched line is an error."""
    if not turns:
        return []
    by_line = {lineno: turn for lineno, turn in turns}
    ordered = [lineno for lineno, _ in turns]
    extra: dict[int, list[str]] = {lineno: [] for lineno in ordered}
    first = ordered[0]
    for lineno, line in leftovers:
        if lineno < first:
            raise TranscriptFormatError(
                f"Line {lineno} has no speaker or timestamp: {line}"
            )
        previous = max(n for n in ordered if n < lineno)
        extra[previous].append(line)
    merged: list[Turn] = []
    for lineno in ordered:
        turn = by_line[lineno]
        if extra[lineno]:
            text = " ".join([turn.text, *extra[lineno]])
            turn = Turn(turn.speaker, turn.timestamp, turn.seconds, text)
        if turn.text:
            merged.append(turn)
    return merged


def _parse_plain(body: list[tuple[int, str]]) -> list[Turn]:
    labeled: list[tuple[str, str]] = []
    unlabeled: list[str] = []
    for _, line in body:
        match = _SPEAKER_ONLY.match(line)
        if match and len(match.group("speaker").split()) <= 4:
            labeled.append((match.group("speaker"), match.group("text").strip()))
        else:
            unlabeled.append(line)

    # Mixed files with only a couple of "Name:" lines are treated as prose.
    if labeled and len(labeled) >= len(unlabeled):
        turns = []
        for index, (speaker, text) in enumerate(labeled):
            seconds = index * 5
            turns.append(
                Turn(_clean_speaker(speaker), _format_seconds(seconds), seconds, text)
            )
        return turns

    prose = " ".join(line for _, line in body).strip()
    if not prose:
        return []
    return [Turn("Speaker", "00:00:00", 0, prose)]


def _clean_speaker(name: str) -> str:
    cleaned = " ".join(name.strip().strip("-").split())
    return cleaned or "Speaker"


def timestamp_to_seconds(timestamp: str) -> int:
    parts = [int(part) for part in timestamp.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds
    hours, minutes, seconds = parts
    return hours * 3600 + minutes * 60 + seconds


def _format_seconds(total: int) -> str:
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
