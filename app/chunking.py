"""Group speaker turns into short overlapping passages for retrieval."""

from __future__ import annotations

from app.parser import Turn


def chunk_turns(turns: list[Turn], max_chars: int = 700) -> list[list[Turn]]:
    """Pack turns until `max_chars`, then start a new passage that repeats the last turn.

    The overlap keeps a decision and the sentence that motivated it in the same passage
    when they sit on the boundary.
    """
    if not turns:
        return []
    chunks: list[list[Turn]] = []
    current: list[Turn] = []
    size = 0
    for turn in turns:
        line_len = len(turn.text) + len(turn.speaker) + len(turn.timestamp) + 8
        if current and size + line_len > max_chars:
            chunks.append(current)
            overlap = current[-1]
            current = [overlap]
            size = len(overlap.text) + len(overlap.speaker) + len(overlap.timestamp) + 8
        current.append(turn)
        size += line_len
    if current:
        chunks.append(current)
    return chunks


def render_chunk(turns: list[Turn]) -> str:
    speakers: list[str] = []
    for turn in turns:
        if turn.speaker not in speakers:
            speakers.append(turn.speaker)
    header = f"[{turns[0].timestamp}–{turns[-1].timestamp}] Speakers: {', '.join(speakers)}"
    lines = [f"{turn.speaker} ({turn.timestamp}): {turn.text}" for turn in turns]
    return "\n".join([header, *lines])
