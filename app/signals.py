"""Pull decision and action lines out of speaker turns.

This is deliberately a small set of phrases people actually use in meetings.
It will miss soft agreements ("sounds good") and it will sometimes flag a
polite "can you" that is not a real task. Those misses are called out in the UI
by keeping the original sentence next to every extracted item.
"""

from __future__ import annotations

import re

from app.parser import Turn

_DECISION = re.compile(
    r"(?:"
    r"\b(?:we decided|we agreed|we have agreed|"
    r"let's go with|lets go with|we will go with|we'll go with|"
    r"we will use|we'll use|we are going with|we're going with|"
    r"we will not|we won't|we'll not|"
    r"the decision is|approved|signed off)\b"
    # "decision:" cannot use a trailing word boundary; ":" is not a word character.
    r"|(?<![A-Za-z])decision:"
    r")",
    re.IGNORECASE,
)

_ACTION = re.compile(
    r"("
    r"\b(i'll|i will|i am going to|i'm going to)\b|"
    r"\baction item\b|"
    r"\bfollow up\b|"
    r"\bcan you\b|"
    r"\bcould you\b|"
    r"\bplease\b.{0,40}\bby\b"
    r")",
    re.IGNORECASE,
)
# "It will" / "We will" are not assignments. A person's name plus "will" is.
_NOT_NAMES = {"it", "we", "this", "that", "there", "they", "he", "she", "i", "what", "who"}

_DUE = re.compile(
    r"\b(?:by|before)\s+"
    r"(today|tonight|tomorrow|end of day|"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?:\s+noon)?)",
    re.IGNORECASE,
)
_LOOSE_DUE = re.compile(r"\b(today|tomorrow|tonight)\b", re.IGNORECASE)
_OWNER_FOR = re.compile(r"\baction item for\s+([A-Za-z][a-z]+)\b", re.IGNORECASE)
_OWNER_WILL = re.compile(r"\b([A-Z][a-z]+)\s+will\b")
_ADDRESSED = re.compile(r"\b([A-Z][a-z]+),\s+(?:can|could)\s+you\b")
_SELF = re.compile(r"\b(i'll|i will|i am going to|i'm going to)\b", re.IGNORECASE)


def is_decision(text: str) -> bool:
    return _DECISION.search(text) is not None


def is_action(text: str) -> bool:
    if _ACTION.search(text):
        return True
    named = _OWNER_WILL.search(text)
    return named is not None and named.group(1).lower() not in _NOT_NAMES


def extract_items(
    turns: list[Turn], *, meeting_id: str, meeting_title: str
) -> tuple[list[dict], list[dict]]:
    decisions: list[dict] = []
    actions: list[dict] = []
    for turn in turns:
        base = {
            "speaker": turn.speaker,
            "timestamp": turn.timestamp,
            "seconds": turn.seconds,
            "text": turn.text,
            "meeting_id": meeting_id,
            "meeting_title": meeting_title,
        }
        if is_decision(turn.text):
            decisions.append(dict(base))
        if is_action(turn.text):
            item = dict(base)
            item["owner"] = _owner(turn.speaker, turn.text)
            item["due"] = _due(turn.text)
            actions.append(item)
    return decisions, actions


def _owner(speaker: str, text: str) -> str:
    named = _OWNER_FOR.search(text)
    if named:
        return named.group(1)
    addressed = _ADDRESSED.search(text)
    if addressed:
        return addressed.group(1)
    will = _OWNER_WILL.search(text)
    if will and will.group(1).lower() not in _NOT_NAMES:
        return will.group(1)
    if _SELF.search(text):
        return speaker
    return speaker


def _due(text: str) -> str:
    match = _DUE.search(text)
    if match:
        return match.group(1)
    loose = _LOOSE_DUE.search(text)
    if loose:
        return loose.group(1)
    return ""
