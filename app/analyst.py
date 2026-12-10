"""Answer questions from retrieved lines. No generative model is required.

Every point returned here is a sentence that occurred in a transcript.
Optional Ollama phrasing can rewrite the lead-in, and only when that local
server is configured. The points themselves are never replaced.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL

log = logging.getLogger("quorum.analyst")

ABSTAIN = (
    "I can't answer that from the indexed transcripts. "
    "Ask about a discussion, a decision, or an action item that was actually said."
)

_STOP = {
    "the", "a", "an", "and", "or", "but", "if", "in", "on", "of", "for", "to",
    "from", "with", "at", "by", "we", "our", "you", "your", "i", "me", "my",
    "they", "their", "it", "its", "this", "that", "these", "those", "what",
    "which", "who", "whom", "whose", "when", "where", "why", "how", "did",
    "do", "does", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "will", "would", "can", "could", "should", "about", "into",
    "than", "then", "there", "here", "just", "only", "also", "any", "some",
    "tell", "show", "list", "give", "please", "meeting", "meetings",
    "transcript", "transcripts", "said", "say", "says", "mention", "mentioned",
}

_INTENT_STOP = {
    "actions": {"action", "actions", "item", "items", "assigned", "responsible", "todo", "owner", "owns"},
    "decisions": {"decide", "decided", "decision", "decisions", "agreed", "agreement", "chosen", "choice"},
    "discussion": {"discuss", "discussed", "discussion", "summary", "summarize", "summarise", "overview"},
    "general": set(),
}

_TURN_LINE = re.compile(
    r"^(?P<speaker>.+?) \((?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\): (?P<text>.+)$"
)


def classify_intent(question: str) -> str:
    text = question.lower()
    if any(
        phrase in text
        for phrase in (
            "action item",
            "action items",
            "to-do",
            "todo",
            "follow up",
            "follow-up",
            "next step",
            "who will",
            "who owns",
            "who is",
            "who should",
            "assigned to",
        )
    ):
        return "actions"
    if any(
        phrase in text
        for phrase in (
            "decide",
            "decision",
            "agreed",
            "agreement",
            "go with",
            "chosen",
            "conclude",
        )
    ):
        return "decisions"
    if any(
        phrase in text
        for phrase in (
            "summar",
            "overview",
            "what did we discuss",
            "what was discussed",
            "discussion",
        )
    ):
        return "discussion"
    return "general"


def content_terms(question: str, intent: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9']+", question.lower())
    blocked = _STOP | _INTENT_STOP.get(intent, set())
    terms: list[str] = []
    for token in tokens:
        if len(token) < 3 or token in blocked or token in terms:
            continue
        terms.append(token)
    return terms


def answer_question(
    question: str,
    *,
    decisions: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    hits: list[dict[str, Any]],
    scope_label: str,
    speakers: list[str],
) -> dict[str, Any]:
    intent = classify_intent(question)
    terms = content_terms(question, intent)
    chosen_hits = select_hits(hits, terms)
    hit_docs = [hit["document"] for hit in chosen_hits]

    if intent == "decisions":
        records = filter_records(decisions, terms, hit_docs)
        points = [_point_from_record(record) for record in records]
        points = prefer_speaker(points, question, speakers)
        if not points:
            points = points_from_hits(chosen_hits, terms)
            points = prefer_speaker(points, question, speakers)
            if not points:
                return _abstain(intent)
            lead = (
                f"I did not find an explicit decision about that in {scope_label}. "
                "These are the closest lines."
            )
        else:
            noun = "decision" if len(points) == 1 else "decisions"
            lead = (
                f"I found {len(points)} {noun} in {scope_label}. "
                "Each line is quoted from the transcript."
            )
    elif intent == "actions":
        records = filter_records(actions, terms, hit_docs)
        points = [_point_from_record(record) for record in records]
        points = prefer_speaker(points, question, speakers)
        if not points:
            points = points_from_hits(chosen_hits, terms)
            points = prefer_speaker(points, question, speakers)
            if not points:
                return _abstain(intent)
            lead = (
                f"I did not find a tagged action item for that in {scope_label}. "
                "These are the closest lines."
            )
        else:
            noun = "action item" if len(points) == 1 else "action items"
            lead = (
                f"I found {len(points)} {noun} in {scope_label}. "
                "Owners come from the wording of the line (\"I'll\", \"Sam will\", \"action item for\")."
            )
    elif intent == "discussion" and not terms:
        points = [_point_from_record(record) for record in [*decisions, *actions]]
        if not points:
            points = points_from_hits(chosen_hits, terms)
        if not points:
            return _abstain(intent)
        lead = f"Summary of {scope_label}, using decisions and action items that were said out loud."
    else:
        points = points_from_hits(chosen_hits, terms)
        points = prefer_speaker(points, question, speakers)
        if not points:
            return _abstain(intent)
        top = points[0]
        lead = (
            f"Closest remarks in {scope_label}, starting with "
            f"{top['speaker']} at {top['timestamp']}."
        )

    points = points[:6]
    phrased = _phrase_with_ollama(question, points)
    return {
        "answer": phrased or lead,
        "intent": intent,
        "grounded": True,
        "points": points,
        "phrased_by": "ollama" if phrased else "extractive",
    }


def select_hits(hits: list[dict[str, Any]], terms: list[str], limit: int = 6) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for hit in hits:
        similarity = 1.0 - float(hit.get("distance", 1.0))
        lexical = _overlap(hit.get("document", ""), terms)
        if terms and lexical == 0 and similarity < 0.34:
            continue
        if not terms and similarity < 0.2:
            continue
        scored = dict(hit)
        scored["score"] = 0.75 * similarity + 0.25 * (lexical / max(len(terms), 1))
        kept.append(scored)
    kept.sort(key=lambda item: -item["score"])
    return kept[:limit]


def filter_records(
    records: list[dict[str, Any]], terms: list[str], hit_documents: list[str]
) -> list[dict[str, Any]]:
    """Keep extracted lines that share the question's words, or that sit inside a retrieved passage that does."""
    if not terms:
        return list(records)
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for record in records:
        own = _overlap(record.get("text", ""), terms)
        context = 0
        snippet = record.get("text", "").lower()
        for document in hit_documents:
            if snippet and snippet in document.lower() and _overlap(document, terms):
                context = 1
                break
        if own or context:
            scored.append((own * 2 + context, int(record.get("seconds", 0)), record))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [record for _, _, record in scored]


def points_from_hits(hits: list[dict[str, Any]], terms: list[str]) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for hit in hits:
        lines = turn_lines(hit.get("document", ""))
        chosen = [line for line in lines if not terms or _overlap(line["text"], terms)]
        if not chosen:
            chosen = lines[:2]
        for line in chosen:
            key = (line["speaker"], line["timestamp"], line["text"])
            if key in seen:
                continue
            seen.add(key)
            points.append(
                {
                    "speaker": line["speaker"],
                    "timestamp": line["timestamp"],
                    "text": line["text"],
                    "meeting_id": hit.get("meeting_id", ""),
                    "meeting_title": hit.get("meeting_title", ""),
                    "owner": "",
                    "due": "",
                }
            )
            if len(points) >= 6:
                return points
    return points


def prefer_speaker(
    points: list[dict[str, Any]], question: str, speakers: list[str]
) -> list[dict[str, Any]]:
    mentioned = [
        speaker
        for speaker in speakers
        if re.search(rf"\b{re.escape(speaker)}\b", question, re.IGNORECASE)
    ]
    if not mentioned:
        return points
    wanted = {name.lower() for name in mentioned}
    filtered = [
        point
        for point in points
        if point.get("speaker", "").lower() in wanted or point.get("owner", "").lower() in wanted
    ]
    return filtered or points


def turn_lines(document: str) -> list[dict[str, str]]:
    lines = []
    for raw in document.splitlines():
        match = _TURN_LINE.match(raw.strip())
        if match:
            lines.append(
                {
                    "speaker": match.group("speaker").strip(),
                    "timestamp": match.group("ts"),
                    "text": match.group("text").strip(),
                }
            )
    return lines


def _point_from_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "speaker": record.get("speaker", ""),
        "timestamp": record.get("timestamp", ""),
        "text": record.get("text", ""),
        "meeting_id": record.get("meeting_id", ""),
        "meeting_title": record.get("meeting_title", ""),
        "owner": record.get("owner", ""),
        "due": record.get("due", ""),
    }


def _overlap(text: str, terms: list[str]) -> int:
    if not terms:
        return 0
    haystack = text.lower()
    count = 0
    for term in terms:
        stem = _stem(term)
        if term in haystack or (stem != term and stem in haystack):
            count += 1
    return count


def _stem(term: str) -> str:
    for suffix in ("ing", "ed", "es"):
        if len(term) > len(suffix) + 3 and term.endswith(suffix):
            return term[: -len(suffix)]
    return term


def _abstain(intent: str) -> dict[str, Any]:
    return {
        "answer": ABSTAIN,
        "intent": intent,
        "grounded": False,
        "points": [],
        "phrased_by": "extractive",
    }


def _phrase_with_ollama(question: str, points: list[dict[str, Any]]) -> str | None:
    base = OLLAMA_BASE_URL
    if not base or not points:
        return None
    model = OLLAMA_MODEL
    lines = "\n".join(
        f"{point['speaker']} ({point['timestamp']}): {point['text']}" for point in points
    )
    prompt = (
        "You answer questions about a meeting using only the lines below. "
        "Quote or closely paraphrase those lines. Cite the speaker and timestamp. "
        "If the lines do not contain the answer, say you cannot tell from the transcript. "
        "Do not add facts, owners, or dates that are not written in the lines.\n\n"
        f"Lines:\n{lines}\n\nQuestion: {question}\nAnswer:"
    )
    try:
        response = httpx.post(
            f"{base}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=60.0,
        )
        response.raise_for_status()
        text = str(response.json().get("response", "")).strip()
    except Exception as exc:  # network, model missing, bad JSON — fall back
        log.warning("Ollama phrasing skipped: %s", exc)
        return None
    return text or None
