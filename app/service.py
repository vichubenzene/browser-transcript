"""Ingest transcripts, keep the meeting catalogue, and answer questions."""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.analyst import answer_question, classify_intent, content_terms
from app.config import SAMPLES_DIR
from app.llm import ChatModel, OllamaClient
from app.parser import Transcript, TranscriptFormatError, parse_transcript
from app.signals import extract_items
from app.store import MeetingStore

log = logging.getLogger("quorum.service")

_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:48].strip("-")
    if len(slug) < 3:
        slug = f"meeting-{slug}" if slug else "meeting"
    return slug


class MeetingService:
    def __init__(self, data_dir: Path, llm: ChatModel | None = None) -> None:
        self.data_dir = data_dir
        self.llm = llm or OllamaClient()
        self.transcript_dir = data_dir / "transcripts"
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        self.catalogue_path = data_dir / "meetings.json"
        self.store = MeetingStore(data_dir / "chroma", data_dir / "models")
        self._lock = threading.Lock()
        self._ingest_lock = threading.Lock()
        self.stats = {
            "asks": 0,
            "abstains": 0,
            "ingests": 0,
            "transcriptions": 0,
        }
        if not self.catalogue_path.exists():
            self._write_catalogue({})

    def seed_samples(self) -> list[str]:
        if not SAMPLES_DIR.exists():
            return []
        added: list[str] = []
        for path in sorted(SAMPLES_DIR.glob("*.txt")):
            meeting_id = slugify(path.stem)
            if meeting_id in self._read_catalogue():
                continue
            text = path.read_text(encoding="utf-8")
            record = self.ingest_text(text, title="", source_name=path.name, meeting_id=meeting_id)
            added.append(record["id"])
        if added:
            log.info("Seeded sample meetings: %s", ", ".join(added))
        return added

    def list_meetings(self) -> list[dict[str, Any]]:
        meetings = list(self._read_catalogue().values())
        meetings.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return [_public(item) for item in meetings]

    def get_meeting(self, meeting_id: str) -> dict[str, Any] | None:
        record = self._read_catalogue().get(meeting_id)
        if record is None:
            return None
        public = _public(record)
        transcript_path = self.transcript_dir / f"{meeting_id}.txt"
        public["transcript"] = (
            transcript_path.read_text(encoding="utf-8") if transcript_path.exists() else ""
        )
        return public

    def delete_meeting(self, meeting_id: str) -> bool:
        self._check_id(meeting_id)
        with self._lock:
            catalogue = self._read_catalogue()
            if meeting_id not in catalogue:
                return False
            del catalogue[meeting_id]
            self._write_catalogue(catalogue)
        self.store.delete_meeting(meeting_id)
        transcript_path = self.transcript_dir / f"{meeting_id}.txt"
        if transcript_path.exists():
            transcript_path.unlink()
        return True

    def ingest_text(
        self,
        text: str,
        *,
        title: str = "",
        source_name: str = "",
        meeting_id: str | None = None,
    ) -> dict[str, Any]:
        fallback = title.strip() or (Path(source_name).stem.replace("-", " ").replace("_", " ") if source_name else "")
        try:
            parsed = parse_transcript(text, fallback_title=fallback or None)
        except TranscriptFormatError:
            raise
        meeting_title = (title or parsed.title or fallback or "Untitled meeting").strip()
        with self._ingest_lock:
            # Held until the catalogue write so two uploads with one title cannot pick the same id.
            chosen_id = meeting_id or self._free_id(slugify(meeting_title))
            self._check_id(chosen_id)
            return self._index(text, parsed, chosen_id, meeting_title, source_name)

    def _free_id(self, base: str) -> str:
        taken = self._read_catalogue()
        if base not in taken:
            return base
        number = 2
        while f"{base}-{number}" in taken:
            number += 1
        return f"{base}-{number}"

    def _index(
        self,
        text: str,
        parsed: Transcript,
        chosen_id: str,
        meeting_title: str,
        source_name: str,
    ) -> dict[str, Any]:
        decisions, actions = extract_items(
            parsed.turns, meeting_id=chosen_id, meeting_title=meeting_title
        )
        chunk_count = self.store.replace_meeting(chosen_id, meeting_title, parsed.turns)
        speakers: list[str] = []
        for turn in parsed.turns:
            if turn.speaker not in speakers:
                speakers.append(turn.speaker)
        record = {
            "id": chosen_id,
            "title": meeting_title,
            "date": parsed.date or "",
            "source_name": source_name,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "turn_count": len(parsed.turns),
            "chunk_count": chunk_count,
            "speakers": speakers,
            "timed": parsed.timed,
            "decisions": decisions,
            "actions": actions,
        }
        transcript_path = self.transcript_dir / f"{chosen_id}.txt"
        transcript_path.write_text(text.lstrip("\ufeff"), encoding="utf-8")
        with self._lock:
            catalogue = self._read_catalogue()
            catalogue[chosen_id] = record
            self._write_catalogue(catalogue)
            self.stats["ingests"] += 1
        log.info(
            "Ingested %s turns=%s decisions=%s actions=%s timed=%s",
            chosen_id,
            len(parsed.turns),
            len(decisions),
            len(actions),
            parsed.timed,
        )
        return _public(record)

    def ask(self, question: str, meeting_id: str | None) -> dict[str, Any]:
        question = question.strip()
        found = self.retrieve(question, meeting_id)
        result = answer_question(
            question,
            decisions=found["decisions"],
            actions=found["actions"],
            hits=found["hits"],
            scope_label=found["scope_label"],
            llm=self.llm,
            people=found["people"],
        )
        result["meeting_id"] = meeting_id
        with self._lock:
            self.stats["asks"] += 1
            if not result["grounded"]:
                self.stats["abstains"] += 1
        log.info(
            "Ask intent=%s grounded=%s points=%s meeting=%s chars=%s",
            result["intent"],
            result["grounded"],
            len(result["points"]),
            meeting_id or "*",
            len(question),
        )
        return result

    def retrieve(self, question: str, meeting_id: str | None) -> dict[str, Any]:
        """Everything the analyst gets for a question: tagged lines, both search passes and the scope."""
        if meeting_id:
            self._check_id(meeting_id)
            if meeting_id not in self._read_catalogue():
                raise KeyError(meeting_id)
        catalogue = self._read_catalogue()
        scoped = (
            [catalogue[meeting_id]]
            if meeting_id
            else list(catalogue.values())
        )
        decisions: list[dict] = []
        actions: list[dict] = []
        people: set[str] = set()
        for record in scoped:
            decisions.extend(record.get("decisions") or [])
            actions.extend(record.get("actions") or [])
            people.update(record.get("speakers") or [])
            people.update(item.get("owner", "") for item in record.get("actions") or [])
        if meeting_id and scoped:
            scope_label = scoped[0]["title"]
        elif scoped:
            scope_label = "all indexed meetings"
        else:
            scope_label = "the library"
        intent = classify_intent(question)
        terms = content_terms(question, intent)
        vector_hits = self.store.search(question, meeting_id)
        lexical_hits = self.store.keyword_hits(terms, meeting_id)
        return {
            "decisions": decisions,
            "actions": actions,
            "people": people,
            "scope_label": scope_label,
            "intent": intent,
            "terms": terms,
            "vector_hits": vector_hits,
            "lexical_hits": lexical_hits,
            "hits": _merge_hits(vector_hits, lexical_hits),
        }

    def note_transcription(self) -> None:
        with self._lock:
            self.stats["transcriptions"] += 1

    def storage_status(self) -> dict[str, Any]:
        probe = self.data_dir / ".ready-probe"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            chunks = self.store.count()
        except Exception as exc:  # any storage failure means not ready
            return {"writable": False, "error": str(exc)}
        return {"writable": True, "chunks": chunks}

    def _read_catalogue(self) -> dict[str, Any]:
        if not self.catalogue_path.exists():
            return {}
        try:
            data = json.loads(self.catalogue_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log.warning("Catalogue was unreadable, starting fresh")
            return {}
        if not isinstance(data, dict):
            return {}
        return data

    def _write_catalogue(self, data: dict[str, Any]) -> None:
        payload = json.dumps(data, indent=2)
        temporary = self.catalogue_path.with_suffix(".json.tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(self.catalogue_path)

    @staticmethod
    def _check_id(meeting_id: str) -> None:
        if not _ID.match(meeting_id):
            raise ValueError("Meeting id must be a short lowercase slug.")


def _merge_hits(vector_hits: list[dict], lexical_hits: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}
    for hit in vector_hits:
        merged[hit["id"]] = hit
    for hit in lexical_hits:
        current = merged.get(hit["id"])
        if current is None:
            merged[hit["id"]] = hit
        elif hit["distance"] < current["distance"]:
            merged[hit["id"]] = {**hit, "vector_distance": current["vector_distance"]}
    return list(merged.values())


def _public(record: dict[str, Any]) -> dict[str, Any]:
    """Drop nothing sensitive — there are no secrets — but keep the wire shape stable."""
    hidden = {"transcript"}
    return {key: value for key, value in record.items() if key not in hidden}
