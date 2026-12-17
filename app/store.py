"""Chroma collection of transcript passages, embedded locally with ONNX MiniLM."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.chunking import chunk_turns, render_chunk
from app.config import COLLECTION_NAME
from app.parser import Turn
from app.signals import is_action, is_decision

log = logging.getLogger("quorum.store")


def _prepare_embedding(model_dir: Path) -> ONNXMiniLM_L6_V2:
    """Point the ONNX loader at a persistent folder, reusing the user cache when it is already there."""
    target = model_dir / "all-MiniLM-L6-v2"
    home = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
    if (home / "onnx" / "model.onnx").exists() and not (target / "onnx" / "model.onnx").exists():
        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = home
    else:
        target.mkdir(parents=True, exist_ok=True)
        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = target
    return ONNXMiniLM_L6_V2()


class MeetingStore:
    def __init__(self, persist_dir: Path, model_dir: Path) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._embed = _prepare_embedding(model_dir)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._embed,
            metadata={"hnsw:space": "cosine"},
        )

    def replace_meeting(
        self,
        meeting_id: str,
        title: str,
        turns: list[Turn],
    ) -> int:
        self.delete_meeting(meeting_id)
        chunks = chunk_turns(turns)
        if not chunks:
            return 0
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for index, group in enumerate(chunks):
            speakers: list[str] = []
            decisions = 0
            actions = 0
            for turn in group:
                if turn.speaker not in speakers:
                    speakers.append(turn.speaker)
                decisions += int(is_decision(turn.text))
                actions += int(is_action(turn.text))
            ids.append(f"{meeting_id}:{index:04d}")
            documents.append(render_chunk(group))
            metadatas.append(
                {
                    "meeting_id": meeting_id,
                    "meeting_title": title,
                    "speakers": ", ".join(speakers),
                    "start_ts": group[0].timestamp,
                    "end_ts": group[-1].timestamp,
                    "start_seconds": int(group[0].seconds),
                    "decision_hits": decisions,
                    "action_hits": actions,
                }
            )
        self._collection.add(ids=ids, documents=documents, metadatas=metadatas)
        log.info("Indexed %s chunks for %s", len(ids), meeting_id)
        return len(ids)

    def count(self) -> int:
        return self._collection.count()

    def delete_meeting(self, meeting_id: str) -> None:
        existing = self._collection.get(where={"meeting_id": meeting_id}, include=["metadatas"])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)

    def search(self, question: str, meeting_id: str | None, limit: int = 8) -> list[dict[str, Any]]:
        total = self._collection.count()
        if total == 0 or not question.strip():
            return []
        where = {"meeting_id": meeting_id} if meeting_id else None
        available = total
        if where is not None:
            found = self._collection.get(where=where, include=["metadatas"])
            available = len(found.get("ids") or [])
        if available == 0:
            return []
        result = self._collection.query(
            query_texts=[question],
            n_results=min(limit, available),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits: list[dict[str, Any]] = []
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        ids = (result.get("ids") or [[]])[0]
        for doc, meta, distance, chunk_id in zip(documents, metadatas, distances, ids):
            meta = meta or {}
            hits.append(
                {
                    "id": chunk_id,
                    "document": doc,
                    "distance": float(distance),
                    "vector_distance": float(distance),
                    "meeting_id": meta.get("meeting_id", ""),
                    "meeting_title": meta.get("meeting_title", ""),
                    "timestamp": meta.get("start_ts", ""),
                    "speaker": (meta.get("speakers") or "").split(",")[0].strip(),
                }
            )
        return hits

    def keyword_hits(
        self, terms: list[str], meeting_id: str | None, limit: int = 8
    ) -> list[dict[str, Any]]:
        """Exact-word backup for names and product terms the embedding ranks poorly."""
        if not terms:
            return []
        where = {"meeting_id": meeting_id} if meeting_id else None
        fetched = self._collection.get(
            where=where,
            include=["documents", "metadatas"],
            limit=500,
        )
        hits: list[dict[str, Any]] = []
        for chunk_id, doc, meta in zip(
            fetched.get("ids") or [],
            fetched.get("documents") or [],
            fetched.get("metadatas") or [],
        ):
            haystack = (doc or "").lower()
            overlap = sum(1 for term in terms if term in haystack)
            if overlap == 0:
                continue
            meta = meta or {}
            # Distance is cosine distance. A lexical hit is treated as a fairly close match
            # so it survives the analyst threshold, without outranking a strong embedding hit.
            hits.append(
                {
                    "id": chunk_id,
                    "document": doc,
                    "distance": max(0.2, 0.55 - 0.08 * overlap),
                    "vector_distance": 1.0,
                    "meeting_id": meta.get("meeting_id", ""),
                    "meeting_title": meta.get("meeting_title", ""),
                    "timestamp": meta.get("start_ts", ""),
                    "speaker": (meta.get("speakers") or "").split(",")[0].strip(),
                    "lexical": overlap,
                }
            )
        hits.sort(key=lambda item: -item["lexical"])
        return hits[:limit]
