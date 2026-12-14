from __future__ import annotations

from pydantic import BaseModel, Field

from app.config import MAX_TRANSCRIPT_CHARS


class MeetingTextIn(BaseModel):
    title: str = Field(default="", max_length=200)
    text: str = Field(min_length=1, max_length=MAX_TRANSCRIPT_CHARS)


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    meeting_id: str | None = None


class PointOut(BaseModel):
    speaker: str
    timestamp: str
    text: str
    meeting_id: str = ""
    meeting_title: str = ""
    owner: str = ""
    due: str = ""
    kind: str = ""


class AskOut(BaseModel):
    answer: str
    intent: str
    grounded: bool
    points: list[PointOut]
    phrased_by: str
    meeting_id: str | None = None
