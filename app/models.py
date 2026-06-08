"""API request and response schemas (the public contract)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question.")

    @field_validator("question")
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class Citation(BaseModel):
    doc_id: str
    title: str
    snippet: str


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float = Field(..., ge=0.0, le=1.0)
    fallback: bool
