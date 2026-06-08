"""FastAPI application exposing POST /answer."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .corpus import DATA_PATH, load_documents  # re-exported for callers/tests
from .models import AnswerRequest, AnswerResponse, Citation
from .qa import QAEngine

__all__ = ["app", "answer", "load_documents", "DATA_PATH"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the index once at startup rather than per request.
    app.state.engine = QAEngine(load_documents())
    yield


app = FastAPI(title="Document Q&A Service", version="1.0.0", lifespan=lifespan)


@app.post("/answer", response_model=AnswerResponse)
def answer(request: AnswerRequest) -> AnswerResponse:
    result = app.state.engine.answer(request.question)
    return AnswerResponse(
        answer=result.answer,
        citations=[
            Citation(doc_id=c.doc_id, title=c.title, snippet=c.snippet)
            for c in result.citations
        ],
        confidence=result.confidence,
        fallback=result.fallback,
    )
