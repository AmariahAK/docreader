"""End-to-end tests for POST /answer, including answerable and fallback cases."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app, load_documents


@pytest.fixture(scope="module")
def client():
    # The context manager runs the lifespan handler, building the index.
    with TestClient(app) as test_client:
        yield test_client


def ask(client, question: str):
    return client.post("/answer", json={"question": question})


def test_answerable_refund_timeline(client):
    response = ask(client, "How long do refunds take?")
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is False
    assert 0.0 <= body["confidence"] <= 1.0
    assert any(c["doc_id"] == "doc_1" for c in body["citations"])
    assert "5 business days" in body["answer"]


def test_unanswerable_sso_falls_back(client):
    response = ask(client, "Do you support SSO?")
    assert response.status_code == 200
    body = response.json()
    assert body["fallback"] is True
    assert body["citations"] == []
    assert body["confidence"] < 0.4
    assert body["answer"] == "I could not find enough evidence in the provided documents."


def test_pro_plan_team_members(client):
    body = ask(client, "How many team members are included in Pro?").json()
    assert body["fallback"] is False
    assert any(c["doc_id"] == "doc_5" for c in body["citations"])
    assert "20" in body["answer"]


def test_password_reset_invalidates_sessions(client):
    body = ask(client, "What happens after a password reset?").json()
    assert body["fallback"] is False
    assert any(c["doc_id"] == "doc_2" for c in body["citations"])
    assert "session" in body["answer"].lower()


def test_citations_are_bounded_and_grounded(client):
    body = ask(client, "How long do refunds take?").json()
    assert 1 <= len(body["citations"]) <= 3
    # Every snippet is verbatim text from its source document (extractive).
    contents = {doc["id"]: doc["content"] for doc in load_documents()}
    for citation in body["citations"]:
        assert citation["snippet"] in contents[citation["doc_id"]]


def test_blank_question_is_rejected(client):
    assert ask(client, "   ").status_code == 422
    assert client.post("/answer", json={}).status_code == 422
