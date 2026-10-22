from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.agent import JobMatchAgent
from app.llm import AssistantTurn, OpenAIChatClient
from app.main import app, get_agent
from tests.conftest import ScriptedLLM

JOB_TEXT = "Junior AI Engineer at Acme AI. Requirements: Python, FastAPI, Docker, RAG. Kubernetes is an advantage."
CV_TEXT = "Software engineering student. Built a RAG API in Python with FastAPI and PostgreSQL."


@pytest.fixture
def client(scripted_llm):
    app.dependency_overrides[get_agent] = lambda: JobMatchAgent(scripted_llm)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_match_endpoint_returns_report(client):
    response = client.post("/match", json={"job_description": JOB_TEXT, "cv_text": CV_TEXT})
    assert response.status_code == 200
    body = response.json()
    assert body["report"]["verdict"] in {"strong match", "good match", "partial match", "weak match"}
    assert body["steps"][-1] == "submit_report"


def test_too_short_input_is_rejected(client):
    assert client.post("/match", json={"job_description": "short", "cv_text": CV_TEXT}).status_code == 422


def test_agent_failure_returns_502():
    stuck = ScriptedLLM([AssistantTurn(content="hmm")] * 20)
    app.dependency_overrides[get_agent] = lambda: JobMatchAgent(stuck, max_steps=2)
    try:
        response = TestClient(app).post("/match", json={"job_description": JOB_TEXT, "cv_text": CV_TEXT})
        assert response.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_openai_client_converts_tool_calls():
    tool_call = SimpleNamespace(id="c1", function=SimpleNamespace(name="match_cv_to_job", arguments="{}"))
    sdk = MagicMock()
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))]
    )
    turn = OpenAIChatClient(sdk, "gpt-4o-mini").chat([{"role": "user", "content": "hi"}], tools=[])

    assert turn.tool_calls[0].name == "match_cv_to_job"
    assert turn.to_message()["tool_calls"][0]["function"] == {"name": "match_cv_to_job", "arguments": "{}"}
    assert sdk.chat.completions.create.call_args.kwargs["tool_choice"] == "auto"
