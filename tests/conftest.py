import json

import pytest

from app.llm import AssistantTurn, ToolCall

JOB = {
    "title": "Junior AI Engineer",
    "company": "Acme AI",
    "must_have_skills": ["Python", "FastAPI", "Docker", "RAG"],
    "nice_to_have_skills": ["Kubernetes", "Postgres"],
    "min_years_experience": 1,
}

CANDIDATE = {
    "name": "Test Candidate",
    "skills": ["python", "FastAPI", "Retrieval-Augmented Generation", "PostgreSQL", "Java"],
    "years_experience": 0,
}

REPORT = {
    "strengths": ["Built a RAG API with FastAPI"],
    "gaps": ["No Docker experience shown"],
    "recommendations": ["Containerise a project with Docker"],
    "summary": "Solid AI foundations; missing Docker and professional experience.",
}


def call(name: str, args: dict | str, call_id: str | None = None) -> ToolCall:
    arguments = args if isinstance(args, str) else json.dumps(args)
    return ToolCall(id=call_id or f"call_{name}", name=name, arguments=arguments)


class ScriptedLLM:
    """Plays back a fixed list of assistant turns and records what it was sent."""

    def __init__(self, turns: list[AssistantTurn]):
        self.turns = list(turns)
        self.received: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> AssistantTurn:
        self.received.append([dict(m) for m in messages])
        if not self.turns:
            return AssistantTurn(content="I'm done.")
        return self.turns.pop(0)


def happy_path_turns() -> list[AssistantTurn]:
    return [
        AssistantTurn(content=None, tool_calls=[call("extract_skills", {"text": "Python, Docker and RAG"})]),
        AssistantTurn(
            content=None,
            tool_calls=[call("parse_job_description", JOB), call("parse_candidate_cv", CANDIDATE)],
        ),
        AssistantTurn(content=None, tool_calls=[call("match_cv_to_job", {})]),
        AssistantTurn(content=None, tool_calls=[call("submit_report", REPORT)]),
    ]


@pytest.fixture
def scripted_llm() -> ScriptedLLM:
    return ScriptedLLM(happy_path_turns())
