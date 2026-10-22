import json

import pytest

from app.agent import NUDGE, AgentError, JobMatchAgent
from app.llm import AssistantTurn
from tests.conftest import CANDIDATE, JOB, REPORT, ScriptedLLM, call, happy_path_turns


def test_happy_path_returns_report_and_steps(scripted_llm):
    result = JobMatchAgent(scripted_llm).run("job text", "cv text")

    assert result.steps == [
        "extract_skills", "parse_job_description", "parse_candidate_cv", "match_cv_to_job", "submit_report"
    ]
    assert result.report.job_title == "Junior AI Engineer"
    assert result.report.missing_must_have == ["docker"]
    assert result.report.strengths == REPORT["strengths"]


def test_inputs_are_sent_to_the_model(scripted_llm):
    JobMatchAgent(scripted_llm).run("We need a Python dev", "I know Python")
    first_user_message = scripted_llm.received[0][1]["content"]
    assert "We need a Python dev" in first_user_message
    assert "I know Python" in first_user_message


def test_tool_results_are_returned_to_the_model_with_matching_ids(scripted_llm):
    JobMatchAgent(scripted_llm).run("job", "cv")
    second_request = scripted_llm.received[1]
    assistant, tool_result = second_request[-2], second_request[-1]
    assert assistant["tool_calls"][0]["id"] == tool_result["tool_call_id"]
    assert json.loads(tool_result["content"]) == {"skills": ["docker", "python", "rag"]}


def test_agent_recovers_from_invalid_tool_arguments():
    turns = [
        # First attempt is missing the required skills list...
        AssistantTurn(content=None, tool_calls=[call("parse_job_description", {"title": "Junior AI Engineer"}, "bad")]),
        # ...the model sees the validation error and retries correctly.
        *happy_path_turns()[1:],
    ]
    llm = ScriptedLLM(turns)
    result = JobMatchAgent(llm).run("job", "cv")

    error = json.loads(llm.received[1][-1]["content"])
    assert "must_have_skills" in " ".join(error["details"])
    assert result.report.score > 0


def test_plain_text_reply_gets_a_nudge():
    llm = ScriptedLLM([AssistantTurn(content="Let me think about this."), *happy_path_turns()])
    JobMatchAgent(llm).run("job", "cv")
    assert llm.received[1][-1] == {"role": "user", "content": NUDGE}


def test_step_limit_stops_a_looping_model():
    looping = [AssistantTurn(content=None, tool_calls=[call("extract_skills", {"text": "Python"})])] * 20
    with pytest.raises(AgentError, match="No report after 3 steps"):
        JobMatchAgent(ScriptedLLM(looping), max_steps=3).run("job", "cv")


def test_score_comes_from_code_not_from_the_model():
    # Even if the model writes glowing text, the score is whatever compute_match says.
    turns = [
        AssistantTurn(content=None, tool_calls=[call("parse_job_description", JOB)]),
        AssistantTurn(content=None, tool_calls=[call("parse_candidate_cv", {**CANDIDATE, "skills": []})]),
        AssistantTurn(content=None, tool_calls=[call("match_cv_to_job", {})]),
        AssistantTurn(content=None, tool_calls=[call("submit_report", {**REPORT, "summary": "Perfect candidate, 100/100!"})]),
    ]
    result = JobMatchAgent(ScriptedLLM(turns)).run("job", "cv")
    # No skills and 0 of 1 required years: 0 must-have + 0 nice-to-have + 0 experience.
    assert result.report.score == 0
    assert result.report.verdict == "weak match"
