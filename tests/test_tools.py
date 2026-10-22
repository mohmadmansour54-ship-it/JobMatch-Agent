import json

from app.tools import Toolbox
from tests.conftest import CANDIDATE, JOB, REPORT


def run(toolbox: Toolbox, name: str, args) -> dict:
    return json.loads(toolbox.call(name, json.dumps(args) if isinstance(args, dict) else args))


def test_schemas_are_valid_openai_function_definitions():
    schemas = Toolbox().schemas()
    names = [s["function"]["name"] for s in schemas]
    assert names == ["extract_skills", "parse_job_description", "parse_candidate_cv", "match_cv_to_job", "submit_report"]
    for schema in schemas:
        assert schema["type"] == "function"
        assert schema["function"]["description"]
        assert schema["function"]["parameters"]["type"] == "object"


def test_parse_job_description_normalises_skills():
    toolbox = Toolbox()
    result = run(toolbox, "parse_job_description", JOB)
    assert result["job"]["must_have_skills"] == ["python", "fastapi", "docker", "rag"]
    assert result["job"]["nice_to_have_skills"] == ["kubernetes", "postgresql"]


def test_full_sequence_builds_report_from_computed_match():
    toolbox = Toolbox()
    run(toolbox, "parse_job_description", JOB)
    run(toolbox, "parse_candidate_cv", CANDIDATE)
    match = run(toolbox, "match_cv_to_job", {})
    assert run(toolbox, "submit_report", REPORT) == {"submitted": True}

    report = toolbox.report
    assert report.score == match["score"]
    assert report.missing_must_have == ["docker"]
    assert "postgresql" in report.matched_skills
    assert report.job_title == "Junior AI Engineer"


def test_invalid_arguments_return_error_instead_of_raising():
    toolbox = Toolbox()
    result = run(toolbox, "parse_job_description", {"title": "Engineer", "must_have_skills": []})
    assert "error" in result
    assert any("must_have_skills" in d for d in result["details"])
    assert toolbox.job is None


def test_malformed_json_returns_error():
    result = run(Toolbox(), "parse_candidate_cv", "{not json")
    assert "error" in result


def test_match_before_parsing_is_rejected():
    result = run(Toolbox(), "match_cv_to_job", {})
    assert "parse_job_description" in result["error"]


def test_report_before_match_is_rejected():
    toolbox = Toolbox()
    run(toolbox, "parse_job_description", JOB)
    run(toolbox, "parse_candidate_cv", CANDIDATE)
    assert "match_cv_to_job" in run(toolbox, "submit_report", REPORT)["error"]
    assert toolbox.report is None


def test_reparsing_invalidates_previous_match():
    toolbox = Toolbox()
    run(toolbox, "parse_job_description", JOB)
    run(toolbox, "parse_candidate_cv", CANDIDATE)
    run(toolbox, "match_cv_to_job", {})
    run(toolbox, "parse_candidate_cv", {**CANDIDATE, "skills": ["Docker"]})
    assert "error" in run(toolbox, "submit_report", REPORT)


def test_unknown_tool():
    assert "Unknown tool" in run(Toolbox(), "delete_everything", {})["error"]


def test_extract_skills_tool():
    assert run(Toolbox(), "extract_skills", {"text": "Python and Docker"}) == {"skills": ["docker", "python"]}
