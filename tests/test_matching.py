import pytest

from app.matching import compute_match, verdict_for
from app.schemas import CandidateProfile, JobRequirements


def job(**overrides) -> JobRequirements:
    data = {
        "title": "Backend Engineer",
        "must_have_skills": ["Python", "Docker"],
        "nice_to_have_skills": ["Redis", "AWS"],
        "min_years_experience": 2,
    }
    return JobRequirements(**{**data, **overrides})


def candidate(skills, years=2.0) -> CandidateProfile:
    return CandidateProfile(skills=skills, years_experience=years)


def test_perfect_match_scores_100():
    result = compute_match(job(), candidate(["python", "docker", "redis", "aws"]))
    assert result.score == 100
    assert result.missing_must_have == []
    assert result.meets_experience is True


def test_score_is_weighted_70_20_10():
    # 1/2 must-have (35) + 1/2 nice-to-have (10) + 1/2 experience (5) = 50
    result = compute_match(job(), candidate(["python", "redis"], years=1))
    assert result.score == 50
    assert result.matched_must_have == ["python"]
    assert result.missing_must_have == ["docker"]
    assert result.missing_nice_to_have == ["aws"]
    assert result.meets_experience is False


def test_aliases_count_as_matches():
    result = compute_match(job(must_have_skills=["PostgreSQL"]), candidate(["Postgres"]))
    assert result.matched_must_have == ["postgresql"]


def test_no_nice_to_have_gives_full_nice_points():
    result = compute_match(job(nice_to_have_skills=[]), candidate(["python", "docker"]))
    assert result.score == 100


def test_unstated_experience_gives_full_points_and_unknown_flag():
    result = compute_match(job(min_years_experience=None), candidate(["python", "docker", "redis", "aws"], years=0))
    assert result.score == 100
    assert result.meets_experience is None


def test_skill_in_both_lists_is_treated_as_must_have():
    j = job(must_have_skills=["Python"], nice_to_have_skills=["python", "Redis"])
    assert j.nice_to_have_skills == ["redis"]


@pytest.mark.parametrize(
    "score, verdict",
    [(100, "strong match"), (80, "strong match"), (79, "good match"), (65, "good match"),
     (64, "partial match"), (45, "partial match"), (44, "weak match"), (0, "weak match")],
)
def test_verdict_thresholds(score, verdict):
    assert verdict_for(score) == verdict
