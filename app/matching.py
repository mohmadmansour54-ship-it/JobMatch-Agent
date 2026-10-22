"""Deterministic CV-to-job scoring.

The LLM extracts structure from messy text; this module does the arithmetic.
Keeping the score in plain code makes it reproducible (same inputs, same
score), explainable (every point traces to a rule below), and unit-testable.
"""

from app.schemas import CandidateProfile, JobRequirements, MatchResult, Verdict

MUST_HAVE_WEIGHT = 70
NICE_TO_HAVE_WEIGHT = 20
EXPERIENCE_WEIGHT = 10


def compute_match(job: JobRequirements, candidate: CandidateProfile) -> MatchResult:
    skills = set(candidate.skills)

    matched_must = [s for s in job.must_have_skills if s in skills]
    missing_must = [s for s in job.must_have_skills if s not in skills]
    matched_nice = [s for s in job.nice_to_have_skills if s in skills]
    missing_nice = [s for s in job.nice_to_have_skills if s not in skills]

    must_score = MUST_HAVE_WEIGHT * len(matched_must) / len(job.must_have_skills)
    nice_score = (
        NICE_TO_HAVE_WEIGHT * len(matched_nice) / len(job.nice_to_have_skills)
        if job.nice_to_have_skills
        else NICE_TO_HAVE_WEIGHT  # nothing optional was asked for
    )

    if job.min_years_experience is None or job.min_years_experience == 0:
        meets_experience = None if job.min_years_experience is None else True
        experience_score = EXPERIENCE_WEIGHT
    else:
        meets_experience = candidate.years_experience >= job.min_years_experience
        # Partial credit: 1 of 2 required years earns half the points.
        experience_score = EXPERIENCE_WEIGHT * min(1.0, candidate.years_experience / job.min_years_experience)

    return MatchResult(
        score=round(must_score + nice_score + experience_score),
        matched_must_have=matched_must,
        missing_must_have=missing_must,
        matched_nice_to_have=matched_nice,
        missing_nice_to_have=missing_nice,
        meets_experience=meets_experience,
    )


def verdict_for(score: int) -> Verdict:
    if score >= 80:
        return "strong match"
    if score >= 65:
        return "good match"
    if score >= 45:
        return "partial match"
    return "weak match"
