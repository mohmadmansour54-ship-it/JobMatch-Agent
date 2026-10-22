"""Pydantic models.

The tool argument models double as the JSON schemas sent to the LLM, so the
schema the model sees and the validation applied to its output come from one
place and can't drift apart.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.skills import normalize_skills

# ----- tool arguments (filled in by the LLM) --------------------------------


class ExtractSkillsArgs(BaseModel):
    """Find known technical skills mentioned in a piece of text."""

    text: str = Field(description="The text to scan, e.g. a job description or a CV.")


class JobRequirements(BaseModel):
    """Structured requirements of the job posting."""

    title: str = Field(min_length=2, description="Job title.")
    company: str | None = Field(default=None, description="Company name, if stated.")
    must_have_skills: list[str] = Field(
        min_length=1, description="Skills the posting says are required. Short skill names, e.g. 'Python', 'Docker'."
    )
    nice_to_have_skills: list[str] = Field(
        default_factory=list, description="Skills described as an advantage, bonus, or preferred."
    )
    min_years_experience: float | None = Field(
        default=None, ge=0, le=40, description="Minimum years of experience required, or null if not stated."
    )

    @field_validator("must_have_skills", "nice_to_have_skills")
    @classmethod
    def _normalize(cls, skills: list[str]) -> list[str]:
        return normalize_skills(skills)

    @model_validator(mode="after")
    def _no_overlap(self) -> "JobRequirements":
        # A skill listed in both groups is a requirement.
        self.nice_to_have_skills = [s for s in self.nice_to_have_skills if s not in self.must_have_skills]
        return self


class CandidateProfile(BaseModel):
    """Structured summary of the candidate's CV."""

    name: str | None = Field(default=None, description="Candidate name, if stated.")
    skills: list[str] = Field(description="Every technical skill the CV shows, from skills lists and projects.")
    years_experience: float = Field(
        ge=0, le=60, description="Years of professional experience. Students with no jobs = 0."
    )

    @field_validator("skills")
    @classmethod
    def _normalize(cls, skills: list[str]) -> list[str]:
        return normalize_skills(skills)


class MatchArgs(BaseModel):
    """Score the parsed CV against the parsed job requirements. Takes no arguments."""


class ReportArgs(BaseModel):
    """Submit the final assessment. Call this last, after match_cv_to_job."""

    strengths: list[str] = Field(min_length=1, max_length=5, description="Concrete reasons the candidate fits.")
    gaps: list[str] = Field(max_length=5, description="Concrete reasons the candidate may not fit.")
    recommendations: list[str] = Field(
        min_length=1, max_length=5, description="Actionable advice for the candidate to improve their fit or CV."
    )
    summary: str = Field(min_length=10, description="Two or three sentence overall assessment.")


# ----- results ---------------------------------------------------------------


class MatchResult(BaseModel):
    score: int = Field(ge=0, le=100)
    matched_must_have: list[str]
    missing_must_have: list[str]
    matched_nice_to_have: list[str]
    missing_nice_to_have: list[str]
    meets_experience: bool | None


Verdict = Literal["strong match", "good match", "partial match", "weak match"]


class MatchReport(BaseModel):
    job_title: str
    company: str | None
    score: int = Field(ge=0, le=100)
    verdict: Verdict
    matched_skills: list[str]
    missing_must_have: list[str]
    missing_nice_to_have: list[str]
    meets_experience: bool | None
    strengths: list[str]
    gaps: list[str]
    recommendations: list[str]
    summary: str


# ----- API -------------------------------------------------------------------


class MatchRequest(BaseModel):
    job_description: str = Field(min_length=50, max_length=20_000)
    cv_text: str = Field(min_length=50, max_length=20_000)


class MatchResponse(BaseModel):
    report: MatchReport
    steps: list[str] = Field(description="The tools the agent called, in order.")
