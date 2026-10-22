"""The agent's tools.

Each tool is a Python method plus a JSON schema generated from its Pydantic
argument model. The model chooses which tool to call and fills in the
arguments; the arguments are validated before anything runs, and validation
errors are sent back to the model so it can correct itself.
"""

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from app.matching import compute_match, verdict_for
from app.schemas import (
    CandidateProfile,
    ExtractSkillsArgs,
    JobRequirements,
    MatchArgs,
    MatchReport,
    MatchResult,
    ReportArgs,
)
from app.skills import extract_skills


class ToolError(Exception):
    """A tool was called in a state where it can't run (e.g. out of order)."""


class Toolbox:
    """Holds the state of one matching run and exposes it as tools."""

    def __init__(self) -> None:
        self.job: JobRequirements | None = None
        self.candidate: CandidateProfile | None = None
        self.match: MatchResult | None = None
        self.report: MatchReport | None = None
        self.calls: list[str] = []

        # name -> (argument model, handler)
        self._tools: dict[str, tuple[type[BaseModel], Callable[[Any], dict]]] = {
            "extract_skills": (ExtractSkillsArgs, self._extract_skills),
            "parse_job_description": (JobRequirements, self._parse_job_description),
            "parse_candidate_cv": (CandidateProfile, self._parse_candidate_cv),
            "match_cv_to_job": (MatchArgs, self._match_cv_to_job),
            "submit_report": (ReportArgs, self._submit_report),
        }

    # ----- schemas for the LLM --------------------------------------------

    def schemas(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": (model.__doc__ or "").strip(),
                    "parameters": model.model_json_schema(),
                },
            }
            for name, (model, _) in self._tools.items()
        ]

    # ----- dispatch --------------------------------------------------------

    def call(self, name: str, arguments: str) -> str:
        """Run a tool and return a JSON string for the model. Never raises."""
        self.calls.append(name)
        if name not in self._tools:
            return json.dumps({"error": f"Unknown tool '{name}'."})
        model, handler = self._tools[name]
        try:
            args = model.model_validate_json(arguments or "{}")
            return json.dumps(handler(args))
        except ValidationError as exc:
            errors = [f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors()]
            return json.dumps({"error": "Invalid arguments. Fix them and call the tool again.", "details": errors})
        except ToolError as exc:
            return json.dumps({"error": str(exc)})

    # ----- tools -----------------------------------------------------------

    def _extract_skills(self, args: ExtractSkillsArgs) -> dict:
        return {"skills": extract_skills(args.text)}

    def _parse_job_description(self, job: JobRequirements) -> dict:
        self.job = job
        self.match = None  # inputs changed, any previous score is stale
        return {"saved": True, "job": job.model_dump()}

    def _parse_candidate_cv(self, candidate: CandidateProfile) -> dict:
        self.candidate = candidate
        self.match = None
        return {"saved": True, "candidate": candidate.model_dump()}

    def _match_cv_to_job(self, _: MatchArgs) -> dict:
        if self.job is None or self.candidate is None:
            raise ToolError("Call parse_job_description and parse_candidate_cv before match_cv_to_job.")
        self.match = compute_match(self.job, self.candidate)
        return self.match.model_dump()

    def _submit_report(self, args: ReportArgs) -> dict:
        if self.match is None or self.job is None:
            raise ToolError("Call match_cv_to_job before submit_report.")
        # Score, verdict and skill lists come from code, not from the model,
        # so the report can't contradict the computed match.
        self.report = MatchReport(
            job_title=self.job.title,
            company=self.job.company,
            score=self.match.score,
            verdict=verdict_for(self.match.score),
            matched_skills=self.match.matched_must_have + self.match.matched_nice_to_have,
            missing_must_have=self.match.missing_must_have,
            missing_nice_to_have=self.match.missing_nice_to_have,
            meets_experience=self.match.meets_experience,
            strengths=args.strengths,
            gaps=args.gaps,
            recommendations=args.recommendations,
            summary=args.summary,
        )
        return {"submitted": True}
