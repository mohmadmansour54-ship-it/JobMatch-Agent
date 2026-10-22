"""The tool-calling agent loop."""

from app.llm import ChatClient
from app.schemas import MatchResponse
from app.tools import Toolbox

SYSTEM_PROMPT = """You are JobMatch, an assistant that assesses how well a candidate's CV fits a job posting.

Work through these steps using the tools:
1. Optionally call extract_skills on the job description and on the CV to see which known skills are mentioned.
2. Call parse_job_description with the job's title, required (must-have) skills, nice-to-have skills, and minimum years of experience.
   Treat words like "advantage", "bonus", "preferred", "nice to have" as nice-to-have.
3. Call parse_candidate_cv with every technical skill the CV demonstrates (skills sections AND projects) and the years of professional experience.
4. Call match_cv_to_job to compute the score. Never invent a score yourself.
5. Call submit_report with strengths, gaps, and recommendations based on the match result and the texts.

Rules:
- Use short, standard skill names (e.g. "Python", "PostgreSQL", "Docker").
- Only list skills that are actually stated or clearly demonstrated. Do not guess.
- If a tool returns an error, read it, fix the arguments, and call the tool again.
"""

NUDGE = "Continue with the next step. When the match is computed, call submit_report."


class AgentError(RuntimeError):
    """The agent did not produce a report within the step limit."""


class JobMatchAgent:
    def __init__(self, llm: ChatClient, max_steps: int = 10):
        self.llm = llm
        self.max_steps = max_steps

    def run(self, job_description: str, cv_text: str) -> MatchResponse:
        toolbox = Toolbox()
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"<job_description>\n{job_description}\n</job_description>\n\n<cv>\n{cv_text}\n</cv>",
            },
        ]

        for _ in range(self.max_steps):
            turn = self.llm.chat(messages, toolbox.schemas())
            messages.append(turn.to_message())

            if not turn.tool_calls:
                # The model answered in plain text instead of using a tool.
                messages.append({"role": "user", "content": NUDGE})
                continue

            for call in turn.tool_calls:
                result = toolbox.call(call.name, call.arguments)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

            if toolbox.report is not None:
                return MatchResponse(report=toolbox.report, steps=toolbox.calls)

        raise AgentError(f"No report after {self.max_steps} steps. Tools called: {toolbox.calls}")
