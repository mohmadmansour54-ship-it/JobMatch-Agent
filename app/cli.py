"""Command-line demo.

    python -m app.cli examples/job_description.txt examples/cv.txt
"""

import argparse
from pathlib import Path

from openai import OpenAI

from app.agent import JobMatchAgent
from app.config import get_settings
from app.llm import OpenAIChatClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Match a CV against a job description.")
    parser.add_argument("job", type=Path, help="Text file with the job description")
    parser.add_argument("cv", type=Path, help="Text file with the CV")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.openai_api_key:
        raise SystemExit("Set OPENAI_API_KEY (e.g. in a .env file) first.")

    agent = JobMatchAgent(OpenAIChatClient(OpenAI(api_key=settings.openai_api_key), settings.chat_model))
    result = agent.run(args.job.read_text(encoding="utf-8"), args.cv.read_text(encoding="utf-8"))
    r = result.report

    print(f"\n{r.job_title}" + (f" @ {r.company}" if r.company else ""))
    print(f"Score: {r.score}/100  ({r.verdict})\n")
    print("Matched skills:      ", ", ".join(r.matched_skills) or "-")
    print("Missing must-have:   ", ", ".join(r.missing_must_have) or "-")
    print("Missing nice-to-have:", ", ".join(r.missing_nice_to_have) or "-")
    for title, items in [("Strengths", r.strengths), ("Gaps", r.gaps), ("Recommendations", r.recommendations)]:
        print(f"\n{title}:")
        for item in items:
            print(f"  - {item}")
    print(f"\n{r.summary}")
    print(f"\nAgent steps: {' -> '.join(result.steps)}")


if __name__ == "__main__":
    main()
