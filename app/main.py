"""FastAPI entry point."""

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from openai import OpenAI, OpenAIError

from app.agent import AgentError, JobMatchAgent
from app.config import get_settings
from app.llm import OpenAIChatClient
from app.schemas import MatchRequest, MatchResponse

app = FastAPI(
    title="JobMatch Agent",
    description="An LLM agent that uses tool calling to compare a CV against a job description.",
    version="1.0.0",
)


@lru_cache
def get_agent() -> JobMatchAgent:
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not set")
    llm = OpenAIChatClient(OpenAI(api_key=settings.openai_api_key), settings.chat_model)
    return JobMatchAgent(llm, max_steps=settings.max_steps)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/match", response_model=MatchResponse)
def match(request: MatchRequest, agent: JobMatchAgent = Depends(get_agent)):
    try:
        return agent.run(request.job_description, request.cv_text)
    except AgentError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except OpenAIError as exc:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc
