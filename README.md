<div align="center">

# 🎯 JobMatch Agent

**An LLM agent that reads a job description and a CV, then uses tool calling to produce an explainable match report.**

[![tests](https://github.com/mohmadmansour54-ship-it/JobMatch-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/mohmadmansour54-ship-it/JobMatch-Agent/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-function%20calling-412991?logo=openai&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

Job descriptions and CVs are messy, unstructured text. JobMatch Agent gives an LLM a set of **tools** and lets it work through the problem step by step: extract skills, turn the job posting and the CV into structured data, compute a match score, and write a report with strengths, gaps, and concrete recommendations.

The key design idea: **the LLM handles language, the code handles arithmetic.** The model decides *what* the requirements are; a deterministic function decides *the score*. That makes results reproducible, explainable, and testable.

## ✨ Features

- **Tool-calling agent loop** built directly on the OpenAI Chat Completions API (no framework), so every step is visible
- **5 tools**: `extract_skills`, `parse_job_description`, `parse_candidate_cv`, `match_cv_to_job`, `submit_report`
- **Pydantic-validated structured outputs**: tool schemas are generated from the same models that validate the arguments
- **Self-correction**: invalid arguments are returned to the model as errors, and it retries
- **Skill normalisation**: "Postgres" = "PostgreSQL", "K8s" = "Kubernetes", "JS" = "JavaScript", and so on
- **Deterministic, weighted scoring**: 70% must-have skills, 20% nice-to-have, 10% experience
- **Guardrails**: tool ordering enforced, step limit, score can't be overridden by the model
- **REST API + CLI**, Docker-ready, **49 offline tests** with a scripted fake LLM

## 🏗️ How the agent works

```mermaid
sequenceDiagram
    autonumber
    participant U as Client
    participant A as Agent loop
    participant L as LLM (OpenAI)
    participant T as Tools (Python)

    U->>A: POST /match {job_description, cv_text}
    A->>L: system prompt + texts + tool schemas
    L-->>A: call extract_skills(text)
    A->>T: run tool
    T-->>A: ["python", "rag", ...]
    A->>L: tool result
    L-->>A: call parse_job_description({...}) + parse_candidate_cv({...})
    A->>T: validate with Pydantic, normalise skills, store
    T-->>A: saved (or validation error → model retries)
    A->>L: tool results
    L-->>A: call match_cv_to_job()
    A->>T: deterministic weighted score
    T-->>A: {score: 84, missing: [...]}
    A->>L: tool result
    L-->>A: call submit_report(strengths, gaps, recommendations, summary)
    A->>T: build report (score & skill lists from code)
    A-->>U: MatchReport + list of steps taken
```

## 🧠 Engineering decisions

| Decision | Why |
| --- | --- |
| **LLM extracts, code scores** | Asking an LLM for "a score out of 100" gives different numbers on every run and can't be explained. Here every point of the score traces back to a rule in [`matching.py`](app/matching.py). |
| **Score and skill lists in the report come from code** | `submit_report` only accepts the model's written analysis; the numbers are filled in from the computed match, so the text can't contradict the score. |
| **Tool schemas generated from Pydantic models** | One source of truth: the JSON schema the model sees and the validation applied to its output can't drift apart. |
| **Validation errors go back to the model** | Instead of crashing on a bad tool call, the agent returns the error details and the model fixes its arguments. This is tested explicitly. |
| **Tool order enforced in code** | `match_cv_to_job` refuses to run before both texts are parsed, and re-parsing invalidates an old score, so the model can't skip steps. |
| **Skill alias normalisation** | Without it, a CV saying "Postgres" would be marked as missing "PostgreSQL". Custom regex boundaries handle `C++`, `C#`, `Node.js`, and keep `Java` from matching inside `JavaScript`. |
| **Step limit (`MAX_STEPS`)** | A confused model can't loop forever or run up an unbounded bill. |
| **No agent framework** | The whole agent is about 60 lines in [`agent.py`](app/agent.py). It's easy to read, debug, and test. |

## 🚀 Quick start

```bash
git clone https://github.com/mohmadmansour54-ship-it/JobMatch-Agent.git
cd JobMatch-Agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your OpenAI key in .env
```

**Try it from the command line** with the included examples:

```bash
python -m app.cli examples/job_description.txt examples/cv.txt
```

**Or run the API:**

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

**Or with Docker:**

```bash
docker build -t jobmatch-agent .
docker run -p 8000:8000 --env-file .env jobmatch-agent
```

## 📡 API

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/match` | `{"job_description": "...", "cv_text": "..."}` → match report |
| `GET` | `/health` | Health check |

**Example response** (for the files in [`examples/`](examples). The written analysis varies between runs; the score and skill lists are deterministic given the parsed inputs):

```json
{
  "report": {
    "job_title": "Junior AI Engineer (Student Position)",
    "company": null,
    "score": 84,
    "verdict": "strong match",
    "matched_skills": ["python", "rest api", "llm", "prompt engineering", "rag", "git", "vector databases"],
    "missing_must_have": [],
    "missing_nice_to_have": ["docker", "postgresql", "aws", "gcp"],
    "meets_experience": null,
    "strengths": ["Has built a RAG service with FastAPI, OpenAI embeddings and ChromaDB", "..."],
    "gaps": ["No Docker or cloud experience shown", "..."],
    "recommendations": ["Containerise the RAG project with Docker and mention it on the CV", "..."],
    "summary": "..."
  },
  "steps": ["extract_skills", "extract_skills", "parse_job_description", "parse_candidate_cv", "match_cv_to_job", "submit_report"]
}
```

## 📊 Scoring

| Component | Weight | Rule |
| --- | --- | --- |
| Must-have skills | 70 | `70 × matched / required` |
| Nice-to-have skills | 20 | `20 × matched / listed` (full 20 if none are listed) |
| Experience | 10 | `10 × min(1, candidate years / required years)` (full 10 if not stated) |

| Score | Verdict |
| --- | --- |
| 80–100 | strong match |
| 65–79 | good match |
| 45–64 | partial match |
| 0–44 | weak match |

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

The agent is tested with a **scripted fake LLM** that plays back a sequence of tool calls, so the whole suite runs offline in under a second. It covers:

- the full agent loop, and that tool results are returned with matching `tool_call_id`s
- **self-correction** after invalid tool arguments
- a nudge when the model answers in plain text instead of calling a tool
- the step limit stopping a looping model
- that the model **cannot override the computed score**
- tool ordering rules, unknown tools, malformed JSON
- skill aliases and tricky names (`C++`, `C#`, `Node.js`, Java vs JavaScript, no false positives on common words)
- scoring weights and verdict thresholds
- the HTTP API, including the 502 when the agent fails, and the OpenAI adapter (mocked)

## 📁 Project structure

```
JobMatch-Agent/
├── app/
│   ├── agent.py      # the tool-calling loop + system prompt
│   ├── tools.py      # tool implementations, schemas, safe dispatch
│   ├── matching.py   # deterministic weighted scoring
│   ├── skills.py     # skill aliases, normalisation, extraction
│   ├── schemas.py    # Pydantic models (tool args, results, API)
│   ├── llm.py        # ChatClient protocol + OpenAI implementation
│   ├── main.py       # FastAPI app
│   ├── cli.py        # command-line demo
│   └── config.py     # settings from environment
├── examples/         # sample job description and CV
├── tests/            # 49 offline tests
├── Dockerfile
└── .github/workflows/tests.yml
```

## 🗺️ Roadmap

- [ ] PDF / DOCX CV upload
- [ ] Skill-family partial credit (e.g. MySQL counts partly toward PostgreSQL)
- [ ] Compare one CV against several jobs and rank them
- [ ] Streamlit UI
- [ ] Evaluation set of labelled CV/job pairs

## 📝 License

[MIT](LICENSE) © Mohammad Mansour
