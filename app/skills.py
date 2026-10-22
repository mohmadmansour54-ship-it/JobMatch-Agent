"""Skill normalisation and keyword-based skill extraction.

Job posts and CVs name the same skill in different ways ("JS", "Javascript",
"ECMAScript"; "Postgres", "PostgreSQL"). Every skill is mapped to one canonical
name before comparing, otherwise a candidate who knows "Postgres" would be
marked as missing "PostgreSQL".
"""

import re

# canonical name -> aliases (all lowercase)
SKILL_ALIASES: dict[str, list[str]] = {
    "python": ["python", "python3"],
    "java": ["java"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp"],
    "go": ["golang"],
    "rust": ["rust"],
    "sql": ["sql"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "bash": ["bash", "shell scripting"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "django": ["django"],
    "spring boot": ["spring boot", "springboot"],
    "node.js": ["node.js", "nodejs"],
    "react": ["react", "react.js", "reactjs"],
    "rest api": ["rest api", "rest apis", "restful", "restful api", "restful apis"],
    "graphql": ["graphql"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud"],
    "azure": ["azure"],
    "linux": ["linux", "unix"],
    "git": ["git", "github", "gitlab"],
    "ci/cd": ["ci/cd", "cicd", "github actions", "jenkins"],
    "pytest": ["pytest"],
    "llm": ["llm", "llms", "large language models", "large language model"],
    "rag": ["rag", "retrieval-augmented generation", "retrieval augmented generation"],
    "prompt engineering": ["prompt engineering"],
    "embeddings": ["embeddings", "embedding"],
    "vector databases": ["vector database", "vector databases", "vector db", "vector search"],
    "ai agents": ["ai agents", "ai agent", "agentic"],
    "tool calling": ["tool calling", "function calling", "tool use"],
    "langchain": ["langchain"],
    "llamaindex": ["llamaindex", "llama index"],
    "openai api": ["openai api", "openai"],
    "pydantic": ["pydantic"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "pytorch": ["pytorch"],
    "tensorflow": ["tensorflow"],
    "nlp": ["nlp", "natural language processing"],
    "oop": ["oop", "object-oriented programming", "object oriented programming"],
    "data structures": ["data structures"],
    "algorithms": ["algorithms"],
    "microservices": ["microservices", "microservice"],
}

_ALIAS_TO_CANONICAL = {alias: canonical for canonical, aliases in SKILL_ALIASES.items() for alias in aliases}


def _pattern(alias: str) -> re.Pattern:
    # Custom boundaries instead of \b so "c++", "c#" and "node.js" match, and
    # "java" does not match inside "javascript".
    return re.compile(rf"(?<![\w+#/.-]){re.escape(alias)}(?![\w+#/-])", re.IGNORECASE)


# Longest aliases first, so "spring boot" wins over a shorter overlapping alias.
_PATTERNS = [(alias, _pattern(alias)) for alias in sorted(_ALIAS_TO_CANONICAL, key=len, reverse=True)]


def normalize_skill(skill: str) -> str:
    """Map a skill name to its canonical form; unknown skills are just cleaned up."""
    cleaned = " ".join(skill.strip().lower().split())
    return _ALIAS_TO_CANONICAL.get(cleaned, cleaned)


def normalize_skills(skills: list[str]) -> list[str]:
    """Normalise and de-duplicate, keeping first-seen order."""
    result: list[str] = []
    for skill in skills:
        canonical = normalize_skill(skill)
        if canonical and canonical not in result:
            result.append(canonical)
    return result


def extract_skills(text: str) -> list[str]:
    """Find every known skill mentioned in free text. Returns sorted canonical names."""
    found = {_ALIAS_TO_CANONICAL[alias] for alias, pattern in _PATTERNS if pattern.search(text)}
    return sorted(found)
