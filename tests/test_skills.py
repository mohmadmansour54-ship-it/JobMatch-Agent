import pytest

from app.skills import extract_skills, normalize_skill, normalize_skills


@pytest.mark.parametrize(
    "raw, canonical",
    [
        ("Postgres", "postgresql"),
        ("  JS ", "javascript"),
        ("K8s", "kubernetes"),
        ("Retrieval-Augmented Generation", "rag"),
        ("function calling", "tool calling"),
        ("Spring   Boot", "spring boot"),
        ("Some Niche Tool", "some niche tool"),  # unknown skills are kept, just cleaned
    ],
)
def test_normalize_skill(raw, canonical):
    assert normalize_skill(raw) == canonical


def test_normalize_skills_dedupes_aliases_and_keeps_order():
    assert normalize_skills(["Postgres", "Python", "PostgreSQL", "python3"]) == ["postgresql", "python"]


def test_extract_skills_finds_aliases():
    text = "We use Python 3, FastAPI, Postgres and K8s. Experience with LLMs and RAG is required."
    assert extract_skills(text) == ["fastapi", "kubernetes", "llm", "postgresql", "python", "rag"]


def test_java_is_not_found_inside_javascript():
    assert extract_skills("Strong JavaScript skills") == ["javascript"]
    assert extract_skills("Java and JavaScript") == ["java", "javascript"]


def test_symbols_in_skill_names():
    assert extract_skills("C++, C# and Node.js developers") == ["c#", "c++", "node.js"]


def test_skill_at_end_of_sentence_is_found():
    assert extract_skills("Our backend is written in Java.") == ["java"]


def test_common_words_are_not_mistaken_for_skills():
    assert extract_skills("For the rest of the team, our agents and nodes run smoothly.") == []
