"""Project-name localization: Airflow text unchanged by default, other names swapped in."""

from reposcout.agent import graph
from reposcout.agent.graph import SYSTEM_PROMPT as AGENT_PROMPT
from reposcout.agent.tools import TOOL_SPECS, ReadFileArgs
from reposcout.evals.answers import JUDGE_PROMPT
from reposcout.project import localize, localize_text
from reposcout.rag import SYSTEM_PROMPT as RAG_PROMPT

PYDANTIC = ("Pydantic", "Pydantic", "pydantic/main.py")


def test_default_is_unchanged():
    for text in (RAG_PROMPT, AGENT_PROMPT, JUDGE_PROMPT, *(d for _, d in TOOL_SPECS.values())):
        assert localize_text(text) == text
        assert localize(text) == text  # default Settings


def test_other_project_names_are_swapped():
    rag = localize_text(RAG_PROMPT, *PYDANTIC)
    assert "Airflow" not in rag and rag.startswith("You answer developer questions about the Pydantic codebase.")
    # Everything but the name stays word for word the same.
    assert rag.replace("Pydantic", "Apache Airflow") == RAG_PROMPT
    judge = localize_text(JUDGE_PROMPT, *PYDANTIC)
    assert "Airflow" not in judge and "Pydantic codebase" in judge
    desc = localize_text(ReadFileArgs.model_fields["path"].description, *PYDANTIC)
    assert desc == "Repo-relative path, e.g. pydantic/main.py"


def test_tool_schema_localized_but_validation_kept(monkeypatch):
    monkeypatch.setattr(graph, "localize", lambda t: localize_text(t, *PYDANTIC))
    schema = graph._localized_schema(ReadFileArgs)
    assert schema.model_json_schema()["properties"]["path"]["description"].endswith("pydantic/main.py")
    # The '..' guard is inherited from the original model.
    try:
        schema(path="../etc/passwd", start_line=1, end_line=2)
    except ValueError:
        pass
    else:
        raise AssertionError("path validator not inherited")
    # Models without project names are passed through as they are.
    assert graph._localized_schema(TOOL_SPECS["search_code"][0]) is TOOL_SPECS["search_code"][0]
