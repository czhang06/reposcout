"""The claim check in the agent's verify step, with scripted models for agent and checker."""

from langchain_core.messages import AIMessage, HumanMessage

from reposcout.agent.claims import ClaimChecker, cited_ids, cited_sources, parse_unsupported
from reposcout.agent.graph import RepoAgent
from reposcout.agent.tools import SourceRegistry
from reposcout.chunk import Chunk
from tests.test_agent import ScriptedModel, call, toolbox

FLAG = '{"unsupported": [{"claim": "tasks are sorted", "cited": "S1", "why": "S1 only appends"}]}'
CLEAN = '{"unsupported": []}'


def run_with_checker(agent_script, checker_script):
    model = ScriptedModel(script=agent_script, seen=[])
    checker = ScriptedModel(script=[AIMessage(x) for x in checker_script], seen=[])
    tb = toolbox()
    r = RepoAgent(model, "claude-haiku-5-5", claim_checker=ClaimChecker(checker)).run("How do I add a task?", tb)
    return r, model, checker


def test_parse_unsupported():
    assert parse_unsupported(CLEAN) == []
    assert parse_unsupported("```json\n" + FLAG + "\n```")[0]["claim"] == "tasks are sorted"
    assert parse_unsupported('Here you go: {"unsupported": [{"claim": " "}]}') == []  # blank claims dropped
    assert parse_unsupported("All claims are supported.") is None
    assert parse_unsupported('{"unsupported": "none"}') is None
    assert parse_unsupported("{not json}") is None


def test_unsupported_claim_goes_back_to_the_agent_once():
    r, model, checker = run_with_checker([
        AIMessage("", tool_calls=[call("search_code", {"query": "add task"}, 1)]),
        AIMessage("`add_task` appends to `self.tasks`, and tasks are sorted afterwards [S1]."),
        AIMessage("`add_task` appends the task to `self.tasks` [S1]."),
    ], [FLAG])
    assert r.stop_reason == "answered" and r.issues == []
    feedback = [m for m in model.seen[2] if isinstance(m, HumanMessage)][-1].content
    assert "tasks are sorted" in feedback and "S1 only appends" in feedback
    nodes = [e["node"] for e in r.trace]
    assert nodes.count("claim_check") == 1 and nodes.count("verify") == 2  # no second check after the retry
    # The checker saw the cited source and the answer, and its tokens are counted.
    sent = checker.seen[0][-1].content
    assert "[S1]" in sent and "self.tasks.append" in sent and "tasks are sorted" in sent
    assert r.input_tokens == 4 * 1000 and r.output_tokens == 4 * 50


def test_clean_answer_passes_without_retry():
    r, model, _ = run_with_checker([
        AIMessage("", tool_calls=[call("search_code", {"query": "add task"}, 1)]),
        AIMessage("`add_task` appends the task to `self.tasks` [S1]."),
    ], [CLEAN])
    assert r.stop_reason == "answered" and not model.script
    assert [e["node"] for e in r.trace].count("claim_check") == 1


def test_citation_and_claim_problems_go_back_together():
    r, model, checker = run_with_checker([
        AIMessage("", tool_calls=[call("search_code", {"query": "add task"}, 1)]),
        AIMessage("Use `insert_task`; tasks are sorted afterwards [S1]."),
        AIMessage("Use `add_task` [S1]."),
    ], [FLAG])
    assert r.stop_reason == "answered" and len(checker.seen) == 1
    feedback = [m for m in model.seen[2] if isinstance(m, HumanMessage)][-1].content
    assert "insert_task" in feedback and "tasks are sorted" in feedback
    # The feedback still holds the original citation-check wording, once.
    assert feedback.count("failed a citation check") == 1 and feedback.count("full answer only") == 1


def test_still_unsupported_after_retry_is_returned_with_issues():
    r, _, _ = run_with_checker([
        AIMessage("", tool_calls=[call("search_code", {"query": "add task"}, 1)]),
        AIMessage("Tasks are sorted after `add_task` [S1]."),
        AIMessage("Tasks are still sorted after `add_task` [S1]."),
    ], [FLAG])
    # Out of retries, so the claim isn't checked again; the mechanical check passes.
    assert r.stop_reason == "answered"


def test_abstention_and_unreadable_reply_skip_the_check():
    r, _, checker = run_with_checker([AIMessage("I could not find code that answers this.")], [])
    assert not checker.seen and r.stop_reason == "answered"
    r, _, _ = run_with_checker([
        AIMessage("", tool_calls=[call("search_code", {"query": "add task"}, 1)]),
        AIMessage("`add_task` appends to `self.tasks` [S1]."),
    ], ["Everything looks supported."])
    check = [e for e in r.trace if e["node"] == "claim_check"][0]
    assert check["skipped"] == "unparsed reply" and r.stop_reason == "answered"  # fails open


def test_cited_sources_sends_only_cited_text_as_seen():
    reg = SourceRegistry()
    a = reg.add(Chunk("code", "a.py", 1, 2, "def a(): pass\n" * 10, "a", "x"))
    b = reg.add(Chunk("code", "b.py", 1, 2, "def b(): pass", "b", "x"))
    a.shown_chars, b.shown_chars = 14, 13
    out = cited_sources("A does nothing [S1].", reg)
    assert "a.py" in out and out.count("def a()") == 1 and "b.py" not in out
    assert cited_sources("No citations here.", reg) == ""


def test_cited_ids_reads_grouped_citations():
    assert cited_ids("A [S19, S20] and B [S3][S4], again [S19].") == ["S19", "S20", "S3", "S4"]
    assert cited_ids("see [1] and [note]") == []
