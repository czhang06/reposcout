"""The dashboard export reproduces the README's numbers from the tracked result files."""

import json
from pathlib import Path

import pytest

from reposcout.export import FILES, export, wilson

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("data")
    paths = export(ROOT, out)
    assert sorted(p.name for p in paths) == sorted(f"{n}.json" for n in FILES)
    return {n: json.loads((out / f"{n}.json").read_text(encoding="utf-8")) for n in FILES}


def test_meta(data):
    m = data["meta"]
    assert m["n_questions"] == 82 and m["n_with_symbol"] == 24
    assert m["commit_short"] == "d099acc"


def test_retrieval_matches_readme(data):
    r = data["retrieval"]
    hybrid = next(c for c in r["configs"] if c["key"] == "hybrid")
    assert hybrid["all"]["recall@5"] == pytest.approx(0.709, abs=5e-4)
    cmp = next(c for c in r["comparisons"] if c["baseline"] == "vector" and c["metric"] == "mrr@10")
    assert cmp["significant"] and cmp["lo"] > 0
    # Rerankers vs hybrid: no interval excludes 0.
    assert not any(c["significant"] for c in r["comparisons"] if c["baseline"] == "hybrid")


def test_agent_vs_rag(data):
    a = data["answers"]
    assert a["n"] == 82
    m = {x["key"]: x for x in a["metrics"]}
    assert m["mean_correctness"]["lo"] > 0  # the correctness CI excludes 0
    assert not m["fully_correct"]["significant"] and not m["faithful"]["significant"]
    assert a["rag"]["grades"] == [19, 24, 39] and a["agent"]["grades"] == [8, 33, 41]
    assert a["head_to_head"] == {"agent_better": 17, "tie": 55, "rag_better": 10}


def test_every_question_has_both_answers(data):
    qs = data["questions"]
    assert len(qs) == 82
    for q in qs:
        assert q["rag"]["answer"] and q["agent"]["answer"]
        assert q["rag"]["correctness"] in (0, 1, 2) and q["agent"]["correctness"] in (0, 1, 2)


def test_judge_spot_check(data):
    j = data["judge"]
    assert j["graded"] == 10 and j["exact"] == 8 and j["within_one"] == 10 and j["fair"] == 10


def test_wilson():
    lo, hi = wilson(8, 10)
    assert round(lo, 2) == 0.49 and round(hi, 2) == 0.94
