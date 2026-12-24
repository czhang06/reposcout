"""The dashboard export reproduces the README's numbers from the tracked result files."""

import json
from pathlib import Path

import pytest

from reposcout.export import FILES, _traces, export, wilson

ROOT = Path(__file__).resolve().parents[1]


def _export(tmp_path_factory, dataset: str) -> dict:
    out = tmp_path_factory.mktemp(dataset)
    paths = export(ROOT, out, dataset)
    assert sorted(p.name for p in paths) == sorted(f"{n}.json" for n in FILES)
    return {n: json.loads((out / f"{n}.json").read_text(encoding="utf-8")) for n in FILES}


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> dict:
    return _export(tmp_path_factory, "airflow_v2")


@pytest.fixture(scope="module")
def data_v1(tmp_path_factory) -> dict:
    return _export(tmp_path_factory, "airflow_v1")


def test_meta(data):
    m = data["meta"]
    assert m["dataset"] == "airflow_v2"
    assert m["n_questions"] == 300 and m["n_with_symbol"] == 82
    assert m["commit_short"] == "d099acc"


def test_retrieval_matches_readme(data):
    r = data["retrieval"]
    hybrid = next(c for c in r["configs"] if c["key"] == "hybrid")
    assert hybrid["all"]["recall@5"] == pytest.approx(0.706, abs=5e-4)
    cmp = {(c["baseline"], c["candidate"], c["metric"]): c for c in r["comparisons"]}
    # Hybrid beats both single retrievers on both metrics.
    for base in ("vector", "bm25"):
        for metric in ("recall@5", "mrr@10"):
            assert cmp[(base, "hybrid", metric)]["lo"] > 0
    # Both rerankers lower MRR@10 against hybrid.
    for rr in ("rerank_minilm", "rerank_bge"):
        assert cmp[("hybrid", rr, "mrr@10")]["hi"] < 0


def test_agent_vs_rag(data):
    a = data["answers"]
    assert a["n"] == 300
    m = {x["key"]: x for x in a["metrics"]}
    assert m["mean_correctness"]["lo"] > 0 and m["cited_gold_file"]["lo"] > 0 and m["abstained"]["hi"] < 0
    assert not m["fully_correct"]["significant"] and not m["faithful"]["significant"]
    assert a["rag"]["grades"] == [89, 92, 119] and a["agent"]["grades"] == [56, 112, 132]
    assert a["head_to_head"] == {"agent_better": 69, "tie": 195, "rag_better": 36}


def test_every_question_has_both_answers(data):
    qs = data["questions"]
    assert len(qs) == 300
    for q in qs:
        assert q["rag"]["answer"] and q["agent"]["answer"]
        assert q["rag"]["correctness"] in (0, 1, 2) and q["agent"]["correctness"] in (0, 1, 2)


def test_judge_spot_check(data):
    j = data["judge"]
    assert j["dataset"] == "airflow_v1"
    assert j["graded"] == 10 and j["exact"] == 8 and j["within_one"] == 10 and j["fair"] == 10


def test_v1_still_exports(data_v1):
    a = data_v1["answers"]
    assert data_v1["meta"]["n_questions"] == 82 and a["n"] == 82
    assert a["rag"]["grades"] == [19, 24, 39] and a["agent"]["grades"] == [8, 33, 41]


def test_traces_match_any_eval_set(tmp_path):
    tdir = tmp_path / "results" / "traces"
    tdir.mkdir(parents=True)
    for name in ("20261114-124536-v1-001", "20261201-093000-v2-017", "20261224-150000-pd-042", "notes"):
        (tdir / f"{name}.json").write_text("{}", encoding="utf-8")
    assert sorted(_traces(tmp_path)) == ["pd-042", "v1-001", "v2-017"]


def test_wilson():
    lo, hi = wilson(8, 10)
    assert round(lo, 2) == 0.49 and round(hi, 2) == 0.94
