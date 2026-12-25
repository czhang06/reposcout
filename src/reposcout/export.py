"""Export the eval results as static JSON for the dashboard (`dashboard/public/data/`).

Reads only files tracked in git (results/*.json, evals/airflow_v*.jsonl,
evals/spot_check_v1.json), plus the agent traces in results/traces/ when they exist
locally. Traces are gitignored, so without them the agent citations and tool-call
steps are left out of questions.json; everything else is the same.

Needs only numpy (for the paired bootstrap), so it runs without the index or a model.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

from reposcout.evals.compare import paired_bootstrap

REPO_URL = "https://github.com/czhang06/reposcout"
AIRFLOW_URL = "https://github.com/apache/airflow"

# Index sizes per eval set, from the README's indexing measurements (data/ is not tracked).
INDEXES = {
    "airflow_v1": {"chunks": 2559, "code_chunks": 1081, "doc_chunks": 1478, "prs": 701, "embed_seconds": 198},
    "airflow_v2": {"chunks": 6190, "code_chunks": 4742, "doc_chunks": 1448, "prs": 2066, "embed_seconds": 450},
    "pandas_v2": {"chunks": 10524, "code_chunks": 9251, "doc_chunks": 1273, "prs": 4438, "embed_seconds": 820},
}
# Where each eval set's results live, and the codebase it asks about.
DATASETS = {
    "airflow_v1": {"results": "results", "codebase": "Apache Airflow", "source_url": AIRFLOW_URL},
    "airflow_v2": {"results": "results", "codebase": "Apache Airflow", "source_url": AIRFLOW_URL},
    "pandas_v2": {"results": "results/v2-pandas", "codebase": "pandas",
                  "source_url": "https://github.com/pandas-dev/pandas"},
}
DEFAULT_DATASET = "airflow_v2"
# The hand-graded judge spot check was drawn from v1 and graded v1's agent answers.
REVIEW_DATASET = "airflow_v1"

# Retrieval config names in results/retrieval-*.json -> short key and label.
CONFIGS = {
    "vector": ("vector", "Vector only"),
    "bm25": ("bm25", "BM25 only"),
    "vector + bm25": ("hybrid", "Vector + BM25 (RRF)"),
    "vector + bm25 + rerank (ms-marco-MiniLM-L-6-v2)": ("rerank_minilm", "+ rerank, MiniLM-L6"),
    "vector + bm25 + rerank (bge-reranker-base)": ("rerank_bge", "+ rerank, bge-reranker-base"),
}
# (baseline, candidate): the README's "which differences are real" comparisons.
RETRIEVAL_PAIRS = [("vector", "hybrid"), ("bm25", "hybrid"), ("hybrid", "rerank_minilm"), ("hybrid", "rerank_bge")]
RETRIEVAL_METRICS = ["recall@1", "recall@5", "recall@10", "hit@5", "mrr@10"]

ANSWER_METRICS = [
    ("mean_correctness", "Mean correctness (0–2)", lambda q: float(q["correctness"])),
    ("cited_gold_file", "Cited a file the real fix changed", lambda q: float(q["cited_gold_file"])),
    ("abstained", "Abstained (\"sources don't say\")", lambda q: float(q["abstained"])),
    ("fully_correct", "Fully correct (score 2)", lambda q: float(q["correctness"] == 2)),
    ("faithful", "Faithful to cited sources", lambda q: float(q["faithful"])),
]

REVIEW_N, REVIEW_SEED = 10, 7  # the README's sample: `reposcout review --n 10 --seed 7`

FILES = ("meta", "retrieval", "answers", "questions", "judge")


def _read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _questions(root: Path, dataset: str) -> list[dict]:
    text = (root / "evals" / f"{dataset}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _latest(root: Path, pattern: str, pick=lambda d: True, results: str = "results") -> Path:
    for p in sorted((root / results).glob(pattern), reverse=True):
        if pick(_read_json(p)):
            return p
    raise FileNotFoundError(f"no {pattern} in {root / 'results'}")


def _on(dataset: str):
    """Results whose meta names this eval set (paths may use / or \\)."""
    return lambda d: dataset in str(d.get("meta", {}).get("dataset", "")).replace("\\", "/")


def _full_run(mode: str, dataset: str, n: int):
    """The newest answer run of this mode over the whole eval set (not a --limit smoke run)."""
    on = _on(dataset)
    return lambda d: on(d) and d.get("meta", {}).get("mode") == mode and d["result"]["n"] >= n


def _ci(r: dict) -> dict:
    lo, hi = r["ci95"]
    return {"diff": r["mean_diff"], "lo": lo, "hi": hi, "wins": r["wins"], "losses": r["losses"],
            "significant": lo > 0 or hi < 0}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def _retrieval(root: Path, dataset: str) -> tuple[dict, dict]:
    path = _latest(root, "retrieval-*.json", _on(dataset), DATASETS[dataset]["results"])
    data = _read_json(path)
    configs, per_q = [], {}
    for r in data["results"]:
        name = re.sub(r" \[[^\]]*\]", "", r["config"])  # drop a " [code, doc]" source filter
        key, label = CONFIGS.get(name, (name, name))
        configs.append({"key": key, "label": label, "config": r["config"],
                        **{seg: {k: r[seg][k] for k in ["n", *RETRIEVAL_METRICS]} for seg in ("all", "with_symbol", "no_symbol")},
                        "latency_ms": r["latency_ms"]})
        per_q[key] = {q["id"]: q for q in r["per_question"]}
    comparisons = []
    for base, cand in RETRIEVAL_PAIRS:
        if base not in per_q or cand not in per_q:
            continue
        ids = sorted(per_q[base].keys() & per_q[cand].keys())
        for metric in ("recall@5", "mrr@10"):
            r = paired_bootstrap([per_q[base][i][metric] for i in ids], [per_q[cand][i][metric] for i in ids])
            comparisons.append({"baseline": base, "candidate": cand, "metric": metric, "n": len(ids), **_ci(r)})
    out = {"source": path.name, "meta": data["meta"], "configs": configs, "comparisons": comparisons,
           "default": "hybrid", "n_boot": 10_000}
    return out, per_q.get("hybrid", {})


def _answers(rag: dict, agent: dict, rag_file: str, agent_file: str) -> dict:
    a, b = ({q["id"]: q for q in r["per_question"]} for r in (rag, agent))
    ids = sorted(a.keys() & b.keys())
    metrics = []
    for key, label, f in ANSWER_METRICS:
        xa, xb = [f(a[i]) for i in ids], [f(b[i]) for i in ids]
        metrics.append({"key": key, "label": label, "rag": sum(xa) / len(ids), "agent": sum(xb) / len(ids),
                        **_ci(paired_bootstrap(xa, xb))})

    def side(r: dict, rows: dict) -> dict:
        qs = [rows[i] for i in ids]
        return {
            "config": r["config"],
            "grades": [sum(q["correctness"] == g for q in qs) for g in (0, 1, 2)],
            "latency_ms": sorted(q["latency_ms"] for q in qs),
            "p50_latency_ms": r["p50_latency_ms"],
            "cost_per_answer_usd": r["cost_per_answer_usd"],
            "total_cost_usd": sum(q["answer_cost_usd"] for q in qs),
        }

    diff = [b[i]["correctness"] - a[i]["correctness"] for i in ids]
    tools = [b[i].get("tool_calls", 0) for i in ids]
    return {
        "n": len(ids),
        "judge": agent.get("judge"),
        "sources": {"rag": rag_file, "agent": agent_file},
        "metrics": metrics,
        "rag": side(rag, a),
        "agent": {**side(agent, b),
                  "mean_tool_calls": agent.get("mean_tool_calls"),
                  "hit_budget": agent.get("hit_budget"),
                  "unverified": agent.get("unverified"),
                  "tool_calls_hist": {str(k): tools.count(k) for k in sorted(set(tools))},
                  "stop_reasons": {s: sum(b[i].get("stop_reason") == s for i in ids)
                                   for s in sorted({b[i].get("stop_reason") for i in ids if b[i].get("stop_reason")})}},
        "head_to_head": {"agent_better": sum(d > 0 for d in diff), "tie": sum(d == 0 for d in diff),
                         "rag_better": sum(d < 0 for d in diff)},
        "n_boot": 10_000,
    }


def _traces(root: Path, results: str = "results") -> dict[str, list[dict]]:
    """Agent traces by question id (file names end in -<id>.json); empty when not present."""
    out: dict[str, list[dict]] = {}
    tdir = root / results / "traces"
    if not tdir.is_dir():
        return out
    for p in sorted(tdir.glob("*.json")):
        m = re.search(r"((?:v\d+|pd)-\d+)$", p.stem)  # trace files end in -<question id>
        if not m:
            continue
        qid = m.group(1)
        try:
            out.setdefault(qid, []).append(_read_json(p))
        except (json.JSONDecodeError, OSError):
            continue
    return out


def _steps(trace: list[dict]) -> list[dict]:
    steps = []
    for e in trace:
        node = e.get("node")
        if node == "tool":
            steps.append({"t_ms": e.get("t_ms"), "node": "tool", "tool": e.get("tool"), "args": e.get("args"),
                          "results": e.get("results"), "error": e.get("error")})
        elif node in ("agent", "finalize"):
            steps.append({"t_ms": e.get("t_ms"), "node": node, "ms": e.get("ms"),
                          "input_tokens": e.get("input_tokens"), "output_tokens": e.get("output_tokens"),
                          **({"reason": e["reason"]} if "reason" in e else {})})
        elif node == "verify":
            steps.append({"t_ms": e.get("t_ms"), "node": "verify", "issues": e.get("issues") or []})
    return steps


def _answer_row(q: dict, extra: tuple[str, ...] = ()) -> dict:
    keys = ("answer", "correctness", "faithful", "abstained", "cited_gold_file", "judge_reasoning",
            "latency_ms", "answer_cost_usd", "invalid_citations", *extra)
    return {k: q.get(k) for k in keys}


def _questions_out(questions: list[dict], rag: dict, agent: dict, hybrid: dict, traces: dict) -> tuple[list[dict], int]:
    a = {q["id"]: q for q in rag["per_question"]}
    b = {q["id"]: q for q in agent["per_question"]}
    rows, matched = [], 0
    for q in questions:
        qid = q["id"]
        gold = set(q["gold_files"])
        top = list(dict.fromkeys(hybrid.get(qid, {}).get("top_files", [])))[:5]
        ag = _answer_row(b.get(qid, {}), ("rounds", "tool_calls", "issues_left", "stop_reason", "input_tokens"))
        # A question can have several traces (smoke runs, retries): use the one that produced this answer.
        tr = next((t for t in traces.get(qid, []) if t.get("answer") == ag["answer"]), None)
        if tr:
            matched += 1
        ag["citations"] = [{"sid": c.get("sid"), "location": c.get("location"), "url": c.get("url"),
                            "kind": c.get("kind"), "path": c.get("path")} for c in tr["citations"]] if tr else None
        ag["steps"] = _steps(tr.get("trace", [])) if tr else None
        ag["issues"] = tr.get("issues") if tr else None
        rows.append({
            "id": qid, "question": q["question"], "title": q["title"], "pr": q.get("pr"), "commit": q["commit"],
            "date": q["date"], "gold_files": q["gold_files"], "mentions_symbol": q["mentions_symbol"],
            "retrieval": {"top5": [{"path": f, "gold": f in gold} for f in top],
                          **{k: hybrid[qid][k] for k in ("recall@5", "mrr@10") if qid in hybrid}},
            "rag": _answer_row(a.get(qid, {})),
            "agent": ag,
        })
    return rows, matched


def _judge(root: Path) -> dict:
    """Judge vs hand grades on the seeded spot-check sample (v1 questions, v1 agent answers)."""
    questions = _questions(root, REVIEW_DATASET)
    agent_path = _latest(root, "answers-*.json", _full_run("agent", REVIEW_DATASET, len(questions)))
    agent, agent_file = _read_json(agent_path)["result"], agent_path.name
    labels = _read_json(root / "evals" / "spot_check_v1.json")
    by_id = {q["id"]: q for q in agent["per_question"]}
    picked = sorted(random.Random(REVIEW_SEED).sample(questions, min(REVIEW_N, len(questions))), key=lambda q: q["id"])
    rows = []
    for q in picked:
        lab = labels.get(q["id"], {})
        rows.append({"id": q["id"], "question": q["question"], "title": q["title"], "pr": q.get("pr"),
                     "human": lab.get("grade"), "judge": by_id.get(q["id"], {}).get("correctness"),
                     "verdict": lab.get("verdict"), "note": lab.get("note") or ""})
    graded = [r for r in rows if r["human"] is not None and r["judge"] is not None]
    exact = sum(r["human"] == r["judge"] for r in graded)
    lo, hi = wilson(exact, len(graded))
    return {
        "n": REVIEW_N, "seed": REVIEW_SEED, "dataset": REVIEW_DATASET, "answers": agent_file,
        "graded": len(graded), "exact": exact,
        "within_one": sum(abs(r["human"] - r["judge"]) <= 1 for r in graded),
        "fair": sum(r["verdict"] == "keep" for r in rows),
        "judge_higher": sum(r["judge"] > r["human"] for r in graded),
        "judge_lower": sum(r["judge"] < r["human"] for r in graded),
        "wilson_exact": [lo, hi],
        "rows": rows,
    }


def export(root: Path = Path("."), out: Path | None = None, dataset: str = DEFAULT_DATASET) -> list[Path]:
    """Write the dashboard's five JSON files for one eval set and return their paths."""
    root = Path(root)
    out = Path(out) if out else root / "dashboard" / "public" / "data"
    questions = _questions(root, dataset)
    retrieval, hybrid = _retrieval(root, dataset)
    ds = DATASETS[dataset]
    rag_path = _latest(root, "answers-*.json", _full_run("rag", dataset, len(questions)), ds["results"])
    agent_path = _latest(root, "answers-*.json", _full_run("agent", dataset, len(questions)), ds["results"])
    rag, agent = _read_json(rag_path)["result"], _read_json(agent_path)["result"]
    traces = _traces(root, ds["results"])
    qrows, matched = _questions_out(questions, rag, agent, hybrid, traces)
    dates = sorted(q["date"] for q in questions)
    commit = retrieval["meta"].get("commit") or ""

    payload = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "repo_url": REPO_URL,
            "airflow_url": ds["source_url"],  # the dashboard's links to the codebase (any codebase)
            "source_url": ds["source_url"],
            "codebase": ds["codebase"],
            "commit": commit,
            "commit_short": commit[:7],
            "n_questions": len(questions),
            "n_with_symbol": sum(q["mentions_symbol"] for q in questions),
            "date_range": [dates[0], dates[-1]] if dates else None,
            "dataset": dataset,
            "index": INDEXES[dataset],
            "embedder": retrieval["meta"].get("embedder"),
            "answer_model": agent["config"].split("-> ")[-1],
            "judge": agent.get("judge"),
            "traces_matched": matched,
        },
        "retrieval": retrieval,
        "answers": _answers(rag, agent, rag_path.name, agent_path.name),
        "questions": qrows,
        "judge": _judge(root),
    }
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in FILES:
        p = out / f"{name}.json"
        # Compact but stable: sorted keys keep diffs small when the snapshot is re-exported.
        p.write_text(json.dumps(payload[name], ensure_ascii=False, separators=(",", ":"), sort_keys=True), encoding="utf-8")
        paths.append(p)
    return paths
