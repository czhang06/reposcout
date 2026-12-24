"""Build the pandas eval set (second codebase for the v2 protocol).

Same protocol as evals/build_v2.py (Airflow), applied to pandas-dev/pandas:
1. Commits on main from 2024-07-01 up to the indexed commit whose title starts with
   `BUG:` or `REGR:` (pandas' own fix labels) and ends in a PR number.
2. The fix changed 1-3 non-test source files under pandas/, all of them `.py` (fixes that
   also touch Cython/C sources are left out, since those files are not indexed), and all
   of them exist at the indexed commit. That leaves 1,118 fixes.
3. A seeded random sample of 300 (random.Random(2026)), so nothing is hand-picked.

Each question was drafted by Claude from the fix's title and PR description, phrased
as a developer would ask about the behavior and without naming the file, then reviewed.
Gold evidence = the non-test source files the commit changed, read from `git show`.

Usage:
    python evals/build_pandas_v2.py select data/pandas > picks.json   # steps 1-3
    python evals/build_pandas_v2.py build data/pandas > evals/pandas_v2.jsonl
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from pathlib import Path

INDEX_COMMIT = "cf335f519551a2c0aaa6b05d0ff032b955b0d57c"
SINCE = "2024-07-01"
SEED, N = 2026, 300
SRC_EXT = (".py", ".pyx", ".pxd", ".pxi", ".c", ".h", ".pyi", ".cpp")
QUESTIONS_FILE = Path(__file__).with_name("pandas_v2_questions.json")  # {sha: question}

# Identifier-like tokens: snake_case, dotted names, CamelCase with 2+ capitals (as in v2).
_SYMBOL = re.compile(r"\b(?:[a-z]+_[a-z_]+|\w+\.\w+\(?\)?|[A-Z][a-z]+[A-Z]\w*)\b")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", check=True).stdout


def is_source(path: str) -> bool:
    return (path.startswith("pandas/") and path.endswith(SRC_EXT)
            and not path.startswith(("pandas/tests/", "pandas/_testing")) and "/tests/" not in path)


def gold_files(files: list[str], indexed: set[str]) -> list[str] | None:
    """The fix's gold files, or None if it doesn't qualify (rule 2)."""
    src = sorted(f for f in files if is_source(f))
    if not src or len(src) > 3 or not all(f.endswith(".py") for f in src):
        return None
    return src if all(f in indexed for f in src) else None


def candidates(repo: Path) -> list[dict]:
    indexed = set(git(repo, "ls-tree", "-r", "--name-only", INDEX_COMMIT, "--", "pandas").split())
    out = git(repo, "log", INDEX_COMMIT, f"--since={SINCE}", "--date=short", "--name-only", "--format=@@%H|%ad|%s")
    recs, cur = [], None
    for line in out.splitlines():
        if line.startswith("@@"):
            sha, date, title = line[2:].split("|", 2)
            cur = {"sha": sha, "date": date, "title": title, "files": []}
            recs.append(cur)
        elif line.strip() and cur:
            cur["files"].append(line.strip())
    picked = []
    for r in recs:
        if not re.match(r"(?i)^(BUG|REGR)\b", r["title"]) or not re.search(r"\(#\d+\)$", r["title"]):
            continue
        gold = gold_files(r["files"], indexed)
        if gold:
            picked.append({**r, "gold_files": gold})
    return picked


def sample(cands: list[dict]) -> list[dict]:
    return sorted(random.Random(SEED).sample(cands, min(N, len(cands))), key=lambda r: r["date"], reverse=True)


def main(cmd: str, repo: Path) -> None:
    picks = sample(candidates(repo))
    if cmd == "select":
        print(json.dumps(picks, indent=1))
        return
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    for i, r in enumerate(picks, 1):
        q = questions[r["sha"][:12]]
        pr = re.findall(r"\(#(\d+)\)", r["title"])
        print(json.dumps({
            "id": f"pd-{i:03d}",
            "question": q,
            "gold_files": r["gold_files"],
            "commit": r["sha"],
            "pr": int(pr[-1]) if pr else None,
            "date": r["date"],
            "title": r["title"],
            "mentions_symbol": bool(_SYMBOL.search(q)),
        }, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
