"""Selection rules of the pandas eval set, and the committed dataset's shape."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_pandas_v2", ROOT / "evals" / "build_pandas_v2.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def test_gold_files_rules():
    indexed = {"pandas/core/frame.py", "pandas/core/series.py", "pandas/io/json/_normalize.py", "pandas/a.py"}
    # Tests, docs and release notes don't count as source.
    assert build.gold_files(["pandas/core/frame.py", "pandas/tests/frame/test_x.py", "doc/source/whatsnew/v3.0.0.rst"],
                            indexed) == ["pandas/core/frame.py"]
    # A fix that also touches Cython is left out: its gold evidence would not be indexed.
    assert build.gold_files(["pandas/core/frame.py", "pandas/_libs/lib.pyx"], indexed) is None
    # More than three source files, or none, is out.
    assert build.gold_files(["pandas/core/frame.py", "pandas/core/series.py", "pandas/io/json/_normalize.py",
                             "pandas/a.py"], indexed) is None
    assert build.gold_files(["pandas/tests/test_x.py"], indexed) is None
    # Every gold file must exist at the indexed commit.
    assert build.gold_files(["pandas/core/removed.py"], indexed) is None
    assert not build.is_source("pandas/_testing/asserters.py")


def test_dataset_shape():
    rows = [json.loads(l) for l in (ROOT / "evals" / "pandas_v2.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 300 and len({r["commit"] for r in rows}) == 300
    for r in rows:
        assert r["question"].endswith("?") and 1 <= len(r["gold_files"]) <= 3
        assert r["title"].upper().startswith(("BUG", "REGR")) and r["pr"]
        assert all(build.is_source(f) and f.endswith(".py") for f in r["gold_files"])
        assert not any(f in r["question"] for f in r["gold_files"])  # questions never name the file
