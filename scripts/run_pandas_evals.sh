#!/usr/bin/env bash
# Second-codebase run: set up pandas from a fresh checkout and run the RAG and agent
# answer evals on evals/pandas_v2.jsonl, writing to results/v2-pandas/.
#
#   scripts/run_pandas_evals.sh [limit]     # e.g. 20 for the pilot; omit for all 300
#
# Same models, prompts (with the project name swapped, see reposcout/project.py) and
# judge as the Airflow v2 run. Each mode checkpoints every question, so the full run
# reuses the pilot's answers instead of paying for them again.
# Needs REPOSCOUT_ANTHROPIC_KEY (or ANTHROPIC_API_KEY) and a signed-in Claude Code CLI.
# Works on Linux, macOS and Windows (Git Bash). Cloud sessions refuse API keys from other
# organizations (a Claude Console key counts), so run it on your own machine.
set -euo pipefail
cd "$(dirname "$0")/.."
LIMIT="${1:-}"
COMMIT=cf335f519551a2c0aaa6b05d0ff032b955b0d57c
OUT=results/v2-pandas
export HF_HUB_DISABLE_XET=1
export REPOSCOUT_INDEX_DIR=data/index-pandas REPOSCOUT_REPO_DIR=data/pandas REPOSCOUT_GITHUB_REPO=pandas-dev/pandas
export REPOSCOUT_PROJECT_NAME=pandas REPOSCOUT_PROJECT_SHORT=pandas REPOSCOUT_EXAMPLE_PATH=pandas/core/frame.py

KEY="${REPOSCOUT_ANTHROPIC_KEY:-${ANTHROPIC_API_KEY:-}}"
[ -n "$KEY" ] || { echo "No API key: set REPOSCOUT_ANTHROPIC_KEY" >&2; exit 1; }

PY=python3; command -v python3 >/dev/null 2>&1 || PY=python
BIN=.venv/bin; [ -d .venv/Scripts ] && BIN=.venv/Scripts   # Windows venvs use Scripts/
if [ ! -e "$BIN/reposcout" ] && [ ! -e "$BIN/reposcout.exe" ]; then
  [ -d .venv ] || "$PY" -m venv .venv
  BIN=.venv/bin; [ -d .venv/Scripts ] && BIN=.venv/Scripts
  "$BIN/python" -m pip install -q -e ".[local,dev]"
fi
RS="$BIN/reposcout"

if [ ! -d data/pandas/.git ]; then
  git clone -q --filter=blob:none --no-checkout --shallow-since=2024-05-01 \
    https://github.com/pandas-dev/pandas.git data/pandas
  git -C data/pandas sparse-checkout set --no-cone \
    '/pandas/' '!/pandas/tests/' '/doc/source/user_guide/' '/doc/source/getting_started/'
  git -C data/pandas checkout -q "$COMMIT"
fi

if [ ! -d "$REPOSCOUT_INDEX_DIR" ]; then
  "$RS" ingest data/pandas
  "$RS" ingest-prs data/pandas --rev "$COMMIT" --since 2024-06-01 \
    -p pandas -p doc/source/user_guide -p doc/source/getting_started
fi

# Spend so far, from the checkpoints (answer cost only; the judge runs on the subscription).
spend() {
  "$BIN/python" - "$OUT" <<'PY'
import glob, json, sys
rows = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/checkpoints/*pandas_v2*.jsonl") for l in open(f) if l.strip()]
cost = sum(r.get("answer_cost_usd", 0) for r in rows)
done = {m: sum(1 for f in glob.glob(f"{sys.argv[1]}/checkpoints/{m}-*pandas_v2*.jsonl") for l in open(f) if l.strip()) for m in ("rag", "agent")}
pairs = min(done.values())
proj = cost / pairs * 300 if pairs else 0
print(f"answered: rag {done['rag']}, agent {done['agent']}; API spend so far ${cost:.2f}; projected for 300 questions ${proj:.2f}")
print(f"PROJECTED={proj:.2f}")
PY
}

# Budget guard: a full run needs a pilot first, and stops if the projection is over $14
# (the $15 budget minus a margin). Set FORCE=1 to skip the check.
if [ -z "$LIMIT" ] && [ "${FORCE:-0}" != 1 ]; then
  out=$(spend); echo "$out" | head -1
  proj=$(echo "$out" | sed -n 's/^PROJECTED=//p')
  if [ "$proj" = "0.00" ]; then echo "Run the 20-question pilot first: $0 20" >&2; exit 1; fi
  if awk "BEGIN{exit !($proj > 14)}"; then echo "Projected \$$proj is over the \$14 limit; not starting." >&2; exit 1; fi
fi

# Answers go to the real API with the user's key; the judge strips ANTHROPIC_* before it
# starts the Claude Code CLI, so judging stays on the Claude subscription.
export ANTHROPIC_API_KEY="$KEY" ANTHROPIC_BASE_URL=https://api.anthropic.com
mkdir -p "$OUT"
for mode in rag agent; do
  "$RS" eval-answers data/pandas --dataset evals/pandas_v2.jsonl --mode "$mode" \
    ${LIMIT:+--limit "$LIMIT"} --out "$OUT" > "$OUT/eval-$mode.log" 2>&1 &
done
wait
tail -n 25 "$OUT/eval-rag.log" "$OUT/eval-agent.log"
spend | head -1
