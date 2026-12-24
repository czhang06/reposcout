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

if [ ! -x .venv/bin/reposcout ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -e ".[local,dev]"
fi

if [ ! -d data/pandas/.git ]; then
  git clone -q --filter=blob:none --no-checkout --shallow-since=2024-05-01 \
    https://github.com/pandas-dev/pandas.git data/pandas
  git -C data/pandas sparse-checkout set --no-cone \
    '/pandas/' '!/pandas/tests/' '/doc/source/user_guide/' '/doc/source/getting_started/'
  git -C data/pandas checkout -q "$COMMIT"
fi

if [ ! -d "$REPOSCOUT_INDEX_DIR" ]; then
  .venv/bin/reposcout ingest data/pandas
  .venv/bin/reposcout ingest-prs data/pandas --rev "$COMMIT" --since 2024-06-01 \
    -p pandas -p doc/source/user_guide -p doc/source/getting_started
fi

# Answers go to the real API with the user's key; the judge strips ANTHROPIC_* before it
# starts the Claude Code CLI, so judging stays on the Claude subscription.
export ANTHROPIC_API_KEY="$KEY" ANTHROPIC_BASE_URL=https://api.anthropic.com
mkdir -p "$OUT"
for mode in rag agent; do
  .venv/bin/reposcout eval-answers data/pandas --dataset evals/pandas_v2.jsonl --mode "$mode" \
    ${LIMIT:+--limit "$LIMIT"} --out "$OUT" > "$OUT/eval-$mode.log" 2>&1 &
done
wait
tail -n 25 "$OUT/eval-rag.log" "$OUT/eval-agent.log"
