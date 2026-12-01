#!/usr/bin/env bash
# Set up from a fresh checkout and run the RAG and agent answer evals on one eval set.
#
#   scripts/run_answer_evals.sh [dataset]      # default: airflow_v2
#
# Needs an Anthropic API key for the answers (REPOSCOUT_ANTHROPIC_KEY, or ANTHROPIC_API_KEY)
# and a signed-in Claude Code CLI for the judge. Both modes run at the same time; each
# writes a checkpoint per question, so re-running the script resumes where it stopped.
# Logs: results/eval-<mode>.log
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET="${1:-airflow_v2}"
COMMIT=d099acc6a4061d1f364785d3b6224c99c5cea704
SRC=airflow-core/src/airflow
SCOPES="models jobs serialization dag_processing ti_deps executors callbacks triggers api_fastapi/core_api api_fastapi/execution_api assets timetables utils secrets listeners task"
export HF_HUB_DISABLE_XET=1   # Hugging Face's Xet hosts may be blocked; plain CDN downloads work

KEY="${REPOSCOUT_ANTHROPIC_KEY:-${ANTHROPIC_API_KEY:-}}"
[ -n "$KEY" ] || { echo "No API key: set REPOSCOUT_ANTHROPIC_KEY" >&2; exit 1; }

if [ ! -x .venv/bin/reposcout ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -e ".[local,dev]"
fi

if [ ! -d data/airflow/.git ]; then
  git clone -q --filter=blob:none --no-checkout --shallow-since=2025-05-01 \
    https://github.com/apache/airflow.git data/airflow
  # Cone mode: the listed directories plus the files directly in their parents, as in v1.
  git -C data/airflow sparse-checkout set --cone \
    $(for s in $SCOPES; do echo "$SRC/$s"; done) airflow-core/docs/core-concepts
  git -C data/airflow checkout -q "$COMMIT"
fi

if [ ! -d data/index ]; then
  .venv/bin/reposcout ingest data/airflow
  .venv/bin/reposcout ingest-prs data/airflow --rev "$COMMIT" \
    $(for s in $SCOPES; do echo "-p $SRC/$s"; done) -p airflow-core/docs/core-concepts
fi

# Answers go to the real API with the user's key. The judge strips ANTHROPIC_* before it
# starts the Claude Code CLI, so judging stays on the Claude subscription.
export ANTHROPIC_API_KEY="$KEY" ANTHROPIC_BASE_URL=https://api.anthropic.com
mkdir -p results
for mode in rag agent; do
  .venv/bin/reposcout eval-answers data/airflow --dataset "evals/$DATASET.jsonl" --mode "$mode" \
    > "results/eval-$mode.log" 2>&1 &
done
wait
tail -n 25 results/eval-rag.log results/eval-agent.log
