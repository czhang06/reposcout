# Second-codebase replication: decision log

Goal: check whether the v2 Airflow findings (hybrid > vector-only retrieval; rerankers hurt;
agent > single-shot RAG on gold-file citation and correctness at ~4x cost) hold on a
second, unrelated Python codebase. Same pipeline, models, prompts, judge and statistics.
Times are ET, Dec 24 2026.

## Decisions

1. **2:20 PM — Prompts name the project through a setting.** The RAG, agent and judge
   prompts and two tool descriptions said "Apache Airflow". Added `project_name`,
   `project_short` and `example_path` settings (`REPOSCOUT_PROJECT_*`,
   `REPOSCOUT_EXAMPLE_PATH`) and `reposcout/project.py:localize`, which swaps only those
   names. With the defaults every prompt is byte-for-byte unchanged (tested), so the
   Airflow results are untouched. RAG citation links now use `REPOSCOUT_GITHUB_REPO`
   instead of a hardcoded `apache/airflow` (links only; scores don't use them).
