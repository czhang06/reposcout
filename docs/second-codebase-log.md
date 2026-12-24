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

2. **2:30 PM — Codebase: pandas-dev/pandas.** Compared pydantic and pandas (cloned both).
   pydantic: 55 source files and only ~300 loosely matching fix commits since its v2
   rewrite, likely ~230 after dropping non-behavioral ones. pandas: 304 non-test `.py`
   source files and **1,201** merged fixes since July 2024 whose title starts with `BUG:`
   or `REGR:` and that changed 1–3 non-test `.py` files. pandas labels fixes itself, so the
   questions can be a seeded random sample with no judgment calls about what counts as a
   bug fix, and it is a data-analysis library: unrelated to Airflow in domain and style.
   BSD-3 license, squash-merged PRs with `(#NNNNN)` titles like Airflow, so PR ingestion
   works unchanged. httpx (too few fixes), scikit-learn (fine, but no fix-labelling
   convention) and Prefect (same domain as Airflow) were not picked.
3. **2:30 PM — Leakage: pandas' release notes stay out of the index.**
   `doc/source/whatsnew/*.rst` lists every fix ("Bug in X where Y"). Indexed at HEAD, it
   would hand each question its own answer regardless of the PR date filter, so the index
   takes `doc/source/user_guide/` and `doc/source/getting_started/` but not `whatsnew/`.
   Airflow's index had no changelog in it, so this keeps the two comparable.
4. **2:45 PM — Question set: 300 questions, `evals/pandas_v2.jsonl`.** Same rules as v2,
   written down in `evals/build_pandas_v2.py`: `BUG:`/`REGR:` commits on main since
   2024-07-01 with a PR number that changed 1–3 non-test source files under `pandas/`,
   all `.py` (fixes that also change Cython or C files are left out, because those files
   aren't indexed, so their gold evidence would be incomplete) and all present at the
   indexed commit `cf335f5` (pandas main, Dec 24 2026). 1,118 fixes qualify; a seeded
   random sample (`random.Random(2026)`) picks 300. Gold files come from `git show`.
   Questions were drafted by four parallel Claude subagents from each fix's title and PR
   description with v2's style rules (ask about the behavior, never name the file), then
   I read all 300 against their titles. One was rewritten: "BUG: fix to #62205" gave the
   drafter nothing to go on, so I read the diff (json_normalize ignored `record_prefix`
   without a `record_path`). Public API names in questions (`boxplot`, `quantile`) were
   kept, as v2 kept Airflow API names.
5. **2:45 PM — Index scope.** `pandas/` without `pandas/tests/` (304 `.py` files) plus
   `doc/source/user_guide` and `doc/source/getting_started`, at `cf335f5`, in its own
   index directory (`REPOSCOUT_INDEX_DIR=data/index-pandas`). Merged PRs since
   2024-06-01 that touched those paths are indexed for the agent's `search_prs`, as for
   Airflow. Cython (`.pyx`) and C files aren't indexed by RepoScout, as before.
6. **3:25 PM — pandas index built:** 10,524 chunks (9,251 code, 1,273 doc) plus 4,438
   merged PRs; embedding took 820 s on 4 CPU cores (Airflow: 6,190 chunks, 450 s).
   **Leakage check (same as v2): all 300 fix PRs are in the index and 0 are visible to
   their own question.**
7. **3:25 PM — Retrieval ablation includes both rerankers.** They run locally on CPU and
   cost no API money, so the brief's budget condition is met. Same configs, candidates
   (30) and code+doc filter as the Airflow v2 ablation; results in `results/v2-pandas/`.
8. **3:25 PM — Answer evals run in a separate cloud session.** This session can't see
   the API key (the environment strips `ANTHROPIC_API_KEY`; the key is stored as
   `REPOSCOUT_ANTHROPIC_KEY`, which only fresh sessions load), so a worker session runs
   `scripts/run_pandas_evals.sh`: the 20-question pilot first, then the full run only
   after I check the pilot's cost against the $15 budget. The pilot is the first 20
   questions in file order (the newest fixes), not a random draw; it's for measuring
   cost, and the full run reuses its answers through the checkpoints.
9. **3:42 PM — Answer evals blocked; $0 spent.** The worker built its index, then every
   authenticated call to the Claude API returned 403 "Access restricted by network
   policy" (an unauthenticated call gets 401, so the host is reachable). Cloud sessions
   now refuse API keys that belong to a different organization than the session's own,
   and a Claude Console key counts as one, even Charles's. The same key worked here on
   Dec 1 for the Airflow v2 run, so the protection is newer than that run. It is a
   security setting, so I did not look for a way around it and did not try other keys.
   No answers were generated, so no API money was spent. The fix is Charles's call:
   run `scripts/run_pandas_evals.sh 20` (pilot) and then `scripts/run_pandas_evals.sh`
   on his own machine, where the key and the signed-in `claude` CLI both work.
   Everything that doesn't call the API (retrieval ablation, leakage check, dataset,
   dashboard support) continues here.
10. **4:40 PM — Retrieval results (pandas, 300 questions, code + doc chunks).**
    `results/v2-pandas/retrieval-20261224-204046.*`. Vector only 70.1% recall@5 / 0.612
    MRR@10; BM25 only 64.2% / 0.558; hybrid 68.8% / 0.604; MiniLM rerank 68.4% / 0.543;
    bge rerank 69.2% / 0.550. Paired bootstrap, 10,000 resamples: hybrid vs vector only
    recall@5 −1.3 pts [−4.7, +2.0], MRR −0.008 [−0.044, +0.029] (a tie, so the Airflow
    gain does **not** replicate); hybrid vs BM25 only +4.6 pts [+0.3, +8.9]; rerankers vs
    hybrid recall@5 −0.4 [−4.5, +3.6] and +0.4 [−3.7, +4.6] (no change), MRR −0.061
    [−0.099, −0.023] and −0.053 [−0.095, −0.011] (worse), at 11× and 72× hybrid's p50
    latency. A guess at why, not tested: pandas questions name API words like `merge`,
    `apply` or `astype` that appear in hundreds of pandas functions, so exact-token
    matching discriminates less than Airflow's rarer identifiers; BM25 alone is 6 pts
    below vector here, against 1 pt on Airflow.
11. **4:55 PM — Wrap-up.** PR #3 opened (not merged). resume-kit updated
    (`projects/reposcout.md`, `sources/reposcout-resume-notes.md` section 8) and pushed as
    `status: reposcout second-codebase eval`. Total API spend: **$0**. Open item: the pandas
    answer evals, which need to run outside cloud sessions (`scripts/run_pandas_evals.sh 20`,
    then without `20`).

## Summary
| Finding (Airflow v2) | pandas | Verdict |
|---|---|---|
| Hybrid beats vector-only, +5.9 pts recall@5 | −1.3 pts [−4.7, +2.0] | not replicated |
| Rerankers worse at 11–62× latency | MRR −0.06/−0.05 (significant), recall unchanged, 11–72× | partly replicated |
| Agent beats single-shot RAG (citation, correctness) at ~4× cost | not run (API key refused in cloud) | not tested yet |
12. **5:20 PM — Unblocked; full run started.** Charles turned on the setting that lets
    cloud sessions use API keys from other organizations, and a pilot session he started
    measured **$0.087 for 20 questions (both modes), projected $1.31 for 300**, well under
    the $15 budget. That session's results weren't committed (it was waiting on Charles),
    so a new worker reruns the pilot (about $0.09 again, so roughly $1.40 in all) to satisfy
    the runner's budget guard, then the full 300, and commits results plus the dashboard's
    pandas data. Pilot readout (20 newest questions, not a random draw): mean correctness
    RAG 0.80, agent 1.40.
