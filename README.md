# RepoScout

Agentic RAG over large Python codebases (Apache Airflow, pandas), their docs and issues. It answers developer
questions with `file:line` citations that link to GitHub at the indexed commit.

**[Eval dashboard →](https://czhang06.github.io/reposcout/)** retrieval ablation, agent vs
RAG with confidence intervals, and every question with both answers and the judge's reasoning.

**Status: week 3 of 5.** Ingestion of code, docs and merged PRs; hybrid search (vector +
BM25 with reciprocal rank fusion); a 300-question eval set built from real Airflow
fixes, with a retrieval ablation and paired-bootstrap significance tests; a LangGraph
agent that searches, reads and cites the code, with a citation-checking step and
guardrails. On all 300 questions, the agent beats single-shot RAG on correctness and on
finding the right file, with significance tested by paired bootstrap (results below).

For a step-by-step guide to the whole pipeline (indexing, answering, evaluating, and hand-checking the evals), see [docs/WORKFLOW.md](docs/WORKFLOW.md).

## Quick start

```bash
py -3.12 -m venv .venv
.venv/Scripts/pip install -e ".[local,dev]"
cp .env.example .env            # add ANTHROPIC_API_KEY to use `ask`

# Small index: a sparse checkout of Airflow (models package + core docs), as in eval set v1
git clone --depth 1 --filter=blob:none --sparse https://github.com/apache/airflow.git data/airflow
git -C data/airflow sparse-checkout set airflow-core/src/airflow/models airflow-core/docs/core-concepts
reposcout ingest data/airflow

git -C data/airflow fetch --filter=blob:none --shallow-since=2025-06-01 origin main
reposcout ingest-prs data/airflow -p airflow-core/src/airflow/models -p airflow-core/docs/core-concepts
# Full index for eval set v2 (16 airflow-core packages) + both answer evals in one go:
#   REPOSCOUT_ANTHROPIC_KEY=... scripts/run_answer_evals.sh

reposcout search "How are task instance notes loaded when clearing task instances?"
reposcout ask "What happens when a DagRun state is updated?"          # single-shot RAG
reposcout agent "What happens when a DagRun state is updated?" --trace  # LangGraph agent
uvicorn reposcout.api:app --reload      # POST /ask or POST /agent {"question": "..."}

reposcout eval-retrieval -s code -s doc  # retrieval ablation on evals/airflow_v2.jsonl -> results/
reposcout eval-answers data/airflow --limit 10             # agent, LLM-judged (see "Judging")
reposcout eval-answers data/airflow --limit 10 --mode rag  # single-shot baseline
reposcout export                         # results/ -> dashboard/public/data/*.json
cd dashboard && npm install && npm run dev   # the eval dashboard at http://localhost:5173
pytest
```

Postgres + pgvector instead of the local index: `docker compose up -d db`, then set
`REPOSCOUT_STORE=pg`.

## How it works

- **Chunking** (`ingest/code.py`, `ingest/docs.py`): Python is split with the stdlib `ast`
  module into one chunk per function or class. Large classes are split into methods,
  and functions over 80 lines are cut into overlapping 60-line windows, because the
  embedder only reads ~512 tokens. Markdown and reST are split by heading, with the
  heading path kept as context. Every chunk records an exact line range, and an
  ingest-time check against the source files confirms each range.
- **Incremental indexing**: chunk ids hash the location and the text, so re-running
  ingest embeds only chunks that changed.
- **PRs** (`ingest/prs.py`): Airflow squash-merges PRs, so each commit on `main` holds
  the PR title, number and description. Indexing reads them from git, not the GitHub
  API. Each PR chunk keeps its merge date.
- **Retrieval** (`retrieval/`): vector search (`BAAI/bge-small-en-v1.5`; exact cosine
  or pgvector HNSW) and BM25 keyword search, fused with reciprocal rank fusion. The BM25
  tokenizer splits identifiers (`clear_task_instances` -> clear, task, instances;
  `DagRun` -> dag, run) and stems plain words. An optional cross-encoder reranks the
  fused candidates. Each stage can be switched off for ablations.
- **Answering** (`rag.py`): the top-k chunks go to the model as numbered sources. Each
  `[n]` the model cites is mapped back to a GitHub link, and markers that point at no
  source are reported. Token usage and cost are recorded per query.
- **Agent** (`agent/`): a LangGraph state machine.

  ```
  START -> agent --tool calls--> tools -> agent ... --answer--> verify --ok--> END
                  \--budget spent--> finalize -> verify   verify --citation problems--> agent (once)
  ```

  - **Tools** (`agent/tools.py`): `search_code`, `search_docs`, `search_prs` (hybrid
    search limited to one source type), `read_file` (exact lines from the indexed
    checkout) and `find_symbol` (definitions and uses). Arguments are Pydantic-validated:
    a bad call, such as a `..` path or an empty query, returns an error to the model
    instead of crashing.
  - **Checkable citations**: every tool result is registered as a source with an id
    (`[S3]`) and an exact location. The `verify` node rejects an answer that cites an id
    no tool returned, cites nothing without saying it couldn't find the answer, or names
    a `backticked` identifier that isn't in the sources cited in that sentence. That
    last check catches invented function names. A failed answer goes back to the agent
    once with the reasons.
  - **Guardrails** (`Budget`): at most 6 tool rounds, 15 tool calls, 120K input tokens and
    120 s per question. When one runs out, `finalize` asks for an answer with no tools,
    and any tool calls left unrun get results so the conversation stays valid.
  - **Tracing**: every LLM call and tool call is logged with its timing, tokens and
    arguments. `--trace` prints the log and saves it as JSON; eval runs save one trace
    per question in `results/traces/`.
- **Models** (`llm.py`): `anthropic:claude-haiku-5-5` by default; `ollama:<model>` for
  local comparison runs.

## Evaluation

**Dataset** (`evals/airflow_v2.jsonl`, built by `evals/build_v2.py`): 300 questions, one
per merged Airflow bug fix since June 2025 that changed 1–3 source files across the
scheduler, models, serialization, Dag processing, executors, timetables, utils and the
REST and Execution APIs. It keeps the 82 questions of v1 (`evals/airflow_v1.jsonl`,
fixes in `airflow/models/` only) unchanged and adds 218, a seeded random sample of the
301 fixes left after dropping test-only, typo, typing, import, metric, UI-only and
refactor commits. Each question describes the behavior without naming the file; 82 of
the 300 mention a code symbol. The gold evidence is the set of files the fix changed,
read from `git show`, so it isn't anyone's judgment. Questions were drafted by Claude
from each fix's title and PR description.

**No leakage**: retrieval hides any PR merged on or after the question's date, so a
question can never retrieve its own fix. All 300 fix PRs are in the index, and a check
finds 0 of them visible to their own question.

**Retrieval ablation** (file-level; code and doc chunks only, 6,190 of them; CPU; files
in `results/retrieval-20261201-*`):

| Retrieval | Recall@5 | Recall@10 | Hit@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| vector only | 64.7% | 72.2% | 69.0% | 0.528 | 137 ms |
| BM25 only | 63.5% | 74.9% | 68.0% | 0.516 | 1 ms |
| **vector + BM25 (RRF)** | **70.6%** | **78.0%** | **75.0%** | **0.589** | 135 ms |
| + rerank, MiniLM-L6 | 65.9% | 76.4% | 70.3% | 0.480 | 1,476 ms |
| + rerank, bge-reranker-base | 65.2% | 78.3% | 70.3% | 0.454 | 8,377 ms |

**Which differences are real** (paired bootstrap over questions, 10,000 resamples,
`src/reposcout/evals/compare.py`):
- Hybrid vs vector only: recall@5 +5.9 pts, 95% CI [+2.2, +9.7]; MRR +0.061 [+0.028, +0.094].
- Hybrid vs BM25 only: recall@5 +7.1 pts [+3.2, +11.1]; MRR +0.073 [+0.035, +0.110].
- Both rerankers are worse than hybrid: MiniLM recall@5 −4.6 pts [−8.9, −0.4], MRR
  −0.109 [−0.146, −0.071]; bge recall@5 −5.3 pts [−9.7, −0.9], MRR −0.135 [−0.178, −0.092].
  Off-the-shelf cross-encoders trained on web search rank Airflow code worse than fusion,
  and cost 11–60× the latency.
- **Decision:** default to hybrid with no reranker.

On v1 (82 questions, models package only) hybrid beat vector only but tied BM25 and the
rerankers; with 300 questions every one of those gaps is clear of noise.

The agent searches PRs with a separate tool (`search_prs`); for RAG and the agent the
index also holds 2,066 merged PRs.

**Judging answers** (`src/reposcout/evals/answers.py`): an LLM judge grades each answer
against the real fix (PR title, description and files changed) for correctness (0–2),
faithfulness to its cited sources, and abstention. There are two backends:
- `claude-code:<model>` (default): runs the Claude Code CLI headlessly (`claude -p`,
  with no tools, no MCP servers and a JSON schema for the verdict) on a Claude
  subscription, so judging needs no API key. It uses the plan's usage limits, so it is
  for local runs, not CI.
- `anthropic:<model>` or `ollama:<model>`: through LangChain.

Generating the answers is the system under test, so it always uses
`REPOSCOUT_CHAT_MODEL`: Haiku through the API, or `ollama:<model>` for free.

**Agent vs single-shot RAG** (300 questions; both answer with Claude Haiku 5.5 over
the same hybrid index; Claude Sonnet judge through Claude Code; paired bootstrap with
10,000 resamples via `reposcout compare-answers`; files in `results/answers-20261201-*`):

| Metric | RAG | Agent | Difference [95% CI] |
|---|---|---|---|
| Mean correctness (0–2) | 1.10 | 1.25 | **+0.15 [+0.07, +0.23]** |
| Cited a file the real fix changed | 79% | 90% | **+11 pts [+7, +15]** |
| Abstained ("sources don't say") | 32% | 18% | **−14 pts [−20, −9]** |
| Fully correct (score 2) | 40% | 44% | +4 pts [−1, +9] |
| Faithful to cited sources | 88% | 87% | −1 pt [−6, +4] |
| p50 latency | 5.1 s | 9.4 s | |
| Cost per answer | $0.0010 | $0.0041 | |

Per question, the agent's grade is higher on 69, the same on 195 and lower on 36.
Agent behavior: 3.9 tool calls per question on average; 2% of questions hit the tool
budget; 11% ended with a citation issue the verify step could not get fixed.

The 218 new questions are harder than v1's 82 (mean correctness on them is 1.01 for RAG
and 1.17 for the agent, against 1.33 and 1.49 on the v1 subset), so the overall
numbers are lower than on v1 while the gap between agent and RAG holds.

**Is the judge right?** I graded the agent's answers on a seeded random sample of 10
v1 questions myself, against each fix's diff, without seeing the judge's grades
(`reposcout review`). The judge matched my grade exactly on **8 of 10** and was
within one point on **all 10**. The two disagreements went in opposite directions
(one higher, one lower), so there's no sign of a lenient or harsh bias. All 10
questions passed my fairness check: answerable, not leaking the answer, and correct
gold files. With n=10 this is a sanity check, not a precise agreement rate: the 95%
Wilson interval for 8/10 is roughly 49–94%. Labels are in `evals/spot_check_v1.json`.

What this shows:
- **The agent finds the right code more often and answers more questions.** That
  costs about 4× the money and 2× the latency.
- **It does not yet produce significantly more fully correct answers** (+4 pts, interval
  touches 0). The extra answers are mostly partly right.
- **Faithfulness is the same** (88% vs 87%). On v1 the agent looked 7 pts less faithful;
  with 300 questions that gap is gone. The verify step still flags only 3 of the 38 agent
  answers the judge marked unfaithful: it catches invented identifiers and bad citation
  ids, not wrong claims about what the code does. Checking claims against their cited
  sources is the next thing to add.

**Bugs found while running this eval, all fixed:**
- `read_file` output was cut to 1,800 characters, so the agent saw about 45 of the
  lines it asked for and filled the gap by guessing. On a 10-question run, faithfulness
  went from 6/10 to 9/10 after the fix.
- The judge now grades against exactly the text the agent was shown.
- The forced final answer called Claude without tools. Claude ties its thinking
  blocks to the tools list, so that request failed with a 400. It now keeps the
  same tools and sets `tool_choice: none`.
- Ollama silently cut prompts to its 4,096-token default context. RepoScout now sets 12K.

## Dashboard

`dashboard/` is a static React + Vite site (d3 for the charts) published to GitHub Pages by
`.github/workflows/pages.yml` on every push to `main`. It reads only the JSON snapshot in
`dashboard/public/data/`, which `reposcout export` (`src/reposcout/export.py`) builds from the
tracked files in `results/` and `evals/`, so re-run the export and commit the snapshot
whenever `results/` changes. Agent citation links and tool-call timelines come from the local
traces in `results/traces/` (gitignored); the export includes them only when they exist.

## Indexing measurements

Sample: Airflow `d099acc`, the 16 airflow-core packages the eval covers plus the
core-concepts docs (sparse checkout in cone mode, see `scripts/run_answer_evals.sh`).
6,190 chunks (4,742 code, 1,448 doc) and 2,066 merged PRs.

| Step | Result |
|---|---|
| Chunking | 0.8 s |
| Embedding code and docs, bge-small, CPU (4 cores) | 450 s |
| Embedding 2,066 PRs | 114 s |
| Re-ingest with no changes | 0 chunks re-embedded |

## Roadmap

1. ~~Ingestion, vector RAG, CLI, API~~
2. ~~Hybrid search, reranker, PR ingestion, eval set v1, retrieval ablation~~
3. ~~LangGraph agent with tools, citation verification, guardrails, JSON tracing; agent
   vs RAG eval~~. Next: check claims against their cited sources, not just identifiers.
4. Local vs hosted model comparison, streaming API and UI, CI smoke eval
5. Deployed demo, results table, MCP server
