# Claim check in the verify step: decision log

Started 2026-12-25, 2:00 AM ET, overnight, on branch `agent/claim-check` (from main `50884e1`).
Charles asked for it after the pandas run, where the agent was less faithful to its cited
sources than single-shot RAG (56% vs 72%, −16 pts [−23, −9]); on Airflow they tied (87% vs 88%).
Rules carried over from the second-codebase brief: work on a branch, open a PR, don't merge;
API spend is real money, so pilot first and log the spend; no AI attribution in commits.

## Plan
1. Add a model-based claim check to the verify node, off by default (published runs unchanged).
2. Pilot: 20 pandas questions with the check. Measure cost, look at what it flags.
3. Full runs: 300 pandas, then 300 Airflow, mode `agent-claims`.
4. Compare against the published agent runs (paired bootstrap), report, open a PR.
5. Update resume-kit `projects/reposcout.md`.

If the Claude usage limit stops work (resets 3:40 AM ET), a scheduled task resumes at 4:00 AM ET
and continues from the first unfinished step here.

## Decisions
1. **What the check does.** After `check_answer` passes, one extra call to the answer model
   (Haiku) gets the answer plus the text of the sources it cites, as the agent saw them, and
   returns JSON listing claims those sources don't support (`src/reposcout/agent/claims.py`).
   If it lists any, the verify node sends them back to the agent, which can read more, cite a
   source that shows the claim, drop it, or say it isn't shown. Same single retry as the existing
   citation check. Why: the existing check is mechanical (real ids, identifiers present), and the
   judge's pandas reasons were about claims that cite the right file but say more than it shows.
2. **Only cited sources, not everything the agent saw.** The judge grades against all sources the
   agent saw; the checker is stricter and holds each claim to what the answer cites, which is the
   agent's own prompt rule. Risk: it may push the agent to drop claims that an uncited source
   supports. Watch correctness, not just faithfulness.
3. **Runs only when a retry is still possible**, and only after the citation check passes. No
   second check after the retry: it would cost a call with nothing left to fix. So `issues_left`
   counts only mechanical issues; the judge measures whether the retry worked.
4. **Fails open.** An unreadable checker reply passes the answer (logged as `skipped`).
5. **Same model as the agent** (claude-haiku-5-5), so the answer cost includes the check. A
   stronger checker would cost more per answer; try Haiku first.
6. **Baselines: the published agent runs**, not fresh ones: pandas
   `results/v2-pandas/answers-20261225-021228.json`, Airflow `results/answers-20261201-140617.json`.
   Same code apart from the check, same models, judge and questions, so paired differences are
   fair, though they include run-to-run noise. For scale: two plain agent runs on the same 20
   pandas questions (the pilots) gave faithful 50% vs 60% and correctness 1.40 vs 1.35. A fresh
   baseline would cost ~$1.20 per codebase; not worth it unless the result is borderline.
7. **Caveat to report:** the checker targets the same property the judge grades (faithfulness),
   with a different model (Haiku checks, Sonnet judges). A gain partly measures agreement with the
   judge's standard; correctness and abstention show whether answers got better or just shorter.
8. **Budget: $6 cap for this work, stop at $5.50.** Plain agent runs cost $1.20 per 300; the check
   adds one call per answer plus some retries. The pilot sets the projection.
9. **Code and tests.** `claim_check` setting (`REPOSCOUT_CLAIM_CHECK`, default off), `--claim-check`
   on `reposcout agent`, eval mode `agent-claims` (own checkpoint file; export still picks the plain
   `agent` run, so the dashboard is unchanged). `tests/test_claims.py`: 7 tests. `pytest`: 71 passed.

10. **3:05 AM — Pilot 1 stopped after 11 questions; two design fixes.** (Answers kept in
    `results/claims-pandas/pilot1/`, not used for results.)
    - The claim check ran on only 4 of 10 answers: the existing citation check failed first on
      the other 6 (often on literal identifiers like `skipna=True` not appearing verbatim),
      which used the only retry. Now the claim check runs on the first pass whatever the
      citation check found, and both lists go back to the agent in one retry. It adds one
      cheap call per answer (1.5K-4.4K input tokens so far, about $0.0003).
    - `[S19, S20]`-style citations: the checker only read `[S19]` brackets, so it was told
      grouped sources weren't provided. `claims.cited_ids` now reads both forms.
    - On those 10 questions, faithful 40% vs 60% for the published run on the same questions,
      correctness 1.4 vs 1.1. Too few to read anything into.
11. **Pre-existing measurement gap (not fixed, published numbers unchanged).** The agent's
    citation parser (`graph._SID`) also ignores grouped `[Sa, Sb]` citations, for the citation
    check and for "cited a gold file". It affects 19/300 pandas and 8/300 Airflow agent answers
    (0 RAG answers: RAG cites `[n]`). It can only lower the agent's measured citation rate, so
    the published agent-over-RAG citation gains are, if anything, understated. Kept as is so the
    new runs are scored exactly like their baselines; worth fixing in a separate change.

12. **3:25 AM — Pilot 2 (20 pandas questions, fixed design):** faithful 65% (three plain agent
    runs on the same questions: 60%, 50%, 60%); correctness 1.15 (plain: 1.35, 1.40, 1.35);
    abstained 30% (plain 25%); cited a gold file 95% (plain 100%). $0.0067 per answer (plain
    $0.0044, 1.5x); p50 latency 22 s (plain 12 s); 8/20 still unverified after the retry. Reading
    the answers whose correctness fell: the agent mostly met the feedback by hedging ("the sources
    don't show...") rather than finding the missing evidence, which the judge scores as partial
    or abstaining. So the likely trade is faithfulness for correctness; 20 questions can't size it.
    **Decision: run the full 300 on both codebases with this design, unchanged**, to measure the
    trade with real power rather than tune on the eval questions. Projection: pandas $1.87 more
    (the pilot's 20 are reused), Airflow about $2.00, total spend about $4.10 with the pilots,
    under the $5.50 stop. Both run in parallel overnight; a watcher kills them past $5.50. No
    fresh plain baselines (would add $2.40 and pass the cap); comparisons are against the
    published runs, as planned in decision 6.

## Spend
| Step | Questions | API spend |
|---|---|---|
| Pilot 1 (stopped, design fixed) | 11 | $0.059 |
| Pilot 2 | 20 | $0.133 |
