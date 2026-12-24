import { CIRows, type CIRow } from "../charts";
import { Loading, Page, Tile } from "../components";
import { AGENT, ciText, fmt, useData, link } from "../lib";
import type { Answers, Meta, Retrieval } from "../types";

const SHORT: Record<string, string> = {
  cited_gold_file: "Cited a gold file", abstained: "Abstained (↓ better)", fully_correct: "Fully correct", faithful: "Faithful to sources",
};

/** The four proportion metrics as CI rows, in percentage points (agent minus RAG). */
export function rateRows(a: Answers): CIRow[] {
  return a.metrics.filter((m) => m.key !== "mean_correctness").map((m) => ({
    key: m.key, label: SHORT[m.key] ?? m.label,
    v: m.diff, lo: m.lo, hi: m.hi, color: AGENT,
    detail: <div className="muted">RAG {fmt.pct(m.rag, 0)} → agent {fmt.pct(m.agent, 0)} · agent ahead on {m.wins}, behind on {m.losses}</div>,
  }));
}
export const ptsAxis = (v: number) => fmt.pts(v);

/** The codebase's short name, e.g. "Airflow". */
const short = (m: Meta) => (m.codebase ?? "Apache Airflow").replace(/^Apache /, "");

export default function Overview() {
  const meta = useData<Meta>("meta").data;
  const ans = useData<Answers>("answers");
  const ret = useData<Retrieval>("retrieval").data;
  const a = ans.data;
  if (!meta || !a || !ret) return <Loading error={ans.error} />;
  const m = Object.fromEntries(a.metrics.map((x) => [x.key, x]));
  const hybrid = ret.configs.find((c) => c.key === ret.default)!;
  const vector = ret.configs.find((c) => c.key === "vector");
  const corr = m.mean_correctness, cited = m.cited_gold_file, abst = m.abstained;

  return (
    <Page title="RepoScout"
          lede={<>Agentic RAG over the {meta.codebase ?? "Apache Airflow"} codebase, docs and merged PRs. It answers developer questions with{" "}
            <code>file:line</code> citations that link to GitHub at the indexed commit, and it is measured on{" "}
            {meta.n_questions} questions built from real {short(meta)} bug fixes.</>}>
      <div className="grid g4">
        <Tile label="Mean correctness (0–2)" value={<>{fmt.n(corr.rag, 2)} → {fmt.n(corr.agent, 2)}</>}
              sub={<>Agent vs single-shot RAG: {ciText(corr, (v) => fmt.signed(v, 2))}, 95% CI</>} />
        <Tile label="Cited a file the fix changed" value={<>{fmt.pct(cited.rag, 0)} → {fmt.pct(cited.agent, 0)}</>}
              sub={<>{fmt.pts(cited.diff)} pts, CI [{fmt.pts(cited.lo)}, {fmt.pts(cited.hi)}]</>} />
        <Tile label="Abstained" value={<>{fmt.pct(abst.rag, 0)} → {fmt.pct(abst.agent, 0)}</>}
              sub={<>{fmt.pts(abst.diff)} pts, CI [{fmt.pts(abst.lo)}, {fmt.pts(abst.hi)}]: answers more questions</>} />
        <Tile label="Hybrid retrieval recall@5" value={fmt.pct(hybrid.all["recall@5"], 1)}
              sub={<>vector + BM25 with RRF; MRR@10 {vector ? `${vector.all["mrr@10"].toFixed(2)} → ` : ""}{hybrid.all["mrr@10"].toFixed(2)} vs vector only</>} />
      </div>

      <div className="card section">
        <div className="cardhead">
          <h2>Agent vs single-shot RAG</h2>
          <a className="muted small" href={link("agent")}>Details →</a>
        </div>
        <CIRows rows={rateRows(a)} f={ptsAxis} label="Agent minus RAG, percentage points (filled dot = interval excludes 0)" />
        <div className="muted small">
          {a.n} paired questions, both on {meta.answer_model} over the same hybrid index; paired bootstrap, {a.n_boot.toLocaleString()} resamples.
        </div>
      </div>

      <div className="grid g2 section">
        <div className="card">
          <h2>How it works</h2>
          <ol className="explain steps">
            <li><b>AST chunking.</b> Python is split per function or class with exact line ranges; docs by heading.</li>
            <li><b>Hybrid search.</b> BM25 (identifier-aware tokens) and bge-small vectors, fused with reciprocal rank fusion.</li>
            <li><b>LangGraph agent</b> with 5 tools: <code>search_code</code>, <code>search_docs</code>, <code>search_prs</code>, <code>read_file</code>, <code>find_symbol</code>.</li>
            <li><b>Verify node.</b> Rejects citations no tool returned and <code>identifiers</code> not in the cited sources; one retry.</li>
            <li><b>Budget guardrails.</b> At most 6 rounds, 15 tool calls, 120K input tokens and 120 s per question.</li>
            <li><b>Leakage-free eval.</b> Each question comes from a real fix; its gold files are what the fix changed, and retrieval hides PRs merged on or after it.</li>
          </ol>
        </div>
        <div className="card">
          <h2>Honest limits</h2>
          <ul className="explain steps">
            <li><b>Fully correct answers are not significantly more common</b> ({fmt.pct(m.fully_correct.rag, 0)} → {fmt.pct(m.fully_correct.agent, 0)},
              CI [{fmt.pts(m.fully_correct.lo)}, {fmt.pts(m.fully_correct.hi)}] pts). The extra answers are mostly partly right.</li>
            <li><b>{m.faithful.hi < 0 ? "Faithfulness drops" : "Faithfulness is not better"}</b> ({fmt.pct(m.faithful.rag, 0)} → {fmt.pct(m.faithful.agent, 0)},
              CI [{fmt.pts(m.faithful.lo)}, {fmt.pts(m.faithful.hi)}] pts); the verify step checks identifiers, not claims.</li>
            <li><b>{(a.agent.cost_per_answer_usd / a.rag.cost_per_answer_usd).toFixed(1)}× the cost</b> ({fmt.usd(a.rag.cost_per_answer_usd)} → {fmt.usd(a.agent.cost_per_answer_usd)} per answer)
              and <b>{(a.agent.p50_latency_ms / a.rag.p50_latency_ms).toFixed(1)}× the latency</b> ({fmt.ms(a.rag.p50_latency_ms)} → {fmt.ms(a.agent.p50_latency_ms)} p50).</li>
            <li>{meta.n_questions} questions and one LLM judge (spot-checked by hand on 10). Small gaps are noise.</li>
          </ul>
        </div>
      </div>

      <div className="muted small section">
        {short(meta)} <code>{meta.commit_short}</code> · {meta.index.chunks.toLocaleString()} chunks ({meta.index.code_chunks.toLocaleString()} code,{" "}
        {meta.index.doc_chunks.toLocaleString()} doc) + {meta.index.prs.toLocaleString()} PRs · questions from fixes merged {fmt.date(meta.date_range?.[0])} to {fmt.date(meta.date_range?.[1])} ·
        judge {meta.judge} · exported {fmt.time(meta.generated_at)}.
      </div>
    </Page>
  );
}
