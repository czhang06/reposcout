import { Ext, Grade, Loading } from "../components";
import { airflowCommit, airflowFile, airflowPr, fmt, shortPath, useData, link } from "../lib";
import { Markdown } from "../md";
import type { AgentRow, AnswerRow, Meta, Question, Step } from "../types";
import { outcome } from "./Questions";

function Flags({ a }: { a: AnswerRow }) {
  return (
    <div className="flags">
      <span className={`pill ${a.faithful ? "" : "warn"}`}>{a.faithful ? "faithful" : "unfaithful"}</span>
      {a.abstained && <span className="pill">abstained</span>}
      <span className="pill">{a.cited_gold_file ? "cited a gold file" : "missed the gold files"}</span>
      <span className="pill">{fmt.ms(a.latency_ms)} · {fmt.usd(a.answer_cost_usd)}</span>
    </div>
  );
}

function AnswerCard({ title, a, children }: { title: string; a: AnswerRow | AgentRow; children?: React.ReactNode }) {
  const cites = "citations" in a ? a.citations : null;
  return (
    <div className="card answer">
      <div className="cardhead"><h2>{title}</h2><span className="small">judge grade <Grade g={a.correctness} /></span></div>
      <Flags a={a} />
      <Markdown text={a.answer} citations={cites} />
      <div className="judge">
        <div className="sublabel">Judge's reasoning</div>
        <div className="explain" style={{ marginTop: 0 }}><Markdown text={a.judge_reasoning} /></div>
      </div>
      {children}
    </div>
  );
}

const argText = (args: Record<string, unknown> | undefined) =>
  args ? Object.entries(args).map(([k, v]) => `${k}=${typeof v === "string" ? JSON.stringify(v) : String(v)}`).join(", ") : "";

function Timeline({ steps }: { steps: Step[] }) {
  return (
    <ol className="timeline">
      {steps.map((s, i) => (
        <li key={i} className={s.node}>
          <span className="t muted mono">{fmt.ms(s.t_ms)}</span>
          {s.node === "tool" ? (
            <span><code>{s.tool}</code>(<span className="mono small">{argText(s.args)}</span>){" "}
              <span className="muted">{s.error ? `error: ${s.error}` : `${s.results ?? 0} results`}</span></span>
          ) : s.node === "verify" ? (
            <span>verify: {s.issues?.length ? <span className="warn-text">{s.issues.join("; ")}</span> : <span className="muted">passed</span>}</span>
          ) : (
            <span>{s.node === "finalize" ? `finalize (${s.reason ?? "budget"})` : "model call"}{" "}
              <span className="muted">{fmt.ms(s.ms)} · {s.input_tokens?.toLocaleString()} in / {s.output_tokens?.toLocaleString()} out</span></span>
          )}
        </li>
      ))}
    </ol>
  );
}

export default function QuestionPage({ id }: { id: string }) {
  const { data, error } = useData<Question[]>("questions");
  const meta = useData<Meta>("meta").data;
  if (!data || !meta) return <Loading error={error} />;
  const i = data.findIndex((q) => q.id === id);
  const q = data[i];
  if (!q) return <div className="empty">No question {id}. <a className="link-quiet" href={link("questions")}>All questions</a></div>;
  const base = meta.airflow_url;
  const prev = data[i - 1], next = data[i + 1];
  const ag = q.agent;

  return (
    <div className="page detail">
      <div className="crumbs">
        <a className="back" href={link("questions")}>← All questions</a>
        <span className="spacer" />
        {prev && <a className="back" href={link(`q/${prev.id}`)}>← {prev.id}</a>}
        {next && <a className="back" href={link(`q/${next.id}`)}>{next.id} →</a>}
      </div>
      <div className="muted small mono" style={{ marginTop: 14 }}>{q.id} · {outcome(q)}{q.mentions_symbol ? " · mentions a symbol" : ""}</div>
      <h1 className="qtitle">{q.question}</h1>

      <div className="grid g2 section-sm">
        <div className="card">
          <h2>The real fix</h2>
          <div>{q.title}</div>
          <div className="small muted" style={{ marginTop: 6 }}>
            {q.pr && <><Ext href={airflowPr(base, q.pr)}>PR #{q.pr}</Ext> · </>}
            <Ext href={airflowCommit(base, q.commit)}>commit {q.commit.slice(0, 7)}</Ext> · merged {fmt.date(q.date)}
          </div>
          <div className="sublabel">Gold files (what the fix changed)</div>
          <ul className="files">{q.gold_files.map((f) => <li key={f}><Ext href={airflowFile(base, q.commit, f)}><code>{shortPath(f)}</code></Ext></li>)}</ul>
        </div>
        <div className="card">
          <h2>What hybrid search returned</h2>
          <div className="small muted">Files of the top 5 chunks (RAG answers from the top 8).{" "}
            {q.retrieval["recall@5"] != null && <>Recall@5 {fmt.pct(q.retrieval["recall@5"], 0)}.</>}</div>
          <ol className="files">
            {q.retrieval.top5.map((f) => (
              <li key={f.path}><Ext href={airflowFile(base, meta.commit, f.path)}><code>{shortPath(f.path)}</code></Ext>
                {f.gold && <span className="pill good">gold</span>}</li>
            ))}
          </ol>
        </div>
      </div>

      <div className="grid g2 section-sm answers">
        <AnswerCard title="Single-shot RAG" a={q.rag} />
        <AnswerCard title="Agent" a={ag}>
          <div className="small muted" style={{ marginTop: 12 }}>
            {ag.tool_calls} tool calls in {ag.rounds} rounds · {ag.input_tokens.toLocaleString()} input tokens · ended: {ag.stop_reason}
            {ag.issues_left > 0 && <> · {ag.issues_left} citation issue{ag.issues_left > 1 ? "s" : ""} left</>}
          </div>
          {ag.citations ? (
            <>
              <div className="sublabel">Citations</div>
              <ul className="files">
                {ag.citations.map((c) => (
                  <li key={c.sid}><span className="cite">{c.sid}</span>{" "}
                    {c.url ? <Ext href={c.url}><code>{shortPath(c.location)}</code></Ext> : <code>{shortPath(c.location)}</code>}
                    <span className="muted small"> {c.kind}</span></li>
                ))}
              </ul>
            </>
          ) : null}
          {ag.steps ? (<><div className="sublabel">Tool-call timeline</div><Timeline steps={ag.steps} /></>) : null}
          {!ag.citations && !ag.steps && (
            <div className="muted small" style={{ marginTop: 12 }}>
              Citation links and the tool-call timeline come from local agent traces, which aren't in this snapshot.
            </div>
          )}
        </AnswerCard>
      </div>
    </div>
  );
}
