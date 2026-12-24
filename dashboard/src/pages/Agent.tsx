import { CIRows, DotStrip, HBars, StackBars } from "../charts";
import { Legend, Loading, Page, Tile } from "../components";
import { AGENT, GRADE, GRADE_NAME, RAG, codebase, fmt, go, useData } from "../lib";
import type { Answers, Question } from "../types";
import { ptsAxis, rateRows } from "./Overview";

const STOP: Record<string, string> = {
  answered: "Answered and passed verify", unverified: "Citation issue left after the retry",
  max_rounds: "Hit the 6-round budget", max_input_tokens: "Hit the 120K-token budget", max_tool_calls: "Hit the tool-call budget", timeout: "Hit the 120 s budget",
};

const BUGS = [
  <><code>read_file</code> output was cut to 1,800 characters, so the agent saw about 45 of the lines it asked for and filled the gap by guessing.
    On a 10-question run, faithfulness went from 6/10 to 9/10 after the fix.</>,
  <>The judge now grades against exactly the text the agent was shown.</>,
  <>The forced final answer called Claude without tools. Claude ties its thinking blocks to the tools list, so that request failed with a 400.
    It now keeps the same tools and sets <code>tool_choice: none</code>.</>,
  <>Ollama silently cut prompts to its 4,096-token default context. RepoScout now sets 12K.</>,
];

export default function Agent() {
  const { data: a, error } = useData<Answers>("answers");
  const qs = useData<Question[]>("questions").data;
  if (!a) return <Loading error={error} />;
  const corr = a.metrics.find((m) => m.key === "mean_correctness")!;
  const unfaithful = qs?.filter((q) => !q.agent.faithful) ?? null;
  const h = a.head_to_head;
  const hist = Object.entries(a.agent.tool_calls_hist).map(([k, v]) => [+k, v] as const).sort((x, y) => x[0] - y[0]);
  const stops = Object.entries(a.agent.stop_reasons).sort((x, y) => y[1] - x[1]);

  return (
    <Page title="Agent vs single-shot RAG"
          lede={<>Both answer the same {a.n} questions with the same model over the same hybrid index. RAG gets the top 8 chunks once; the agent
            searches, reads and cites in a loop. An LLM judge ({a.judge}) grades each answer against the real fix. Differences are agent minus RAG,
            with paired-bootstrap 95% intervals.</>}>
      <div className="grid g2">
        <div className="card">
          <h2>Rates <span className="muted small">(percentage points)</span></h2>
          <CIRows rows={rateRows(a)} f={ptsAxis} label="agent minus RAG, pts (filled dot = interval excludes 0)" />
        </div>
        <div className="card">
          <h2>Mean correctness <span className="muted small">(0–2 scale)</span></h2>
          <CIRows rows={[{ key: "c", label: "Mean correctness", v: corr.diff, lo: corr.lo, hi: corr.hi, color: AGENT,
            detail: <div className="muted">RAG {fmt.n(corr.rag, 2)} → agent {fmt.n(corr.agent, 2)}</div> }]}
                  f={(v) => fmt.signed(v, 2)} label="agent minus RAG, grade points" />
          <div className="sublabel">Grade distribution</div>
          <StackBars rows={[{ key: "rag", label: "RAG", parts: a.rag.grades }, { key: "agent", label: "Agent", parts: a.agent.grades }]}
                     colors={GRADE} names={GRADE_NAME} />
          <Legend items={GRADE_NAME.map((n, i) => ({ label: n, color: GRADE[i] }))} />
        </div>
      </div>

      <div className="card section">
        <h2>All metrics</h2>
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Metrics table (scrolls sideways on small screens)">
          <table className="t">
            <thead><tr><th>Metric</th><th className="num">RAG</th><th className="num">Agent</th><th className="num">Difference</th><th className="num">95% CI</th>
              <th className="num">Agent ahead / behind</th><th>Verdict</th></tr></thead>
            <tbody>
              {a.metrics.map((m) => {
                const f = m.key === "mean_correctness" ? (v: number) => fmt.signed(v, 2) : (v: number) => `${fmt.pts(v)} pts`;
                const val = m.key === "mean_correctness" ? (v: number) => fmt.n(v, 2) : (v: number) => fmt.pct(v, 0);
                return (
                  <tr key={m.key}>
                    <td>{m.label}</td><td className="num">{val(m.rag)}</td><td className="num">{val(m.agent)}</td>
                    <td className="num">{m.significant ? <b>{f(m.diff)}</b> : f(m.diff)}</td>
                    <td className="num">[{f(m.lo).replace(" pts", "")}, {f(m.hi).replace(" pts", "")}]</td>
                    <td className="num">{m.wins} / {m.losses}</td>
                    <td className={m.significant ? "" : "muted"}>{m.significant ? (m.key === "abstained" ? "Fewer abstentions" : "Real difference") : "Not significant"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid g4 section">
        <Tile label="Head to head (correctness)" value={<>{h.agent_better} · {h.tie} · {h.rag_better}</>}
              sub="agent better · tie · RAG better, per question" />
        <Tile label="p50 latency" value={<>{fmt.ms(a.rag.p50_latency_ms)} → {fmt.ms(a.agent.p50_latency_ms)}</>}
              sub={`${(a.agent.p50_latency_ms / a.rag.p50_latency_ms).toFixed(1)}× slower`} />
        <Tile label="Cost per answer" value={<>{fmt.usd(a.rag.cost_per_answer_usd)} → {fmt.usd(a.agent.cost_per_answer_usd)}</>}
              sub={`${(a.agent.cost_per_answer_usd / a.rag.cost_per_answer_usd).toFixed(1)}× the cost; ${fmt.usd(a.agent.total_cost_usd, 2)} for all ${a.n}`} />
        <Tile label="Tool calls per question" value={fmt.n(a.agent.mean_tool_calls, 1)}
              sub={`${fmt.pct(a.agent.hit_budget, 0)} hit the budget · ${fmt.pct(a.agent.unverified, 0)} left a citation issue unresolved`} />
      </div>

      <div className="card section">
        <h2>Latency per answer <span className="muted small">(log scale; each dot is one question)</span></h2>
        {qs ? (
          <DotStrip rows={[
            { key: "rag", label: "RAG", color: RAG, median: a.rag.p50_latency_ms, points: qs.map((q) => ({ id: q.id, v: q.rag.latency_ms })) },
            { key: "agent", label: "Agent", color: AGENT, median: a.agent.p50_latency_ms, points: qs.map((q) => ({ id: q.id, v: q.agent.latency_ms })) },
          ]} f={fmt.ms} label="seconds per answer, including model calls" onPick={(id) => go(`q/${id}`)} />
        ) : <div className="skeleton" style={{ height: 150 }} />}
      </div>

      <div className="grid g2 section">
        <div className="card">
          <h2>Agent behavior</h2>
          <div className="sublabel">Tool calls per question</div>
          <HBars rows={hist.map(([k, v]) => ({ key: String(k), label: `${k} call${k === 1 ? "" : "s"}`, v, color: AGENT }))}
                 f={(v) => String(Math.round(v))} label="questions" height={24} />
          <div className="sublabel">How each run ended</div>
          <table className="t"><tbody>
            {stops.map(([k, v]) => <tr key={k}><td>{STOP[k] ?? k}</td><td className="num">{v}</td><td className="num muted">{fmt.pct(v / a.n, 0)}</td></tr>)}
          </tbody></table>
        </div>
        {!codebase() && <div className="card">
          <h2>Bugs found while running this eval <span className="muted small">(all fixed)</span></h2>
          <ul className="explain steps">{BUGS.map((b, i) => <li key={i}>{b}</li>)}</ul>
          <div className="notice" style={{ marginTop: 16, marginBottom: 0 }}>
            {unfaithful != null ? <>Of the {unfaithful.length} agent answers the judge marked unfaithful, the verify step flagged only{" "}
              {unfaithful.filter((q) => q.agent.issues_left > 0).length}. </> : null}
            It catches invented identifiers and bad citation ids, not wrong claims about what the code does. Checking claims against their
            cited sources is next.
          </div>
        </div>}
      </div>
      <div className="muted small section">Sources: <code>results/{a.sources.rag}</code> (RAG), <code>results/{a.sources.agent}</code> (agent).</div>
    </Page>
  );
}
