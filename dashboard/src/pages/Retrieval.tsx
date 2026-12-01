import { CIRows, HBars } from "../charts";
import { Loading, Page } from "../components";
import { AGENT, fmt, useSessionState, useData } from "../lib";
import type { Retrieval, Seg } from "../types";

const METRICS: [keyof Seg, string][] = [["recall@5", "Recall@5"], ["recall@10", "Recall@10"], ["hit@5", "Hit@5"], ["mrr@10", "MRR@10"]];
const SEGS: ["all" | "with_symbol" | "no_symbol", string][] = [["all", "All"], ["with_symbol", "Mentions a symbol"], ["no_symbol", "No symbol"]];
const isRate = (m: string) => m !== "mrr@10";
/** Short names for the half-width charts; the table keeps the full labels. */
const SHORT: Record<string, string> = { vector: "Vector", bm25: "BM25", hybrid: "Hybrid (RRF)", rerank_minilm: "+ MiniLM rerank", rerank_bge: "+ bge rerank" };

export default function RetrievalPage() {
  const { data, error } = useData<Retrieval>("retrieval");
  const [metric, setMetric] = useSessionState<keyof Seg>("ret.metric", "recall@5");
  const [seg, setSeg] = useSessionState<"all" | "with_symbol" | "no_symbol">("ret.seg", "all");
  if (!data) return <Loading error={error} />;
  const label = (k: string) => SHORT[k] ?? k;
  const f = (v: number) => (isRate(metric) ? fmt.pct(v, 1) : v.toFixed(3));
  const color = (k: string) => (k === data.default ? AGENT : "var(--muted)");
  const n = data.configs[0]?.[seg].n ?? 0;
  const cmp = (b: string, c: string) => data.comparisons.find((x) => x.baseline === b && x.candidate === c && x.metric === "mrr@10");
  /** How the candidate compares (or, with `rev`, how the reranker compares with hybrid), from its 95% interval. */
  const verdict = (x: { lo: number; hi: number } | undefined, rev = false) =>
    !x ? "was not compared with" : x.lo > 0 ? (rev ? "beats" : "clearly beats") : x.hi < 0 ? (rev ? "is clearly worse than" : "loses to") : "ties with";
  const p50 = (k: string) => data.configs.find((c) => c.key === k)?.latency_ms.p50 ?? 0;
  const slow = ["rerank_minilm", "rerank_bge"].map((k) => Math.round(p50(k) / Math.max(p50("hybrid"), 1))).sort((a, b) => a - b).map(String);

  return (
    <Page title="Retrieval"
          lede={<>Does search find the files the real fix changed? File-level metrics over the top chunks for {data.configs[0]?.all.n} questions,
            searching {Array.isArray(data.meta.sources) ? `${data.meta.sources.join(" and ")} chunks only` : `an index of ${data.meta.index}`}{" "}
            ({data.meta.embedder}, {data.meta.candidates} candidates per retriever).</>}>
      <div className="toolbar">
        <div className="chips">
          {METRICS.map(([k, l]) => <button key={k} className={`chip ${metric === k ? "on" : ""}`} onClick={() => setMetric(k)}>{l}</button>)}
        </div>
        <div className="seg small" role="tablist">
          {SEGS.map(([k, l]) => (
            <button key={k} role="tab" aria-selected={seg === k} className={seg === k ? "on" : ""} onClick={() => setSeg(k)}>
              {l}<span className="count">{data.configs[0]?.[k].n}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="grid g2">
        <div className="card">
          <h2>{METRICS.find(([k]) => k === metric)?.[1]} by config <span className="muted small">({n} questions)</span></h2>
          <HBars rows={data.configs.map((c) => ({
            key: c.key, label: label(c.key), v: c[seg][metric], color: color(c.key),
            detail: <div className="muted">recall@1 {fmt.pct(c[seg]["recall@1"], 1)} · hit@5 {fmt.pct(c[seg]["hit@5"], 1)} · MRR {c[seg]["mrr@10"].toFixed(3)}</div>,
          }))} f={f} max={isRate(metric) ? 1 : undefined} label={isRate(metric) ? "share of gold files found" : "mean reciprocal rank"} />
          <div className="muted small">Blue = the default (hybrid, no reranker).</div>
        </div>
        <div className="card">
          <h2>Latency per query <span className="muted small">(p50, CPU, log scale)</span></h2>
          <HBars rows={data.configs.map((c) => ({
            key: c.key, label: label(c.key), v: c.latency_ms.p50, color: color(c.key),
            detail: <div className="muted">p50 {fmt.ms(c.latency_ms.p50)} · p95 {fmt.ms(c.latency_ms.p95)}</div>,
          }))} f={fmt.ms} log label="milliseconds" />
          <div className="muted small">BM25 alone takes about a millisecond; each cross-encoder adds over a second per query on CPU.</div>
        </div>
      </div>

      <div className="card section">
        <h2>Which differences are real</h2>
        <div className="grid g2">
          {(["recall@5", "mrr@10"] as const).map((mt) => (
            <div key={mt}>
              <div className="sublabel">{mt === "recall@5" ? "Recall@5, percentage points" : "MRR@10"}</div>
              <CIRows rows={data.comparisons.filter((c) => c.metric === mt).map((c) => ({
                key: `${c.baseline}-${c.candidate}`, label: `${label(c.candidate)} vs ${label(c.baseline).replace(" (RRF)", "")}`,
                v: c.diff, lo: c.lo, hi: c.hi, color: AGENT,
                detail: <div className="muted">better on {c.wins} questions, worse on {c.losses}</div>,
              }))} f={mt === "recall@5" ? (v) => fmt.pts(v) : (v) => fmt.signed(v, 2)} label="difference, 95% CI (filled = excludes 0)" />
            </div>
          ))}
        </div>
        <div className="muted small">Paired bootstrap over questions, {data.n_boot.toLocaleString()} resamples.</div>
      </div>

      <div className="notice section">
        <b>Decision: hybrid, no reranker.</b> On MRR@10, hybrid {verdict(cmp("vector", "hybrid"))} vector only and{" "}
        {verdict(cmp("bm25", "hybrid"))} BM25 only; the MiniLM reranker {verdict(cmp("hybrid", "rerank_minilm"), true)} hybrid and the bge
        reranker {verdict(cmp("hybrid", "rerank_bge"), true)} it (95% intervals, {data.configs[0]?.all.n} questions). The rerankers also cost{" "}
        {slow.join("–")}× the latency.
      </div>

      <div className="card">
        <h2>Full ablation</h2>
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Ablation table (scrolls sideways on small screens)">
          <table className="t">
            <thead><tr><th>Retrieval</th><th className="num">Recall@5</th><th className="num">Recall@10</th><th className="num">Hit@5</th>
              <th className="num">MRR@10</th><th className="num">R@5, symbol</th><th className="num">R@5, no symbol</th><th className="num">p50</th><th className="num">p95</th></tr></thead>
            <tbody>
              {data.configs.map((c) => (
                <tr key={c.key} className={c.key === data.default ? "hl" : ""}>
                  <td>{c.label}</td>
                  <td className="num">{fmt.pct(c.all["recall@5"])}</td><td className="num">{fmt.pct(c.all["recall@10"])}</td>
                  <td className="num">{fmt.pct(c.all["hit@5"])}</td><td className="num">{c.all["mrr@10"].toFixed(3)}</td>
                  <td className="num">{fmt.pct(c.with_symbol["recall@5"])}</td><td className="num">{fmt.pct(c.no_symbol["recall@5"])}</td>
                  <td className="num">{fmt.ms(c.latency_ms.p50)}</td><td className="num">{fmt.ms(c.latency_ms.p95)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="muted small" style={{ marginTop: 8 }}>Source: <code>results/{data.source}</code></div>
      </div>
    </Page>
  );
}
