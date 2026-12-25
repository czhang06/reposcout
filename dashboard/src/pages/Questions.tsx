import { useMemo } from "react";
import { Grade, Loading, Page } from "../components";
import { go, useData, useSessionState, link } from "../lib";
import type { Meta, Question } from "../types";

type Filter = "all" | "agent" | "rag" | "tie" | "unfaithful";
const FILTERS: [Filter, string, (q: Question) => boolean][] = [
  ["all", "All", () => true],
  ["agent", "Agent better", (q) => q.agent.correctness > q.rag.correctness],
  ["rag", "RAG better", (q) => q.rag.correctness > q.agent.correctness],
  ["tie", "Tie", (q) => q.rag.correctness === q.agent.correctness],
  ["unfaithful", "Agent unfaithful", (q) => !q.agent.faithful],
];

const fold = (s: string) => s.toLowerCase();

export function outcome(q: Question) {
  const d = q.agent.correctness - q.rag.correctness;
  return d > 0 ? "Agent better" : d < 0 ? "RAG better" : "Tie";
}

export default function Questions() {
  const { data, error } = useData<Question[]>("questions");
  const codebaseName = (useData<Meta>("meta").data?.codebase ?? "Apache Airflow").replace(/^Apache /, "");
  const [filter, setFilter] = useSessionState<Filter>("qs.filter", "all");
  const [q, setQ] = useSessionState("qs.q", "");
  const rows = useMemo(() => {
    if (!data) return [];
    const test = FILTERS.find(([k]) => k === filter)![2];
    const needle = fold(q.trim());
    return data.filter((x) => test(x) && (!needle || fold(`${x.id} ${x.question} ${x.title} ${x.gold_files.join(" ")} ${x.pr ?? ""}`).includes(needle)));
  }, [data, filter, q]);
  if (!data) return <Loading error={error} />;

  return (
    <Page title="Questions"
          lede={<>All {data.length} eval questions. Each comes from one merged {codebaseName} bug fix; the gold files are the files that fix changed.
            Open a question to read both answers side by side with the judge's grade and reasoning.</>}>
      <div className="toolbar">
        <div className="chips">
          {FILTERS.map(([k, l, test]) => (
            <button key={k} className={`chip ${filter === k ? "on" : ""}`} onClick={() => setFilter(k)}>
              {l} <span className="muted">{data.filter(test).length}</span>
            </button>
          ))}
        </div>
        <input className="search" type="search" placeholder="Search questions, files, PRs" value={q}
               onChange={(e) => setQ(e.target.value)} aria-label="Search questions" />
      </div>
      {rows.length === 0 ? (
        <div className="empty">No questions match.<div className="clear"><button className="chip" onClick={() => { setQ(""); setFilter("all"); }}>Clear filters</button></div></div>
      ) : (
        <div className="card flush">
          <div className="tablewrap" tabIndex={0} role="region" aria-label="Questions table (scrolls sideways on small screens)">
            <table className="t qtable">
              <thead><tr><th className="idcol">ID</th><th>Question</th><th className="num">RAG</th><th className="num">Agent</th><th className="hide-sm">Outcome</th></tr></thead>
              <tbody>
                {rows.map((x) => (
                  <tr key={x.id} className="link" onClick={() => go(`q/${x.id}`)}>
                    <td className="mono small idcol"><a href={link(`q/${x.id}`)} onClick={(e) => e.stopPropagation()}>{x.id}</a></td>
                    <td className="qtext">{x.question}{!x.agent.faithful && <span className="pill warn">agent unfaithful</span>}</td>
                    <td className="num"><Grade g={x.rag.correctness} /></td>
                    <td className="num"><Grade g={x.agent.correctness} /></td>
                    <td className={`hide-sm ${outcome(x) === "Tie" ? "muted" : ""}`}>{outcome(x)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      <div className="muted small" style={{ marginTop: 10 }}>{rows.length} of {data.length} shown · grades: 0 wrong or abstained, 1 partly right, 2 fully correct.</div>
    </Page>
  );
}
