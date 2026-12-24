import { Grade, Loading, Page, Tile } from "../components";
import { go, useData, link, codebase } from "../lib";
import type { Judge as J } from "../types";

export default function Judge() {
  const { data: j, error } = useData<J>("judge");
  if (!j) return <Loading error={error} />;
  const [lo, hi] = j.wilson_exact;
  return (
    <Page title="Is the judge right?"
          lede={<>I graded the agent's answers on a seeded random sample of {j.n} questions{j.dataset === "airflow_v1" ? " from the original 82 (eval set v1)" : ""} myself (<code>reposcout review --n {j.n} --seed {j.seed}</code>),
            against each fix's diff, without seeing the judge's grades. I also checked each question was fair: answerable, not leaking the answer,
            and with the right gold files.{codebase() ? <> This hand check covers the Airflow questions only; the {codebase()} answers were
            graded by the same judge without a separate hand check.</> : null}</>}>
      <div className="grid g4">
        <Tile label="Exact agreement" value={`${j.exact}/${j.graded}`} sub={`95% Wilson interval ≈ ${Math.round(lo * 100)}–${Math.round(hi * 100)}%`} />
        <Tile label="Within one point" value={`${j.within_one}/${j.graded}`} sub="on the 0–2 scale" />
        <Tile label="Direction of misses" value={`${j.judge_higher} up · ${j.judge_lower} down`} sub="judge higher · judge lower than me: no sign of bias" />
        <Tile label="Fair questions" value={`${j.fair}/${j.n}`} sub="kept as written" />
      </div>
      <div className="card section flush">
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Spot-check table (scrolls sideways on small screens)">
          <table className="t qtable">
            <thead><tr><th className="idcol">ID</th><th>Question</th><th className="num">Me</th><th className="num">Judge</th><th className="hide-sm">Match</th><th className="hide-sm">Question check</th></tr></thead>
            <tbody>
              {j.rows.map((r) => {
                const same = r.human === r.judge;
                return (
                  <tr key={r.id} className="link" onClick={() => go(`q/${r.id}`)}>
                    <td className="mono small idcol"><a href={link(`q/${r.id}`)} onClick={(e) => e.stopPropagation()}>{r.id}</a></td>
                    <td className="qtext">{r.question}</td>
                    <td className="num"><Grade g={r.human} /></td>
                    <td className="num"><Grade g={r.judge} /></td>
                    <td className={`hide-sm ${same ? "muted" : ""}`}>{same ? "exact" : `off by ${Math.abs((r.human ?? 0) - (r.judge ?? 0))}`}</td>
                    <td className="muted hide-sm">{r.verdict === "keep" ? "fair" : r.verdict ?? "-"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
      <div className="notice section">
        With n={j.graded} this is a sanity check, not a precise agreement rate: the 95% Wilson interval for {j.exact}/{j.graded} is roughly{" "}
        {Math.round(lo * 100)}–{Math.round(hi * 100)}%. Labels are in <code>evals/spot_check_v1.json</code>.
      </div>
    </Page>
  );
}
