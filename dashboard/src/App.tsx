import { useEffect } from "react";
import { CODEBASES, codebase, fmt, link, prefetchAll, useData, useRoute } from "./lib";
import Agent from "./pages/Agent";
import Judge from "./pages/Judge";
import Overview from "./pages/Overview";
import QuestionPage from "./pages/Question";
import Questions from "./pages/Questions";
import RetrievalPage from "./pages/Retrieval";
import type { Meta } from "./types";

const TABS: [string, string][] = [
  ["overview", "Overview"], ["retrieval", "Retrieval"], ["agent", "Agent vs RAG"], ["questions", "Questions"], ["judge", "Judge"],
];

export default function App() {
  const [page, arg] = useRoute();
  const meta = useData<Meta>("meta").data;
  const cb = codebase();
  useEffect(prefetchAll, [cb]);
  const active = page === "q" ? "questions" : page;
  const here = page === "q" ? "questions" : page; // a question id doesn't exist in the other codebase
  return (
    <div className="shell">
      <nav className="nav">
        <a href={link("overview")} className="brand"><span className="brand-dot" />RepoScout</a>
        {TABS.map(([k, label]) => <a key={k} href={link(k)} className={`tab ${active === k ? "active" : ""}`}>{label}</a>)}
        <span className="spacer" />
        <div className="seg small codebase" role="tablist" aria-label="Codebase">
          {CODEBASES.map(([k, label]) => (
            <a key={k || "airflow"} role="tab" aria-selected={cb === k} className={cb === k ? "on" : ""} href={link(here, k)}>{label}</a>
          ))}
        </div>
        {meta && <span className="stamp">updated {fmt.time(meta.generated_at)}</span>}
        <a className="tab gh" href={meta?.repo_url ?? "https://github.com/czhang06/reposcout"} target="_blank" rel="noreferrer">GitHub ↗</a>
      </nav>
      <main key={cb}>
        {page === "retrieval" ? <RetrievalPage /> : page === "agent" ? <Agent /> : page === "questions" ? <Questions />
          : page === "q" ? <QuestionPage key={arg} id={arg} /> : page === "judge" ? <Judge /> : <Overview />}
      </main>
    </div>
  );
}
