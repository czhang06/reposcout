import { useEffect } from "react";
import { fmt, prefetchAll, useData, useRoute } from "./lib";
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
  useEffect(prefetchAll, []);
  const active = page === "q" ? "questions" : page;
  return (
    <div className="shell">
      <nav className="nav">
        <a href="#/overview" className="brand"><span className="brand-dot" />RepoScout</a>
        {TABS.map(([k, label]) => <a key={k} href={`#/${k}`} className={`tab ${active === k ? "active" : ""}`}>{label}</a>)}
        <span className="spacer" />
        {meta && <span className="stamp">updated {fmt.time(meta.generated_at)}</span>}
        <a className="tab gh" href={meta?.repo_url ?? "https://github.com/czhang06/reposcout"} target="_blank" rel="noreferrer">GitHub ↗</a>
      </nav>
      <main>
        {page === "retrieval" ? <RetrievalPage /> : page === "agent" ? <Agent /> : page === "questions" ? <Questions />
          : page === "q" ? <QuestionPage key={arg} id={arg} /> : page === "judge" ? <Judge /> : <Overview />}
      </main>
    </div>
  );
}
