import { useEffect, useState } from "react";

const cache = new Map<string, Promise<unknown>>();
const loaded = new Map<string, unknown>(); // resolved values, so revisiting a page renders at once

/** Codebases with their own data folder: "" is Airflow (public/data/), others public/data/<key>/. */
export const CODEBASES: [string, string][] = [["", "Airflow"], ["pandas", "pandas"]];
const CODEBASE_KEYS = new Set(CODEBASES.map(([k]) => k).filter(Boolean));

/** The codebase the URL names (#/pandas/overview), or "" for Airflow. */
export const codebase = () => {
  const first = window.location.hash.replace(/^#\/?/, "").split(/[/?]/)[0];
  return CODEBASE_KEYS.has(first) ? first : "";
};

/** A hash link to a page of the current codebase (or of `cb`). */
export const link = (path: string, cb = codebase()) => `#/${cb ? `${cb}/` : ""}${path}`;

/** Fetch one exported JSON snapshot (public/data/[<codebase>/]<name>.json), cached per session. */
export function load<T>(name: string): Promise<T> {
  const cb = codebase();
  if (cb && !name.includes("/")) name = `${cb}/${name}`;
  if (!cache.has(name)) {
    cache.set(name, fetch(`data/${name}.json`).then((r) => {
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      return r.json();
    }).then((d) => { loaded.set(name, d); return d; }));
  }
  return cache.get(name) as Promise<T>;
}

export function useData<T>(bare: string | null): { data: T | null; error: string | null } {
  const cb = codebase();
  const name = bare && cb ? `${cb}/${bare}` : bare;
  const hit = () => ({ data: (name && (loaded.get(name) as T)) || null, error: null });
  const [state, set] = useState<{ data: T | null; error: string | null }>(hit);
  useEffect(() => {
    if (!name) return;
    let live = true;
    if (!loaded.has(name)) set({ data: null, error: null });
    load<T>(name).then((d) => live && set({ data: d, error: null }), (e) => live && set({ data: null, error: String(e) }));
    return () => { live = false; };
  }, [name]);
  return state;
}

export const DEFAULT_PAGE = "overview";

/** Minimal hash router: #/questions, #/q/v1-001 ... (works on any static host, including GitHub Pages). */
export function useRoute(): string[] {
  const read = () => {
    const parts = window.location.hash.replace(/^#\/?/, "").split("?")[0].split("/").filter(Boolean);
    if (parts.length && CODEBASE_KEYS.has(parts[0])) parts.shift();
    return parts.length ? parts : [DEFAULT_PAGE];
  };
  const [r, set] = useState(read);
  useEffect(() => {
    // Remember how far down each page you were, so coming back (Back button or tab) lands there.
    const pageOf = () => window.location.hash.split("?")[0] || `#/${DEFAULT_PAGE}`;
    if ("scrollRestoration" in history) history.scrollRestoration = "manual"; // this hook owns scrolling
    const pos = new Map<string, number>();
    let current = pageOf();
    let restoring = false; // the page swap itself fires scroll events; don't let them overwrite saved spots
    const onScroll = () => { if (!restoring) pos.set(current, window.scrollY); };
    const on = () => {
      if (!restoring) pos.set(current, window.scrollY); // save on leave: scroll events can arrive late
      const next = pageOf();
      const y = pos.get(next) ?? 0;
      restoring = true;
      current = next;
      set(read());
      // Timers, not animation frames (throttled in background windows). Retry briefly until the
      // page is tall enough to reach the saved spot (a page can need a moment to fill in).
      let tries = 0;
      const attempt = () => {
        const room = document.documentElement.scrollHeight - window.innerHeight;
        if (room >= y || tries++ >= 20) {
          window.scrollTo(0, y);
          setTimeout(() => { restoring = false; }, 50);
        } else setTimeout(attempt, 50);
      };
      window.scrollTo(0, 0);
      setTimeout(attempt, 0);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("hashchange", on);
    return () => { window.removeEventListener("hashchange", on); window.removeEventListener("scroll", onScroll); };
  }, []);
  return r;
}

export const go = (path: string) => { window.location.hash = link(path); };

/** useState that survives leaving the page and coming back (per browser tab). */
export function useSessionState<T>(key: string, initial: T): [T, (v: T) => void] {
  const [v, set] = useState<T>(() => {
    try { const s = sessionStorage.getItem(key); return s != null ? (JSON.parse(s) as T) : initial; } catch { return initial; }
  });
  const save = (x: T) => { set(x); try { sessionStorage.setItem(key, JSON.stringify(x)); } catch { /* private mode */ } };
  return [v, save];
}

/** Warm the cache for every page's data so switching tabs is instant. */
export function prefetchAll() {  // for the current codebase
  ["meta", "retrieval", "answers", "questions", "judge"].forEach((n) => load(n).catch(() => undefined));
}

const sign = (v: number) => (v > 0 ? "+" : v < 0 ? "−" : "");

export const fmt = {
  n: (v: number | null | undefined, d = 1) => (v == null ? "-" : v.toFixed(d)),
  pct: (v: number | null | undefined, d = 1) => (v == null ? "-" : `${(v * 100).toFixed(d)}%`),
  signed: (v: number | null | undefined, d = 2) => (v == null ? "-" : `${sign(+v.toFixed(d))}${Math.abs(v).toFixed(d)}`),
  /** A difference of two proportions, in percentage points. */
  pts: (v: number | null | undefined, d = 0) => (v == null ? "-" : `${sign(+(v * 100).toFixed(d))}${Math.abs(v * 100).toFixed(d)}`),
  ms: (v: number | null | undefined) => (v == null ? "-" : v < 1 ? "<1 ms" : v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(1)} s`),
  usd: (v: number | null | undefined, d = 4) => (v == null ? "-" : `$${v.toFixed(d)}`),
  date: (s: string | null | undefined) => (s ? new Date(s + "T12:00:00").toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "-"),
  time: (s: string | null | undefined) =>
    s ? new Date(s).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "-",
};

/** CI text in the metric's own units, e.g. "+0.16 [+0.01, +0.32]". */
export const ciText = (c: { diff: number; lo: number; hi: number }, f: (v: number) => string) => `${f(c.diff)} [${f(c.lo)}, ${f(c.hi)}]`;

export const AGENT = "var(--c1)";
export const RAG = "var(--c2)";
/** Grades 0/1/2 are ordinal: one blue ramp, brighter = better. */
export const GRADE = ["#2c4f7c", "#3f78c0", "#8fbcf2"];
export const GRADE_NAME = ["Wrong or abstained (0)", "Partly right (1)", "Fully correct (2)"];

export const airflowPr = (base: string, pr: number) => `${base}/pull/${pr}`;
export const airflowCommit = (base: string, sha: string) => `${base}/commit/${sha}`;
export const airflowFile = (base: string, sha: string, path: string) => `${base}/blob/${sha}/${path}`;
export const shortPath = (p: string) => p.replace(/^airflow-core\/src\/airflow\//, "").replace(/^airflow-core\/docs\//, "docs/");
