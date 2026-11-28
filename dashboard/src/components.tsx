import type { ReactNode } from "react";
import { GRADE } from "./lib";

export function Tile({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="card tile">
      <div className="label">{label}</div>
      <div className="value">{value}</div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  );
}

export function Skeleton({ h = 16, w = "100%" }: { h?: number; w?: number | string }) {
  return <div className="skeleton" style={{ height: h, width: w }} />;
}

export function Loading({ error }: { error?: string | null }) {
  if (error) return <div className="empty">Couldn't load data ({error}). Run `reposcout export`.</div>;
  return (
    <div aria-busy>
      <Skeleton h={30} w="35%" /><Skeleton h={16} w="65%" />
      <div className="grid g4" style={{ marginTop: 24 }}>{[0, 1, 2, 3].map((i) => <Skeleton key={i} h={96} />)}</div>
      <Skeleton h={320} />
    </div>
  );
}

export function Page({ title, lede, children }: { title: string; lede?: ReactNode; children: ReactNode }) {
  return (
    <div className="page">
      <h1>{title}</h1>
      {lede && <p className="lede">{lede}</p>}
      {children}
    </div>
  );
}

/** A 0/1/2 judge grade: a small filled square (the ramp colour) plus the number, never colour alone. */
export function Grade({ g, title }: { g: number | null | undefined; title?: string }) {
  if (g == null) return <span className="muted">-</span>;
  return <span className="grade" title={title}><i style={{ background: GRADE[g] }} />{g}</span>;
}

export function Ext({ href, children, className }: { href: string; children: ReactNode; className?: string }) {
  return <a className={className ?? "link-quiet"} href={href} target="_blank" rel="noreferrer">{children}</a>;
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="legend">
      {items.map((i) => <span key={i.label} className="small"><span className="swatch" style={{ background: i.color }} />{i.label}</span>)}
    </div>
  );
}
