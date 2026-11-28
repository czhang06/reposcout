import { scaleLinear, scaleLog } from "d3-scale";
import { useRef, useState, type ReactNode } from "react";

const M = { t: 8, r: 16, b: 40 };

function useWidth(initial = 800) {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(initial);
  const obs = useRef<ResizeObserver | null>(null);
  const attach = (el: HTMLDivElement | null) => {
    obs.current?.disconnect();
    (ref as { current: HTMLDivElement | null }).current = el;
    if (el) {
      obs.current = new ResizeObserver(([e]) => setW(Math.max(280, e.contentRect.width)));
      obs.current.observe(el);
    }
  };
  return { ref, attach, w };
}

function Hover({ x, y, w, children }: { x: number; y: number; w: number; children: ReactNode }) {
  const flip = x > w - 230;
  return (
    <div className="hovercard" style={{ left: flip ? x - 222 : x + 14, top: y, ["--origin" as string]: flip ? "right top" : "left top" }}>
      <div className="body small">{children}</div>
    </div>
  );
}

// ------------------------------------------------------------------ CI rows (dot + whisker)
export type CIRow = { key: string; label: string; v: number; lo: number; hi: number; color: string; detail?: ReactNode };

/** Differences with 95% intervals around zero. `f` formats values in the metric's units (ticks and the value column). */
export function CIRows({ rows, f, label, height: rowH = 30 }: {
  rows: CIRow[]; f: (v: number) => string; label: string; height?: number;
}) {
  const { attach, w } = useWidth();
  const [hi, setHi] = useState<number | null>(null);
  const narrow = w < 440; // phones: each row's label sits above its whisker instead of in a left column
  const height = narrow ? rowH + 18 : rowH;
  const lw = narrow ? 18 : Math.min(220, Math.round(w * 0.34)), vw = 56, iw = w - lw - vw - M.r;
  const ext = Math.max(...rows.flatMap((r) => [Math.abs(r.lo), Math.abs(r.hi)]), 1e-6);
  const x = scaleLinear().domain([-ext, ext]).range([0, iw]).nice();
  const H = rows.length * height + 44;
  return (
    <div ref={attach} className="chart-box" style={{ position: "relative" }}>
      <svg className="chart" width={w} height={H} role="img" aria-label={label}>
        <g transform={`translate(${lw},${M.t})`}>
          <g className="grid">{x.ticks(narrow ? 3 : 5).map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={0} y2={rows.length * height} />)}</g>
          <line x1={x(0)} x2={x(0)} y1={0} y2={rows.length * height} stroke="var(--muted)" />
          {rows.map((r, i) => {
            const sig = r.lo > 0 || r.hi < 0;
            return (
              <g key={r.key} transform={`translate(0,${i * height + height / 2 + (narrow ? 8 : 0)})`} opacity={hi != null && hi !== i ? 0.55 : 1}>
                {narrow ? <text x={-lw + 2} y={-12} className="rowlabel">{r.label}</text>
                  : <text x={-12} dy="0.32em" textAnchor="end" className="rowlabel">{r.label}</text>}
                <line x1={x(r.lo)} x2={x(r.hi)} stroke={r.color} strokeWidth={2} strokeLinecap="round" />
                <circle cx={x(r.v)} r={5} fill={sig ? r.color : "var(--surface)"} stroke={r.color} strokeWidth={2} />
                <text x={iw + vw} dy="0.32em" textAnchor="end" className="rowvalue">{f(r.v)}</text>
                <rect x={-lw} y={-height / 2} width={lw + iw + vw} height={height} fill="transparent"
                      onMouseEnter={() => setHi(i)} onMouseLeave={() => setHi(null)} onClick={() => setHi(hi === i ? null : i)} />
              </g>
            );
          })}
          {x.ticks(narrow ? 3 : 5).map((t) => <text key={t} x={x(t)} y={rows.length * height + 14} textAnchor="middle">{f(t)}</text>)}
          <text className="axis-label" x={iw / 2} y={rows.length * height + 32} textAnchor="middle">{narrow ? label.replace(/ \(.*\)$/, "") : label}</text>
        </g>
      </svg>
      {hi != null && (
        <Hover x={lw + x(rows[hi].hi)} y={M.t + hi * height + height} w={w}>
          <b>{rows[hi].label}</b>
          <div>{f(rows[hi].v)}, 95% CI [{f(rows[hi].lo)}, {f(rows[hi].hi)}]</div>
          <div className="muted">{rows[hi].lo > 0 || rows[hi].hi < 0 ? "Interval excludes 0: a real difference." : "Interval contains 0: not significant."}</div>
          {rows[hi].detail}
        </Hover>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ horizontal bars
export type Bar = { key: string; label: string; v: number; color: string; detail?: ReactNode };

/** One measure per config. `log` for latencies that span orders of magnitude. */
export function HBars({ rows, f, label, log = false, max, height: rowH = 30 }: {
  rows: Bar[]; f: (v: number) => string; label: string; log?: boolean; max?: number; height?: number;
}) {
  const { attach, w } = useWidth();
  const [hi, setHi] = useState<number | null>(null);
  const narrow = w < 440; // phones: labels above the bars
  const height = narrow ? rowH + 16 : rowH;
  const lw = narrow ? 14 : Math.min(170, Math.round(w * 0.3)), iw = w - lw - M.r - 56;
  const top = max ?? Math.max(...rows.map((r) => r.v));
  const x = log
    ? scaleLog().domain([Math.max(0.1, Math.min(...rows.map((r) => r.v)) / 2), top * 1.2]).range([0, iw]).clamp(true)
    : scaleLinear().domain([0, top]).range([0, iw]).nice();
  const ticks = log ? (x.ticks() as number[]).filter((t) => Math.log10(t) % 1 === 0) : x.ticks(narrow ? 3 : 5);
  const bh = Math.min(16, height - 10);
  const H = rows.length * height + 44;
  return (
    <div ref={attach} className="chart-box" style={{ position: "relative" }}>
      <svg className="chart" width={w} height={H} role="img" aria-label={label}>
        <g transform={`translate(${lw},${M.t})`}>
          <g className="grid">{ticks.map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={0} y2={rows.length * height} />)}</g>
          {rows.map((r, i) => {
            const bw = Math.max(2, x(Math.max(r.v, log ? 0.1 : 0)));
            return (
              <g key={r.key} transform={`translate(0,${i * height + (height - bh) / 2 + (narrow ? 8 : 0)})`} opacity={hi != null && hi !== i ? 0.55 : 1}>
                {narrow ? <text x={-lw + 2} y={-5} className="rowlabel">{r.label}</text>
                  : <text x={-12} y={bh / 2} dy="0.32em" textAnchor="end" className="rowlabel">{r.label}</text>}
                {/* flat at the baseline, 4px rounded at the data end */}
                <path d={`M0,0 H${bw - 4} a4,4 0 0 1 4,4 V${bh - 4} a4,4 0 0 1 -4,4 H0 Z`} fill={r.color} />
                <text x={bw + 6} y={bh / 2} dy="0.32em" className="rowvalue">{f(r.v)}</text>
                <rect x={-lw} y={-(height - bh) / 2} width={lw + iw + 56} height={height} fill="transparent"
                      onMouseEnter={() => setHi(i)} onMouseLeave={() => setHi(null)} onClick={() => setHi(hi === i ? null : i)} />
              </g>
            );
          })}
          {ticks.map((t) => <text key={t} x={x(t)} y={rows.length * height + 14} textAnchor="middle">{f(t)}</text>)}
          <text className="axis-label" x={iw / 2} y={rows.length * height + 32} textAnchor="middle">{narrow ? label.replace(/ \(.*\)$/, "") : label}</text>
        </g>
      </svg>
      {hi != null && rows[hi].detail && (
        <Hover x={lw + Math.min(iw, x(rows[hi].v))} y={M.t + hi * height + height} w={w}>
          <b>{rows[hi].label}</b>{rows[hi].detail}
        </Hover>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ stacked bar (shares of a whole)
export function StackBars({ rows, colors, names, height = 34 }: {
  rows: { key: string; label: string; parts: number[] }[]; colors: string[]; names: string[]; height?: number;
}) {
  const { attach, w } = useWidth();
  const [hi, setHi] = useState<{ r: number; p: number } | null>(null);
  const lw = w < 520 ? 64 : 90, iw = w - lw - M.r;
  const bh = height - 12;
  const H = rows.length * height + 4;
  return (
    <div ref={attach} className="chart-box" style={{ position: "relative" }}>
      <svg className="chart" width={w} height={H} role="img" aria-label="Grade distribution">
        <g transform={`translate(${lw},4)`}>
          {rows.map((r, ri) => {
            const total = r.parts.reduce((a, b) => a + b, 0) || 1;
            let acc = 0;
            return (
              <g key={r.key} transform={`translate(0,${ri * height})`}>
                <text x={-12} y={bh / 2} dy="0.32em" textAnchor="end" className="rowlabel">{r.label}</text>
                {r.parts.map((p, pi) => {
                  const x0 = (acc / total) * iw, sw = (p / total) * iw;
                  acc += p;
                  const gap = pi < r.parts.length - 1 ? 2 : 0; // 2px surface gap between segments
                  return (
                    <g key={pi} opacity={hi && !(hi.r === ri && hi.p === pi) ? 0.6 : 1}
                       onMouseEnter={() => setHi({ r: ri, p: pi })} onMouseLeave={() => setHi(null)}>
                      <rect x={x0} width={Math.max(0, sw - gap)} height={bh} rx={pi === 0 || pi === r.parts.length - 1 ? 4 : 0} fill={colors[pi]} />
                      {sw > 34 && <text x={x0 + (sw - gap) / 2} y={bh / 2} dy="0.32em" textAnchor="middle" className="seglabel">{p}</text>}
                    </g>
                  );
                })}
              </g>
            );
          })}
        </g>
      </svg>
      {hi && (
        <Hover x={lw + iw / 2} y={4 + hi.r * height + bh + 4} w={w}>
          <b>{rows[hi.r].label}: {names[hi.p]}</b>
          <div>{rows[hi.r].parts[hi.p]} of {rows[hi.r].parts.reduce((a, b) => a + b, 0)} answers</div>
        </Hover>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ dot strip (one dot per answer, log scale)
export type Strip = { key: string; label: string; color: string; median: number; points: { id: string; v: number }[] };

export function DotStrip({ rows, f, label, onPick, height = 54 }: {
  rows: Strip[]; f: (v: number) => string; label: string; onPick?: (id: string) => void; height?: number;
}) {
  const { attach, w } = useWidth();
  const [hi, setHi] = useState<{ r: number; i: number } | null>(null);
  const lw = w < 520 ? 64 : 90, iw = w - lw - M.r;
  const all = rows.flatMap((r) => r.points.map((p) => p.v));
  const x = scaleLog().domain([Math.min(...all) * 0.8, Math.max(...all) * 1.2]).range([0, iw]);
  const ticks = (x.ticks() as number[]).filter((t) => [1, 2, 5].includes(+t.toPrecision(1)[0]));
  // Deterministic jitter so dots don't sit on one line.
  const jit = (id: string) => { let h = 0; for (const c of id) h = (h * 31 + c.charCodeAt(0)) | 0; return ((h >>> 0) % 1000) / 1000 - 0.5; };
  const H = rows.length * height + 40;
  const near = (e: React.MouseEvent<SVGRectElement>, ri: number) => {
    const b = (e.currentTarget as SVGRectElement).getBoundingClientRect();
    const mx = e.clientX - b.left;
    let best = -1, bd = 16;
    rows[ri].points.forEach((p, i) => { const d = Math.abs(x(p.v) - mx); if (d < bd) { bd = d; best = i; } });
    return best >= 0 ? { r: ri, i: best } : null;
  };
  const p = hi ? rows[hi.r].points[hi.i] : null;
  return (
    <div ref={attach} className="chart-box" style={{ position: "relative" }}>
      <svg className="chart" width={w} height={H} role="img" aria-label={label}>
        <g transform={`translate(${lw},${M.t})`}>
          <g className="grid">{ticks.map((t) => <line key={t} x1={x(t)} x2={x(t)} y1={0} y2={rows.length * height} />)}</g>
          {rows.map((r, ri) => (
            <g key={r.key} transform={`translate(0,${ri * height})`}>
              <text x={-12} y={height / 2} dy="0.32em" textAnchor="end" className="rowlabel">{r.label}</text>
              {r.points.map((pt, i) => (
                <circle key={pt.id} cx={x(pt.v)} cy={height / 2 + jit(pt.id) * (height - 22)} r={hi?.r === ri && hi.i === i ? 6 : 4}
                        fill={r.color} opacity={hi && !(hi.r === ri && hi.i === i) ? 0.45 : 0.85} stroke="var(--surface)" strokeWidth={1} />
              ))}
              <line x1={x(r.median)} x2={x(r.median)} y1={6} y2={height - 6} stroke="var(--ink)" strokeWidth={2} />
              <text x={x(r.median)} y={4} textAnchor="middle" className="rowvalue">p50 {f(r.median)}</text>
              <rect width={iw} height={height} fill="transparent" style={{ cursor: hi ? "pointer" : "default" }}
                    onMouseMove={(e) => setHi(near(e, ri))} onMouseLeave={() => setHi(null)}
                    onClick={(e) => { const n = near(e, ri); if (n && onPick) onPick(rows[ri].points[n.i].id); }} />
            </g>
          ))}
          {ticks.map((t) => <text key={t} x={x(t)} y={rows.length * height + 14} textAnchor="middle">{f(t)}</text>)}
          <text className="axis-label" x={iw / 2} y={rows.length * height + 30} textAnchor="middle">{label}</text>
        </g>
      </svg>
      {hi && p && (
        <Hover x={lw + x(p.v)} y={M.t + hi.r * height + height - 6} w={w}>
          <b>{p.id}</b> · {rows[hi.r].label}<div>{f(p.v)}</div>{onPick && <div className="muted">Click to open the question</div>}
        </Hover>
      )}
    </div>
  );
}
