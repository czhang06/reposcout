import type { ReactNode } from "react";
import type { Citation } from "./types";

/**
 * A tiny markdown renderer for model answers: paragraphs, bullet and numbered lists,
 * **bold**, `code`, and citation markers ([S3] for the agent, [3] for RAG).
 * It builds React elements only (no innerHTML), so answer text can't inject markup.
 */
const INLINE = /(\*\*[^*]+\*\*|`[^`]+`|\[S?\d+\])/g;

function inline(text: string, cites: Map<string, Citation>, key: string, bold = true): ReactNode[] {
  return text.split(INLINE).filter(Boolean).map((part, i) => {
    const k = `${key}-${i}`;
    if (bold && part.startsWith("**") && part.endsWith("**") && part.length > 4)
      return <strong key={k}>{inline(part.slice(2, -2), cites, k, false)}</strong>;
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) return <code key={k}>{part.slice(1, -1)}</code>;
    const m = /^\[(S?\d+)\]$/.exec(part);
    if (m) {
      const c = cites.get(m[1]);
      return c?.url
        ? <a key={k} className="cite" href={c.url} target="_blank" rel="noreferrer" title={c.location}>{m[1]}</a>
        : <span key={k} className="cite off" title={c?.location ?? "source location not in this snapshot"}>{m[1]}</span>;
    }
    return part;
  });
}

export function Markdown({ text, citations }: { text: string; citations?: Citation[] | null }) {
  const cites = new Map((citations ?? []).map((c) => [c.sid, c]));
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  let para: string[] = [];
  const flushPara = () => {
    if (para.length) blocks.push(<p key={`p${blocks.length}`}>{inline(para.join(" "), cites, `p${blocks.length}`)}</p>);
    para = [];
  };
  const flushList = () => {
    if (!list) return;
    const k = `l${blocks.length}`;
    const items = list.items.map((it, i) => <li key={i}>{inline(it, cites, `${k}-${i}`)}</li>);
    blocks.push(list.ordered ? <ol key={k}>{items}</ol> : <ul key={k}>{items}</ul>);
    list = null;
  };
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const bullet = /^[-*]\s+(.*)$/.exec(line), num = /^\d+[.)]\s+(.*)$/.exec(line), head = /^#{1,6}\s+(.*)$/.exec(line);
    if (!line) { flushPara(); flushList(); continue; }
    if (bullet || num) {
      flushPara();
      const ordered = !bullet;
      if (list && list.ordered !== ordered) flushList();
      if (!list) list = { ordered, items: [] };
      list.items.push((bullet ?? num)![1]);
      continue;
    }
    if (head) { flushPara(); flushList(); blocks.push(<p key={`h${blocks.length}`}><strong>{inline(head[1], cites, `h${blocks.length}`, false)}</strong></p>); continue; }
    if (list && /^\s{2,}/.test(raw)) { list.items[list.items.length - 1] += " " + line; continue; } // wrapped list item
    flushList();
    para.push(line);
  }
  flushPara(); flushList();
  return <div className="md">{blocks}</div>;
}
