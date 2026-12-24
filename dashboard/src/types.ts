export type Meta = {
  generated_at: string; repo_url: string; airflow_url: string; codebase?: string; source_url?: string; commit: string; commit_short: string;
  n_questions: number; n_with_symbol: number; date_range: [string, string] | null;
  index: { chunks: number; code_chunks: number; doc_chunks: number; prs: number; embed_seconds: number };
  embedder: string; answer_model: string; judge: string; traces_matched: number;
};

export type Seg = { n: number; "recall@1": number; "recall@5": number; "recall@10": number; "hit@5": number; "mrr@10": number };
export type Ci = { diff: number; lo: number; hi: number; wins: number; losses: number; significant: boolean };

export type Retrieval = {
  source: string; default: string; n_boot: number;
  meta: { dataset: string; index: string; embedder: string; candidates: number; commit: string; sources?: string[] | string };
  configs: { key: string; label: string; config: string; all: Seg; with_symbol: Seg; no_symbol: Seg; latency_ms: { p50: number; p95: number } }[];
  comparisons: ({ baseline: string; candidate: string; metric: "recall@5" | "mrr@10"; n: number } & Ci)[];
};

export type Side = {
  config: string; grades: [number, number, number]; latency_ms: number[]; p50_latency_ms: number;
  cost_per_answer_usd: number; total_cost_usd: number;
};
export type Answers = {
  n: number; judge: string; n_boot: number; sources: { rag: string; agent: string };
  metrics: ({ key: string; label: string; rag: number; agent: number } & Ci)[];
  rag: Side;
  agent: Side & { mean_tool_calls: number; hit_budget: number; unverified: number;
    tool_calls_hist: Record<string, number>; stop_reasons: Record<string, number> };
  head_to_head: { agent_better: number; tie: number; rag_better: number };
};

export type Citation = { sid: string; location: string; url: string | null; kind: string; path: string };
export type Step = {
  t_ms: number; node: "agent" | "tool" | "finalize" | "verify"; tool?: string; args?: Record<string, unknown>;
  results?: number; error?: string | null; ms?: number; input_tokens?: number; output_tokens?: number;
  reason?: string; issues?: string[];
};
export type AnswerRow = {
  answer: string; correctness: 0 | 1 | 2; faithful: boolean; abstained: boolean; cited_gold_file: boolean;
  judge_reasoning: string; latency_ms: number; answer_cost_usd: number; invalid_citations: number;
};
export type AgentRow = AnswerRow & {
  rounds: number; tool_calls: number; issues_left: number; stop_reason: string; input_tokens: number;
  citations: Citation[] | null; steps: Step[] | null; issues: string[] | null;
};
export type Question = {
  id: string; question: string; title: string; pr: number | null; commit: string; date: string;
  gold_files: string[]; mentions_symbol: boolean;
  retrieval: { top5: { path: string; gold: boolean }[]; "recall@5"?: number; "mrr@10"?: number };
  rag: AnswerRow; agent: AgentRow;
};

export type Judge = {
  n: number; seed: number; dataset?: string; answers: string; graded: number; exact: number; within_one: number; fair: number;
  judge_higher: number; judge_lower: number; wilson_exact: [number, number];
  rows: { id: string; question: string; title: string; pr: number | null; human: number | null; judge: number | null; verdict: string | null; note: string }[];
};
