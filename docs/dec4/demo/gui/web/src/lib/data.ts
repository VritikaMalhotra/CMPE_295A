import type { Step, TaskInfo } from "./api";

// Shapes of /api/data (docs/dec4/demo/gui/data.py). Each screen's block may instead be { error } when its file is
// missing; screens show that error rather than failing as a whole.
export interface Data {
  config?: {
    path: string; fields: Record<string, unknown>; formats: string[]; backend: string; extra_benchmarks: string[];
    ran: { dir: string; episodes: number; steps: number }[]; error?: string;
  };
  cluster?: {
    s10: Record<string, string | number | boolean>; s7: Record<string, string | number | boolean | null>;
    submissions: { time: string; experiment: string; hash: string; job: string; after: number; note: string }[];
    error?: string;
  };
  record?: {
    task: string; model: string; task_info: TaskInfo; error?: string;
    sides: Record<"bf16" | "q4_0", { label: string; run_id: string; dir: string; valid: boolean; error_type: string;
      n_steps: number; steps: Step[] }>;
  };
  classes?: {
    rows: { n: number; class: string; failure: boolean; rule: string }[];
    added: { class: string; failure: boolean; rule: string; decision: string; status: string }[];
    worked_example_counts: Record<string, Record<string, number>>; error?: string;
  };
  damage?: {
    what: string; formats: string[]; error?: string;
    rows: { model: string; name: string;
      cells: Record<string, { ratio: number; ci: number[]; rate_ref: number; rate_4bit: number; pairs: number; tasks: number; shifts: string[] }>;
      success: Record<string, { mean: number; sd: number; n: number }> }[];
  };
  kl?: { columns: string[]; table: { model: string; values: (number | null)[] }[];
    r2b: { model: string; bpw: number; target: number; ok: boolean }[]; r3: { export: string; match: boolean }[]; error?: string };
  tests?: {
    h1_label: string; h1: { family: string; supported: number; m: number }[];
    rq2_label: string; rq2: { id: number; treatment: string; comparison: string; outcome: string; kind: string; p_holm: number; verdict: string }[];
    rq3_label: string; rq3: { repair: string; D: number; D_ci95: number[]; p_holm: number; verdict: string; share_failure: number;
      share_failure_ci95: number[]; share_success: number; share_success_ci95: number[] }[];
    error?: string;
  };
  cost?: any;
}

export interface Registry {
  n: number; hash: string; filed: boolean; filed_lines: string[]; by_benchmark: Record<string, number>;
  first: { run_id: string; task_id: string; seed: number; variant: string; backend: string }[];
}
