import { useCallback, useEffect, useRef, useState } from "react";

// ---------------------------------------------------------------- server types (docs/dec4/demo/gui/runs.py, data.py)
export type Mode = "live" | "replay";
export type Op = "quantize" | "break" | "repair" | "confidence";
export type ConfigKey = "bf16" | "q4_0" | "r1";

export interface Status {
  live: boolean;
  reasons: string[];
  llama_build: string | null;
  device: string;
  gpu: string;
  busy: boolean;
  rehearsal: Partial<Record<Op, { recorded_at: string; llama_build: string; device: string }>>;
}

export interface TaskInfo {
  source: string;
  task: string;
  benchmark: string;
  involved_classes: string[];
  tools: string[];
  turns: { user: string; expected: string[] }[];
}

export interface Step {
  config?: ConfigKey;
  turn: number;
  step: number;
  failure_class: string;
  raw_text: string;
  decoded_calls: string[];
  execution_results: string[];
  prompt_tokens?: number;
  completion_tokens?: number;
  latency_ms?: number;
  ttft_ms?: number;
  decode_ms?: number;
  prompt_sha256?: string;
  prompt_tokens_sha256?: string;
  is_last_step_of_turn?: boolean;
  stop_reason?: string;
  variant?: string;
  backend?: string;
  /** wall-clock seconds from the episode's start: generate call start/end, step logged (after the tool calls) */
  span?: { start: number; end: number; logged: number };
  /** token probabilities (confidence operation): [token, logprob, top-5 [token, logprob]] per generated token */
  probs?: [string, number, [string, number][]][];
  cluster?: { status: "same" | "differs" | "after"; failure_class: string | null; raw_text: string | null;
    decoded_calls: string[] | null };
}

export interface Episode {
  config: ConfigKey;
  valid: boolean;
  error_type: string;
  n_turns: number;
  n_steps: number;
  wall_s?: number;
  run_id: string;
  fingerprint?: string;
  reference_fingerprint?: string | null;
  cluster_verdict?: { valid: boolean; error_type: string };
}

export interface LaneConfig {
  config: ConfigKey;
  label: string;
  model_file?: string;
  sha256?: string;
  sha_ok?: boolean;
  load_s?: number;
  grammar?: boolean;
}

export interface Header {
  op: Op;
  mode: Mode;
  device: string;
  gpu?: string;
  llama_build: string;
  task?: string;
  seed?: number;
  decoding?: Record<string, number | boolean> | string;
  recorded_at: string;
  configs?: { config: ConfigKey; label: string; experiment: string; run_id?: string; constraint?: string;
    model_file?: string; ctx?: number }[];
  task_info?: TaskInfo | null;
  cluster_verdicts?: Partial<Record<ConfigKey, { valid: boolean; error_type: string }>>;
  command?: string;
}

export interface Lane {
  key: ConfigKey;
  config?: LaneConfig;
  phase: "waiting" | "loading" | "generating" | "done";
  steps: Step[];
  episode?: Episode;
}

export interface QuantizeState {
  input?: { file: string; bytes: number; sha256: string; cluster_sha256?: string; match?: boolean };
  progress?: { i: number; n: number; tensor: string; from: string; to: string };
  tensors: { name: string; from: string; to: string }[];
  output?: { file: string; bytes: number; sha256: string; seconds: number; path: string };
  compare?: { cluster_file: string; cluster_sha256: string; match: boolean };
  hashing?: string;
}

export interface RunState {
  status: "idle" | "running" | "done" | "error";
  mode?: Mode;
  header?: Header;
  lanes: Partial<Record<ConfigKey, Lane>>;
  order: ConfigKey[];
  active?: ConfigKey;
  quantize: QuantizeState;
  error?: string;
  outDir?: string;
  startedAt?: number;
}

const EMPTY: RunState = { status: "idle", lanes: {}, order: [], quantize: { tensors: [] } };

// ---------------------------------------------------------------- fetch helpers
export async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(path, { cache: "no-store" });
  const body = await r.json();
  if (!r.ok) throw new Error(body?.error ?? `${r.status} ${r.statusText}`);
  return body as T;
}

export function useFetch<T>(path: string | null): { data?: T; error?: string; reload: () => void } {
  const [state, setState] = useState<{ data?: T; error?: string }>({});
  const [n, setN] = useState(0);
  useEffect(() => {
    if (!path) return;
    let alive = true;
    getJSON<T>(path).then((data) => alive && setState({ data }), (e) => alive && setState({ error: String(e.message ?? e) }));
    return () => {
      alive = false;
    };
  }, [path, n]);
  return { ...state, reload: () => setN((x) => x + 1) };
}

// ---------------------------------------------------------------- the run history (gui/history.py)
export interface HistoryConfig {
  config: ConfigKey;
  label: string;
  run_id: string | null;
  sha256?: string | null;
  complete: boolean;
  valid: boolean | null;
  error_type: string | null;
  n_steps: number;
  classes: [number, number, string][];
  fingerprint: string | null;
  cluster: { same_steps: number; parted_at: [number, number] | null; cluster_steps: number } | null;
  wall_s: number | null;
  vs_previous?: "same" | "differs" | null;
  previous?: string | null;
  vs_rehearsal?: "same" | "differs" | null;
}

export interface HistoryRun {
  id: string;
  op: Op;
  mode: Mode;
  started?: string;
  device?: string;
  gpu?: string;
  llama_build?: string;
  recorded_at?: string;
  done: boolean;
  error?: string;
  configs: HistoryConfig[];
  quantize?: { sha256: string | null; seconds: number | null; bytes: number | null; match: boolean | null; tensors: number;
    vs_previous?: "same" | "differs" | null; previous?: string | null };
  kind?: "rehearsal";
  file?: string;
}

export interface ClusterRef {
  id: string;
  kind: "cluster";
  op: Op;
  config: ConfigKey;
  label: string;
  run_id: string;
  valid: boolean;
  error_type: string;
  n_steps: number;
  fingerprint: string | null;
  classes: [number, number, string][];
}

export interface History {
  runs: HistoryRun[];
  references: (ClusterRef | HistoryRun)[];
  summary: { op: Op; config?: ConfigKey; label: string; runs: number; distinct: number; pass?: number;
    same_as_rehearsal?: number; match?: number }[];
  dir: string;
}

/** A finished run's events (the history's /api/trace), folded the way the stream folds them. */
export function foldEvents(events: any[]): RunState {
  const s = events.reduce(reduce, { ...EMPTY, status: "running" } as RunState);
  return s.status === "running" ? { ...s, status: "error", error: "The run stopped before the end." } : s;
}

// ---------------------------------------------------------------- the event stream of one operation
function reduce(s: RunState, ev: any): RunState {
  switch (ev.kind) {
    case "header": {
      const order: ConfigKey[] = (ev.configs ?? []).map((c: any) => c.config as ConfigKey);
      const lanes: RunState["lanes"] = {};
      for (const k of order) lanes[k] = { key: k, phase: "waiting", steps: [] };
      return { ...s, header: ev, order, lanes, mode: ev.mode };
    }
    case "phase": {
      if (s.header?.op === "quantize") return { ...s, quantize: { ...s.quantize, hashing: ev.file } };
      const lane = s.lanes[ev.config as ConfigKey];
      if (!lane) return s;
      return { ...s, active: ev.config, lanes: { ...s.lanes, [ev.config]: { ...lane, phase: ev.phase } } };
    }
    case "config": {
      const lane = s.lanes[ev.config as ConfigKey];
      if (!lane) return s;
      return { ...s, lanes: { ...s.lanes, [ev.config]: { ...lane, config: ev } } };
    }
    case "step": {
      const lane = s.lanes[ev.config as ConfigKey];
      if (!lane) return s;
      return { ...s, lanes: { ...s.lanes, [ev.config]: { ...lane, steps: [...lane.steps, ev] } } };
    }
    case "episode": {
      const lane = s.lanes[ev.config as ConfigKey];
      if (!lane) return s;
      return { ...s, lanes: { ...s.lanes, [ev.config]: { ...lane, episode: ev, phase: "done" } } };
    }
    case "input":
      return { ...s, quantize: { ...s.quantize, input: ev, hashing: undefined } };
    case "progress": {
      const t = { name: ev.tensor, from: ev.from, to: ev.to };
      return { ...s, quantize: { ...s.quantize, progress: ev, tensors: [...s.quantize.tensors, t] } };
    }
    case "output":
      return { ...s, quantize: { ...s.quantize, output: ev, hashing: undefined } };
    case "compare":
      return { ...s, quantize: { ...s.quantize, compare: ev } };
    case "done":
      return { ...s, status: "done", active: undefined, outDir: ev.out_dir };
    case "error":
      return { ...s, status: "error", error: ev.message, active: undefined };
    default:
      return s;
  }
}

/** One operation's run: start(mode) opens the event stream; the server runs it live or replays the rehearsal. */
export function useRun(op: Op) {
  const [state, setState] = useState<RunState>(EMPTY);
  const es = useRef<EventSource | null>(null);

  const stop = useCallback(() => {
    es.current?.close();
    es.current = null;
  }, []);

  const start = useCallback(
    (mode: Mode) => {
      stop();
      setState({ ...EMPTY, status: "running", mode, startedAt: Date.now() });
      const src = new EventSource(`/api/stream?op=${op}&mode=${mode}`);
      es.current = src;
      src.onmessage = (m) => {
        const ev = JSON.parse(m.data);
        setState((s) => reduce(s, ev));
        if (ev.kind === "done" || ev.kind === "error") stop();
      };
      src.onerror = () => {
        // the server answers 409 when another run holds the GPU, or the connection dropped
        setState((s) => (s.status === "running" ? { ...s, status: "error", error: s.error ?? "The run could not start or the connection dropped. Another run may still be in progress; try again, or use the replay." } : s));
        stop();
      };
    },
    [op, stop],
  );

  useEffect(() => stop, [stop]);
  return { state, start, stop };
}

// ---------------------------------------------------------------- small formatting helpers
export const fmtBytes = (b: number) =>
  b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(0)} MB` : `${(b / 1e3).toFixed(0)} kB`;
export const fmtInt = (n: number) => n.toLocaleString("en-US");
export const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
export const fnName = (call: string) => call.split("(", 1)[0];
