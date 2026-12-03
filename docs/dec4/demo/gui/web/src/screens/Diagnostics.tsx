import { ArrowRight, ChartGantt, Check, CircleDashed, EqualNot, FileClock, Laptop, Server } from "lucide-react";
import { useMemo, useState } from "react";
import type { ReactNode } from "react";
import { StepDrawer } from "../components/StepDrawer";
import { Button, ClassBadge, cx, Dot, Hash, Note, Panel, Tip, Verdict } from "../components/ui";
import type { ClusterRef, ConfigKey, History, HistoryConfig, HistoryRun, Lane, Op, RunState, Step } from "../lib/api";
import { fmtInt, fnName, foldEvents, pct, useFetch } from "../lib/api";
import { info, LANE_STYLE } from "../lib/classes";
import { Missing, Screen } from "./Screen";

const OP_NAME: Record<Op, string> = { break: "BF16 vs Q4_0", repair: "Repair R1", quantize: "Quantize", confidence: "Token probabilities" };
const shortErr = (e?: string | null) => (e ?? "").replace(/^multi_turn:/, "");
const median = (xs: number[]) => {
  const v = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return NaN;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
};
const fmtS = (s: number) => (s >= 10 ? `${s.toFixed(1)} s` : `${s.toFixed(2)} s`);
const fmtMs = (ms: number) => `${fmtInt(Math.round(ms))} ms`;

// ---------------------------------------------------------------- the step timeline of one episode
interface Seg { start: number; end: number; prep: number; prefill: number; decode: number; rest: number; tool: number; s: Step }

/** Each step's wall-clock span, split as llama-server reports it: prompt build and tokenize, prefill (the whole
 *  prompt, since cache_prompt is off), decode, then the tool calls run before the step is logged. A recording without
 *  wall-clock stamps (the terminal demo's rehearsal) is laid end to end from each step's request time. */
function segments(steps: Step[]): { segs: Seg[]; stamped: boolean } {
  const stamped = steps.every((s) => s.span);
  let t = 0;
  const segs = steps.map((s) => {
    const lat = (s.latency_ms ?? 0) / 1000, pre = (s.ttft_ms ?? 0) / 1000, dec = (s.decode_ms ?? 0) / 1000;
    const start = stamped ? s.span!.start : t;
    const end = stamped ? s.span!.end : t + lat;
    const logged = stamped ? s.span!.logged : end;
    t = logged;
    const prep = Math.max(0, end - start - lat);
    return { start, end, prep, prefill: pre, decode: dec, rest: Math.max(0, lat - pre - dec), tool: Math.max(0, logged - end), s };
  });
  return { segs, stamped };
}

function niceStep(max: number) {
  for (const st of [0.5, 1, 2, 5, 10, 20, 30, 60]) if (max / st <= 8) return st;
  return 120;
}

function stepLabel(s: Step) {
  if (s.decoded_calls.length) return s.decoded_calls.map(fnName).join(", ");
  return info(s.failure_class).failure ? info(s.failure_class).short : s.failure_class === "end_turn" ? "text reply, closes turn" : info(s.failure_class).short;
}

function Waterfall({ lanes, onSelect, selected }: {
  lanes: Lane[]; onSelect: (key: ConfigKey, s: Step) => void; selected: { key: ConfigKey; s: Step } | null;
}) {
  const data = lanes.map((l) => ({ lane: l, ...segments(l.steps) }));
  const tmax = Math.max(1, ...data.flatMap((d) => d.segs.map((g) => g.start + (g.end - g.start) + g.tool)));
  const st = niceStep(tmax);
  const top = Math.ceil(tmax / st) * st;
  const ticks = Array.from({ length: Math.round(top / st) + 1 }, (_, i) => i * st);
  const x = (t: number) => `${(t / top) * 100}%`;
  const w = (d: number) => `${(d / top) * 100}%`;
  const unstamped = data.some((d) => !d.stamped);
  return (
    <div className="space-y-2">
      <div className="grid grid-cols-[220px_minmax(0,1fr)_64px_270px] items-end gap-x-4 px-5">
        <span className="text-[13px] font-semibold uppercase tracking-[0.05em] text-muted">step</span>
        <div className="relative h-5">
          {ticks.map((t) => (
            <span key={t} className={cx("num absolute whitespace-nowrap text-[13px] text-muted", t === 0 ? "" : t === top ? "-translate-x-full" : "-translate-x-1/2")} style={{ left: x(t) }}>{t === 0 ? "0" : `${t} s`}</span>
          ))}
        </div>
        <span className="text-right text-[13px] font-semibold uppercase tracking-[0.05em] text-muted">prompt</span>
        <span className="text-[13px] font-semibold uppercase tracking-[0.05em] text-muted">class</span>
      </div>
      {data.map(({ lane, segs }) => {
        const L = LANE_STYLE[lane.key];
        const ep = lane.episode;
        let lastTurn = -1;
        return (
          <section key={lane.key} className="rounded-xl border border-line bg-surface">
            <header className="flex items-center justify-between gap-4 border-b border-line px-5 py-2.5" style={{ boxShadow: `inset 3px 0 0 ${L.color}` }}>
              <span className="flex items-center gap-2 text-[16px] font-bold"><Dot color={L.color} /> {L.name} <span className="text-[14px] font-normal text-muted">{L.role}</span></span>
              <span className="flex items-center gap-3 text-[14px] text-ink-2">
                {segs.length > 0 && <span className="num">{segs.length} steps · {fmtS(segs[segs.length - 1].end + segs[segs.length - 1].tool)}</span>}
                {ep && <Verdict valid={ep.valid} error={shortErr(ep.error_type)} size="sm" />}
              </span>
            </header>
            <div className="py-1.5">
              {segs.map((g) => {
                const s = g.s;
                const newTurn = s.turn !== lastTurn;
                lastTurn = s.turn;
                const isSel = selected?.key === lane.key && selected.s.turn === s.turn && selected.s.step === s.step;
                const bad = info(s.failure_class).failure;
                return (
                  <div key={`${s.turn}:${s.step}`}>
                    {newTurn && (
                      <div className="grid grid-cols-[220px_minmax(0,1fr)_64px_270px] gap-x-4 px-5 pt-1.5">
                        <span className="text-[12.5px] font-bold uppercase tracking-[0.06em] text-muted">Turn {s.turn + 1}</span>
                        <div className="relative">
                          {ticks.map((t) => <span key={t} className="absolute inset-y-0 w-px bg-line/70" style={{ left: x(t) }} />)}
                        </div>
                        <span />
                        <span />
                      </div>
                    )}
                    <button type="button" onClick={() => onSelect(lane.key, s)}
                      className={cx("grid w-full grid-cols-[220px_minmax(0,1fr)_64px_270px] items-center gap-x-4 px-5 py-[3px] text-left transition-colors duration-100 hover:bg-ground/70",
                        isSel && "bg-ground")}>
                      <span className="flex min-w-0 items-center gap-2 text-[14px]">
                        <span className="num shrink-0 text-muted">s{s.step + 1}</span>
                        <span className={cx("truncate", s.decoded_calls.length ? "mono text-[13.5px] text-ink" : bad ? "text-bad-ink" : "text-ink-2")}>{stepLabel(s)}</span>
                      </span>
                      <Tip side="top" text={<SpanTip g={g} />}>
                        <span className="relative block h-[22px]">
                          {ticks.map((t) => <span key={t} className="absolute inset-y-0 w-px bg-line/70" style={{ left: x(t) }} />)}
                          <span className="absolute top-[4px] flex h-[14px] overflow-hidden rounded-[3px]" style={{ left: x(g.start), width: w(g.end - g.start) }}>
                            <span className="h-full shrink-0 bg-line-strong" style={{ width: `${(g.prep / (g.end - g.start)) * 100}%` }} />
                            <span className="h-full shrink-0 border-l-2 border-surface" style={{ width: `${(g.prefill / (g.end - g.start)) * 100}%`, background: `color-mix(in oklab, ${L.color} 42%, white)` }} />
                            <span className="h-full shrink-0 border-l-2 border-surface" style={{ width: `${(g.decode / (g.end - g.start)) * 100}%`, background: L.color }} />
                          </span>
                          {s.execution_results.length > 0 && (
                            <span className="absolute top-[5px] size-[12px] rotate-45 rounded-[2px] bg-ink" style={{ left: `calc(${x(g.end + g.tool)} + 5px)` }} aria-label="tool call ran" />
                          )}
                          {bad && <span className="absolute top-[2px] h-[18px] w-[3px] rounded-full bg-bad" style={{ left: `calc(${x(g.end)} + 5px)` }} />}
                        </span>
                      </Tip>
                      <span className="num text-right text-[13.5px] text-ink-2">{s.prompt_tokens != null ? fmtInt(s.prompt_tokens) : "–"}</span>
                      <span className="min-w-0"><ClassBadge cls={s.failure_class} size="sm" withShort={false} /></span>
                    </button>
                  </div>
                );
              })}
            </div>
          </section>
        );
      })}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 px-1 text-[14px] text-ink-2">
        <Key swatch={<span className="inline-block h-3 w-5 rounded-[2px] bg-line-strong" />}>prompt build and tokenize</Key>
        <Key swatch={<span className="inline-flex h-3 w-5 overflow-hidden rounded-[2px]"><span className="h-full w-1/2" style={{ background: "color-mix(in oklab, var(--color-bf16) 42%, white)" }} /><span className="h-full w-1/2" style={{ background: "color-mix(in oklab, var(--color-q40) 42%, white)" }} /></span>}>prefill (the whole prompt)</Key>
        <Key swatch={<span className="inline-flex h-3 w-5 overflow-hidden rounded-[2px]"><span className="h-full w-1/2 bg-bf16" /><span className="h-full w-1/2 bg-q40" /></span>}>decode (the output tokens)</Key>
        <Key swatch={<span className="inline-block size-2.5 rotate-45 rounded-[1px] bg-ink" />}>tool call ran (bfcl's executor)</Key>
        <Key swatch={<span className="inline-block h-3.5 w-[3px] rounded-full bg-bad" />}>failure class</Key>
        {unstamped && <span className="text-muted">This recording has no wall-clock stamps: steps are laid end to end from their request times.</span>}
      </div>
    </div>
  );
}

function Key({ swatch, children }: { swatch: ReactNode; children: ReactNode }) {
  return <span className="inline-flex items-center gap-2">{swatch}{children}</span>;
}

function SpanTip({ g }: { g: Seg }) {
  const s = g.s;
  const rows: [string, string][] = [
    ["step (generate call)", fmtMs((g.end - g.start) * 1000)],
    ["prompt build, tokenize", fmtMs(g.prep * 1000)],
    [`prefill, ${fmtInt(s.prompt_tokens ?? 0)} tokens`, fmtMs(g.prefill * 1000)],
    [`decode, ${fmtInt(s.completion_tokens ?? 0)} tokens`, fmtMs(g.decode * 1000)],
  ];
  if (s.execution_results.length) rows.push(["tool calls, then logged", `${(g.tool * 1000).toFixed(1)} ms`]);
  return (
    <span className="block min-w-[260px]">
      <span className="mb-1 block font-semibold">Turn {s.turn + 1}, step {s.step + 1} · {s.failure_class}</span>
      {rows.map(([k, v]) => (
        <span key={k} className="flex justify-between gap-6"><span className="opacity-80">{k}</span><span className="num">{v}</span></span>
      ))}
      <span className="mt-1 block opacity-70">Click for the step's output and classification.</span>
    </span>
  );
}

// ---------------------------------------------------------------- the signals a serving dashboard tracks
function Signals({ lanes, ctx }: { lanes: Lane[]; ctx: number }) {
  const rows = lanes.map((l) => {
    const st = l.steps.filter((s) => s.latency_ms != null);
    const { segs } = segments(l.steps);
    const stepS = segs.map((g) => g.end - g.start);
    const prefill = st.reduce((a, s) => a + (s.ttft_ms ?? 0), 0) / 1000;
    const total = stepS.reduce((a, b) => a + b, 0);
    const last = segs[segs.length - 1];
    return {
      lane: l, n: l.steps.length, failing: l.steps.filter((s) => info(s.failure_class).failure).length,
      episode: last ? last.end + last.tool : NaN,
      p50: median(stepS), max: Math.max(...stepS),
      prefillShare: total ? prefill / total : NaN,
      prefillTps: median(st.map((s) => (s.prompt_tokens ?? 0) / ((s.ttft_ms ?? 0) / 1000))),
      decodeTps: median(st.filter((s) => (s.decode_ms ?? 0) > 0).map((s) => (s.completion_tokens ?? 0) / ((s.decode_ms ?? 1) / 1000))),
      tin: st.reduce((a, s) => a + (s.prompt_tokens ?? 0), 0), tout: st.reduce((a, s) => a + (s.completion_tokens ?? 0), 0),
      peak: Math.max(0, ...st.map((s) => (s.prompt_tokens ?? 0) + (s.completion_tokens ?? 0))),
    };
  });
  const H = ({ children, tip }: { children: ReactNode; tip: string }) => (
    <th className="px-3 py-2 text-right font-medium"><Tip text={tip}><span tabIndex={0} className="cursor-help underline decoration-line-strong decoration-dotted underline-offset-4">{children}</span></Tip></th>
  );
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-[14.5px]">
        <thead>
          <tr className="text-left text-[13px] text-muted">
            <th className="px-5 py-2 font-medium">configuration</th>
            <H tip="Steps the classifier marked as failures, of all steps in the episode">failing steps</H>
            <H tip="Wall time of the whole episode on this laptop, all turns">episode</H>
            <H tip="Median and slowest generate call (prompt build, prefill, decode)">step p50 · max</H>
            <H tip="Share of the generate time spent reading the prompt. cache_prompt is off by protocol, so every step reads the whole conversation again">prefill share</H>
            <H tip="Median prompt tokens read per second (llama-server's prefill timing)">prefill tok/s</H>
            <H tip="Median output tokens per second (llama-server's decode timing)">decode tok/s</H>
            <H tip="Prompt tokens read and output tokens generated, summed over the steps">tokens in · out</H>
            <th className="px-5 py-2 text-right font-medium"><Tip text={`Largest prompt plus output of any step, against the ${fmtInt(ctx)}-token context the spec sets`}><span tabIndex={0} className="cursor-help underline decoration-line-strong decoration-dotted underline-offset-4">peak context</span></Tip></th>
          </tr>
        </thead>
        <tbody className="num">
          {rows.map((r) => {
            const L = LANE_STYLE[r.lane.key];
            return (
              <tr key={r.lane.key} className="border-t border-line/70">
                <td className="px-5 py-2.5"><span className="flex items-center gap-2 font-semibold"><Dot color={L.color} />{L.name}</span></td>
                <td className={cx("px-3 text-right", r.failing ? "font-semibold text-bad-ink" : "text-ink-2")}>{r.failing} of {r.n}</td>
                <td className="px-3 text-right">{Number.isFinite(r.episode) ? fmtS(r.episode) : "–"}</td>
                <td className="px-3 text-right">{Number.isFinite(r.p50) ? `${fmtS(r.p50)} · ${fmtS(r.max)}` : "–"}</td>
                <td className="px-3 text-right">{Number.isFinite(r.prefillShare) ? pct(r.prefillShare) : "–"}</td>
                <td className="px-3 text-right">{Number.isFinite(r.prefillTps) ? fmtInt(Math.round(r.prefillTps)) : "–"}</td>
                <td className="px-3 text-right">{Number.isFinite(r.decodeTps) ? fmtInt(Math.round(r.decodeTps)) : "–"}</td>
                <td className="px-3 text-right">{fmtInt(r.tin)} · {fmtInt(r.tout)}</td>
                <td className="px-5 text-right">{fmtInt(r.peak)} <span className="text-muted">({pct(r.peak / ctx, 1)})</span></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** Prompt tokens at each step: the conversation the model re-reads grows turn by turn. */
function ContextChart({ lanes }: { lanes: Lane[] }) {
  const W = 1000, H = 190, pl = 58, pr = 92, pt = 14, pb = 30;
  const n = Math.max(...lanes.map((l) => l.steps.length), 1);
  const vals = lanes.flatMap((l) => l.steps.map((s) => s.prompt_tokens ?? 0));
  const vmax = Math.max(1, ...vals), vmin = Math.min(...vals);
  const range = vmax - vmin;
  const yst = range > 4000 ? 1000 : range > 1500 ? 500 : range > 600 ? 250 : 100;
  const ymin = Math.max(0, Math.floor((vmin - range * 0.1) / yst) * yst);
  const ymax = Math.ceil((vmax + range * 0.12) / yst) * yst;
  const X = (i: number) => pl + (n === 1 ? 0 : (i / (n - 1)) * (W - pl - pr));
  const Y = (v: number) => pt + (1 - (v - ymin) / (ymax - ymin)) * (H - pt - pb);
  const yt = Array.from({ length: Math.round((ymax - ymin) / yst) + 1 }, (_, i) => ymin + i * yst);
  const [hover, setHover] = useState<{ key: ConfigKey; i: number } | null>(null);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label="Prompt tokens at each step, per configuration">
      {yt.map((v) => (
        <g key={v}>
          <line x1={pl} x2={W - pr} y1={Y(v)} y2={Y(v)} stroke="var(--color-line)" strokeWidth={1} />
          <text x={pl - 8} y={Y(v) + 4} textAnchor="end" fontSize={12.5} fill="var(--color-muted)" className="num">{fmtInt(v)}</text>
        </g>
      ))}
      {Array.from({ length: n }, (_, i) => (
        <text key={i} x={X(i)} y={H - 8} textAnchor="middle" fontSize={12.5} fill="var(--color-muted)" className="num">{i + 1}</text>
      ))}
      <text x={pl - 8} y={H - 8} textAnchor="end" fontSize={12.5} fill="var(--color-muted)">step</text>
      {lanes.map((l) => {
        const L = LANE_STYLE[l.key];
        const pts = l.steps.map((s, i) => [X(i), Y(s.prompt_tokens ?? 0)] as const);
        if (!pts.length) return null;
        const last = pts[pts.length - 1];
        return (
          <g key={l.key}>
            <polyline points={pts.map((p) => p.join(",")).join(" ")} fill="none" stroke={L.color} strokeWidth={2} strokeLinejoin="round" />
            {pts.map(([x, y], i) => {
              const s = l.steps[i];
              const on = hover?.key === l.key && hover.i === i;
              return (
                <g key={i} onMouseEnter={() => setHover({ key: l.key, i })} onMouseLeave={() => setHover(null)}>
                  <circle cx={x} cy={y} r={14} fill="transparent" />
                  <circle cx={x} cy={y} r={on ? 6 : 4.5} fill={L.color} stroke="var(--color-surface)" strokeWidth={2}>
                    <title>{`${L.name} · turn ${s.turn + 1}, step ${s.step + 1}`}</title>
                  </circle>
                </g>
              );
            })}
            {(() => {
              const i = pts.length - 1;
              const other = lanes.find((o) => o.key !== l.key && o.steps[i]);
              const near = other && Math.abs(Y(other.steps[i].prompt_tokens ?? 0) - last[1]) < 18;
              const atEnd = i === n - 1;
              return near || !atEnd
                ? <text x={last[0]} y={last[1] - 12} textAnchor="middle" fontSize={13.5} fontWeight={700} fill="var(--color-ink)">{L.name}</text>
                : <text x={last[0] + 10} y={last[1] + 4} fontSize={13.5} fontWeight={700} fill="var(--color-ink)">{L.name}</text>;
            })()}
          </g>
        );
      })}
      {hover && (() => {
        const l = lanes.find((x) => x.key === hover.key)!;
        const s = l.steps[hover.i];
        const x = X(hover.i), y = Y(s.prompt_tokens ?? 0);
        const label = `${LANE_STYLE[l.key].name} · turn ${s.turn + 1}, step ${s.step + 1} · ${fmtInt(s.prompt_tokens ?? 0)} prompt tokens`;
        const tw = label.length * 7.4 + 20;
        const tx = Math.min(Math.max(x - tw / 2, pl), W - pr - tw);
        return (
          <g pointerEvents="none">
            <rect x={tx} y={Math.max(2, y - 40)} width={tw} height={26} rx={6} fill="var(--color-ink)" />
            <text x={tx + 10} y={Math.max(2, y - 40) + 17.5} fontSize={13} fill="var(--color-surface)">{label}</text>
          </g>
        );
      })()}
    </svg>
  );
}

// ---------------------------------------------------------------- screen: trace and signals
export function TraceScreen({ runId, setRunId }: { runId: string | null; setRunId: (id: string) => void }) {
  const hist = useFetch<History>("/api/history");
  const choices = useMemo(() => {
    const live = (hist.data?.runs ?? []).filter((r) => r.op === "break" && r.done);
    const reh = (hist.data?.references ?? []).find((r) => r.id === "rehearsal/break") as HistoryRun | undefined;
    const c = live.map((r) => ({ id: r.id, label: `Live run on this laptop · ${r.started} · ${r.configs.map((c) => `${c.label} ${c.valid ? "pass" : "fail"}`).join(", ")}` }));
    if (reh) c.push({ id: reh.id, label: `Rehearsal file · recorded ${reh.recorded_at}` });
    return c;
  }, [hist.data]);
  const id = runId && choices.some((c) => c.id === runId) ? runId : choices[0]?.id ?? (hist.data || hist.error ? "rehearsal/break" : null);
  const tr = useFetch<{ id: string; events: unknown[] }>(id ? `/api/trace?id=${encodeURIComponent(id)}` : null);
  const run: RunState | undefined = useMemo(() => (tr.data && tr.data.id === id ? foldEvents(tr.data.events) : undefined), [tr.data, id]);
  const [sel, setSel] = useState<{ key: ConfigKey; s: Step } | null>(null);
  const lanes = run ? run.order.map((k) => run.lanes[k]!).filter(Boolean) : [];
  const ctx = run?.header?.configs?.[0]?.ctx ?? 40960;
  const live = id ? !id.startsWith("rehearsal/") : false;
  const h = run?.header;

  return (
    <Screen compact title="Where each step's time goes, and what an LLM service would track"
      lede="The trace view of one episode pair: every step's generate call split into prompt build, prefill and decode as llama-server reports them, the tool calls between steps, and the per-configuration signals a serving dashboard watches (latency, throughput, tokens, context, failures).">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <label className="flex min-w-0 items-center gap-3 text-[15px]">
          <span className="font-semibold">Run</span>
          <select value={id ?? ""} onChange={(e) => setRunId(e.target.value)} disabled={!choices.length}
            className="h-10 min-w-0 max-w-[720px] rounded-lg border border-line-strong bg-surface px-3 text-[15px] hover:bg-sunk">
            {choices.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
          </select>
        </label>
        {h && (
          <span className="flex items-center gap-3 text-[14px] text-ink-2">
            <span className={cx("inline-flex h-8 items-center gap-2 rounded-lg px-3 font-bold tracking-[0.03em]",
              live ? "bg-ink text-surface" : "border border-warn bg-warn-wash text-warn-ink")}>
              {live ? <Laptop size={15} aria-hidden /> : <FileClock size={15} aria-hidden />}{live ? "RECORDED LIVE" : "REHEARSAL FILE"}
            </span>
            {h.device}{h.gpu ? `, ${h.gpu}` : ""} · llama.cpp {h.llama_build?.replace(/^.*\(build (\d+).*$/, "build $1")} · {live ? id?.split("/")[1]?.replace(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})$/, "$1-$2-$3 $4:$5:$6") : h.recorded_at}
          </span>
        )}
      </div>
      {!run ? <Missing what="the run's events" error={tr.error ?? hist.error} /> : (
        <>
          <Panel pad={false} title="Signals per configuration" aside="this laptop, one episode each: a development task, not a cost result">
            <Signals lanes={lanes} ctx={ctx} />
          </Panel>
          <Waterfall lanes={lanes} selected={sel} onSelect={(key, s) => setSel({ key, s })} />
          <Panel title="Prompt tokens at each step" aside={`axis does not start at zero · context set by the spec: ${fmtInt(ctx)} tokens`}>
            <div className="grid grid-cols-[minmax(0,1fr)_300px] items-center gap-6">
              <ContextChart lanes={lanes} />
              <div className="space-y-2 text-[14px] leading-snug text-ink-2">
                <p>Each step sends the whole conversation so far: the task's tool list, every user turn, every call and tool result. The prompt grows with every step, and so does prefill: prompt caching is off by protocol, because reusing the cache changed outputs.</p>
                {lanes.filter((l) => l.episode && !l.episode.valid).map((l) => (
                  <p key={l.key} className="text-muted">{LANE_STYLE[l.key].name} stops after {l.steps.length} steps: {shortErr(l.episode!.error_type)} at turn {l.steps[l.steps.length - 1].turn + 1}.</p>
                ))}
              </div>
            </div>
          </Panel>
        </>
      )}
      <StepDrawer sel={sel && { key: sel.key, step: sel.s }} onClose={() => setSel(null)} showTiming side={sel?.key === "bf16" ? "right" : "left"} />
    </Screen>
  );
}

// ---------------------------------------------------------------- screen: run history
function Fp({ fp }: { fp: string | null }) {
  if (!fp) return <span className="text-muted">–</span>;
  return <Tip text={<span className="mono break-all">{fp}</span>}><span tabIndex={0}><Hash value={fp} n={8} className="text-[13.5px]" /></span></Tip>;
}

function Same({ v, what }: { v?: "same" | "differs" | null; what: string }) {
  if (!v) return <span className="flex items-center gap-1.5 text-muted"><CircleDashed size={14} aria-hidden />first run</span>;
  return v === "same"
    ? <span className="flex items-center gap-1.5 text-good-ink"><Check size={15} strokeWidth={2.5} aria-hidden />same as {what}</span>
    : <span className="flex items-center gap-1.5 font-semibold text-warn-ink"><EqualNot size={15} aria-hidden />differs from {what}</span>;
}

function ClusterCell({ c }: { c: HistoryConfig }) {
  if (!c.cluster) return <span className="text-muted">no cluster record of this spec</span>;
  const { same_steps, parted_at, cluster_steps } = c.cluster;
  if (!parted_at) return <span>identical for all {same_steps} of {cluster_steps} steps</span>;
  const at = `turn ${parted_at[0] + 1}, step ${parted_at[1] + 1}`;
  return <span>{same_steps === 0 ? `parts at ${at}` : `${same_steps === 1 ? "first step" : `first ${same_steps} steps`} identical, parts at ${at}`}</span>;
}

function StepStrip({ classes }: { classes: [number, number, string][] }) {
  return (
    <span className="inline-flex items-center gap-[3px]" aria-label="steps, by failure class">
      {classes.map(([t, s, c], i) => {
        const f = info(c).failure;
        const newTurn = i > 0 && classes[i - 1][0] !== t;
        return (
          <Tip key={i} text={<>turn {t + 1}, step {s + 1}: <code>{c}</code></>}>
            <span tabIndex={0} className={cx("inline-block h-[14px] w-[9px] rounded-[2px]", f ? "bg-bad" : "bg-line-strong", newTurn && "ml-[5px]")} />
          </Tip>
        );
      })}
    </span>
  );
}

const fmtStarted = (r: HistoryRun) => (r.started ?? r.recorded_at ?? "").slice(5);

function RunRows({ r, openTrace }: { r: HistoryRun; openTrace: (id: string) => void }) {
  const q = r.quantize;
  const rehearsal = r.kind === "rehearsal";
  const head = (n: number) => (
    <td rowSpan={n} className="border-t border-line/70 px-5 py-2.5 align-top">
      <div className="font-semibold">{OP_NAME[r.op]}</div>
      <div className="num text-[13.5px] text-ink-2">{fmtStarted(r)}</div>
      <div className="text-[13px] text-muted">{rehearsal ? <code className="mono">{r.file?.split("/").pop()}</code> : r.done ? `live · build ${r.llama_build?.replace(/^.*\(build (\d+).*$/, "$1") ?? "?"}` : "stopped before the end"}</div>
    </td>
  );
  const action = (n: number) => (
    <td rowSpan={n} className="border-t border-line/70 py-2.5 pr-5 text-right align-top">
      {r.op === "break" && (r.done || rehearsal) && (
        <Button variant="secondary" onClick={() => openTrace(r.id)} icon={<ChartGantt size={15} aria-hidden />}>Trace</Button>
      )}
    </td>
  );
  if (q) {
    return (
      <tr className="align-top">
        {head(1)}
        <td className="border-t border-line/70 py-2.5 pr-3 font-semibold"><span className="flex items-center gap-2"><Dot color="var(--color-ink)" />Q4_0 file</span></td>
        <td className="border-t border-line/70 py-2.5 pr-3">
          <span className={cx("flex items-center gap-1.5", q.match ? "text-good-ink" : "text-bad-ink")}>
            {q.match ? <Check size={15} strokeWidth={2.5} aria-hidden /> : <EqualNot size={15} aria-hidden />}
            {q.match ? "same SHA-256 as the cluster's file" : "differs from the cluster's file"}
          </span>
          <div className="mt-1"><Fp fp={q.sha256} /></div>
        </td>
        <td className="border-t border-line/70 py-2.5 pr-3 text-[14px]"><Same v={q.vs_previous} what="previous" /></td>
        <td className="border-t border-line/70 py-2.5 pr-3 text-[14px] text-muted">{q.tensors} tensors, {q.seconds?.toFixed(1)} s</td>
        {action(1)}
      </tr>
    );
  }
  const n = r.configs.length || 1;
  return (
    <>
      {r.configs.map((c, i) => {
        const top = i === 0 ? "border-t border-line/70" : "";
        return (
          <tr key={c.config} className="align-top">
            {i === 0 && head(n)}
            <td className={cx(top, "py-2.5 pr-3")}><span className="flex items-center gap-2 font-semibold"><Dot color={LANE_STYLE[c.config].color} />{c.label}</span></td>
            <td className={cx(top, "py-2 pr-3")}>
              {c.complete ? <Verdict valid={!!c.valid} error={shortErr(c.error_type)} size="sm" /> : <span className="text-muted">no verdict</span>}
              <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1"><StepStrip classes={c.classes} /><Fp fp={c.fingerprint} /></div>
            </td>
            <td className={cx(top, "py-2.5 pr-3 text-[14px]")}>
              {rehearsal ? <span className="text-muted">reference for live runs</span> : (
                <span className="flex flex-col gap-0.5"><Same v={c.vs_previous} what="previous" /><Same v={c.vs_rehearsal} what="rehearsal" /></span>
              )}
            </td>
            <td className={cx(top, "py-2.5 pr-3 text-[14px] text-ink-2")}><ClusterCell c={c} /></td>
            {i === 0 && action(n)}
          </tr>
        );
      })}
    </>
  );
}

function RunTable({ rows, openTrace, empty }: { rows: HistoryRun[]; openTrace: (id: string) => void; empty: string }) {
  if (!rows.length) return <p className="px-5 py-4 text-[14px] text-muted">{empty}</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full table-fixed text-[14.5px]">
        <thead>
          <tr className="text-left text-[13px] text-muted">
            <th className="w-[160px] px-5 py-2 font-medium">run</th>
            <th className="w-[118px] font-medium">configuration</th>
            <th className="font-medium">result · steps · fingerprint</th>
            <th className="w-[186px] font-medium">repeats</th>
            <th className="w-[228px] font-medium">against the cluster's run</th>
            <th className="w-[112px] pr-5" />
          </tr>
        </thead>
        <tbody>{rows.map((r) => <RunRows key={r.id} r={r} openTrace={openTrace} />)}</tbody>
      </table>
    </div>
  );
}

const OP_ORDER: Op[] = ["quantize", "break", "repair", "confidence"];

export function HistoryScreen({ openTrace, goLive }: { openTrace: (id: string) => void; goLive: () => void }) {
  const h = useFetch<History>("/api/history");
  const d = h.data;
  const cluster = (d?.references ?? []).filter((r): r is ClusterRef => (r as ClusterRef).kind === "cluster");
  const rehearsals = (d?.references ?? []).filter((r): r is HistoryRun => (r as HistoryRun).kind === "rehearsal");
  const chron = [...(d?.runs ?? [])].reverse();
  const groups = OP_ORDER.map((op) => ({ op, items: (d?.summary ?? []).filter((s) => s.op === op) })).filter((g) => g.items.length);
  return (
    <Screen compact title="Every live run, tracked and compared"
      lede={<>Each live run this app makes keeps its full event log beside the step logs (<code className="mono text-[14px]">{d?.dir ?? "runs/demo_gui"}/…</code>, not in git). An episode's fingerprint is SHA-256 over its steps in order: the prompt's token ids and the raw output at every step. The same fingerprint means the same prompts and the same outputs, step for step.</>}>
      {!d ? <Missing what="the run history" error={h.error} /> : (
        <>
          {groups.length === 0 ? (
            <div className="flex items-center justify-between gap-4 rounded-xl border border-dashed border-line-strong bg-surface px-6 py-5 text-[15px] text-ink-2">
              <span>No live runs recorded yet. Each live run of Quantize, BF16 vs Q4_0 or Repair R1 is listed here when it ends.</span>
              <Button variant="secondary" onClick={goLive} icon={<ArrowRight size={15} aria-hidden />}>BF16 vs Q4_0</Button>
            </div>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fit,minmax(250px,1fr))] gap-4">
              {groups.map((g) => {
                const runsHere = chron.filter((r) => r.op === g.op);
                return (
                  <section key={g.op} className="rounded-xl border border-line bg-surface px-5 py-4">
                    <div className="flex items-baseline justify-between gap-3">
                      <span className="text-[16px] font-bold">{OP_NAME[g.op]}</span>
                      <span className="num text-[14px] text-muted">{g.items[0].runs} live {g.items[0].runs === 1 ? "run" : "runs"}</span>
                    </div>
                    <div className="mt-3 space-y-3">
                      {g.items.map((s) => {
                        const fps = g.op === "quantize" ? runsHere.map((r) => r.quantize?.sha256 ?? null).filter(Boolean)
                          : runsHere.map((r) => r.configs.find((c) => c.config === s.config && c.complete)?.fingerprint ?? null).filter(Boolean);
                        const first = fps[0];
                        const color = s.config ? LANE_STYLE[s.config].color : "var(--color-ink)";
                        return (
                          <div key={s.label}>
                            <div className="flex items-center justify-between gap-3">
                              <span className="flex items-center gap-2 font-semibold"><Dot color={color} />{s.label}</span>
                              <span className={cx("text-[15px] font-bold", s.distinct > 1 && "text-warn-ink")}>
                                {s.distinct === 1 ? (s.runs === 1 ? "1 output" : "identical every run") : `${s.distinct} different outputs`}
                              </span>
                            </div>
                            <div className="mt-1.5 flex flex-col items-start gap-1">
                              <span className="flex flex-wrap gap-[4px]" aria-label="runs, oldest first">
                                {fps.map((fp, i) => (
                                  <Tip key={i} text={<>run {i + 1}: <span className="mono">{fp?.slice(0, 12)}</span>{fp === first ? "" : " (differs from run 1)"}</>}>
                                    <span tabIndex={0} className="inline-block size-[14px] rounded-[3px]"
                                      style={fp === first ? { background: color } : { boxShadow: "inset 0 0 0 2px var(--color-bad)" }} />
                                  </Tip>
                                ))}
                              </span>
                              <span className="text-[13.5px] text-ink-2">
                                {g.op === "quantize" ? <>= cluster's file <b className="num">{s.match}</b>/{s.runs}</>
                                  : <>pass <b className="num">{s.pass}</b>/{s.runs} · = rehearsal <b className="num">{s.same_as_rehearsal}</b>/{s.runs}</>}
                              </span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </section>
                );
              })}
            </div>
          )}

          <Panel pad={false} title="Runs on this laptop" aside={`${d.runs.length} live ${d.runs.length === 1 ? "run" : "runs"}, newest first`}>
            <RunTable rows={d.runs} openTrace={openTrace} empty="No live runs yet." />
          </Panel>

          <Panel pad={false} title="What each run is compared with">
            <RunTable rows={rehearsals} openTrace={openTrace} empty="No rehearsal files." />
            <div className="border-t border-line px-5 py-3">
              <div className="mb-2 flex items-center gap-2 text-[14px] font-semibold"><Server size={15} aria-hidden /> The cluster's recorded runs of the same specs (worked example)</div>
              <div className="space-y-1.5">
                {cluster.map((c) => (
                  <div key={c.id} className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[14px]">
                    <span className="flex w-[92px] shrink-0 items-center gap-2 font-semibold"><Dot color={LANE_STYLE[c.config].color} />{c.label}</span>
                    <Verdict valid={c.valid} error={shortErr(c.error_type)} size="sm" />
                    <StepStrip classes={c.classes} />
                    <Fp fp={c.fingerprint} />
                    <span className="text-muted">run <code className="mono">{c.run_id}</code>, another GPU and llama.cpp build: the same prompts until the sampled outputs part</span>
                  </div>
                ))}
              </div>
            </div>
          </Panel>
          <Note>This is the regression check an experiment tracker runs: a new run of the same spec and seed that differs from the previous one is flagged. On one machine and one build, a difference points to the code path, not the model.</Note>
        </>
      )}
    </Screen>
  );
}
