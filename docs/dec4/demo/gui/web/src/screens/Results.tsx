import { ArrowDown, ArrowUp, Check, Lock, Minus, X } from "lucide-react";
import { Fragment } from "react";
import { cx, Note, Panel, Stat, Tip } from "../components/ui";
import { fmtInt, pct } from "../lib/api";
import type { Data } from "../lib/data";
import { Missing, Screen } from "./Screen";

const SERIES: Record<string, string> = { BF16: "var(--color-bf16)", "Q4_0-pure": "var(--color-q40)", Q4_K_M: "var(--color-qkm)", IQ4_XS: "var(--color-iq4)" };
const FMT_LABEL: Record<string, string> = { "Q4_0-pure": "Q4_0 (pure)", Q4_K_M: "Q4_K_M", IQ4_XS: "IQ4_XS" };

// diverging scale of the damage map figure: blue (fewer failures) <-> grey (same) <-> red (more), in log ratio
function mix(a: number[], b: number[], t: number) {
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`;
}
const BLUE = [42, 120, 214], MID = [240, 239, 236], RED = [227, 73, 72];
function diverging(ratio: number) {
  const t = Math.max(-1, Math.min(1, Math.log2(ratio)));   // clamp at 0.5 and 2, as the figure does
  return t < 0 ? mix(MID, BLUE, -t * 0.85) : mix(MID, RED, t * 0.85);
}

// ---------------------------------------------------------------- damage map (shot 7)
export function DamageScreen({ data }: { data?: Data }) {
  const d = data?.damage;
  if (!d || d.error) return <Screen title="Damage map"><Missing what="the damage map" error={d?.error} /></Screen>;
  return (
    <Screen title="Where 4-bit hurts: any-failure step rate, 4-bit over BF16"
      lede="Each cell is the ratio of failing steps per step, 4-bit over the BF16 reference, paired by task and seed, with a 95% cluster-bootstrap interval over tasks. Red means more failures than BF16. Hover a cell for the rates and the classes that moved.">
      <div className="flex items-center gap-2 text-[14px] text-warn-ink"><span className="rounded-md border border-warn bg-warn-wash px-2 py-0.5 font-semibold">Development data, preview</span><span className="text-ink-2">seeds 1 to 4; BFCL multi-turn and τ² verified. The confirmatory numbers are on Registered tests.</span></div>
      <div className="grid grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)] gap-5">
        <Panel title="Ratio of failing steps, 4-bit / BF16" aside="95% CI">
          <div className="grid grid-cols-[150px_repeat(3,minmax(0,1fr))] gap-1.5">
            <div />
            {d.formats.map((f) => <div key={f} className="pb-1 text-center text-[14px] font-semibold text-ink-2">{FMT_LABEL[f]}</div>)}
            {d.rows.map((r) => (
              <Fragment key={r.model}>
                <div className="flex items-center text-[15px] font-semibold">{r.name}</div>
                {d.formats.map((f) => {
                  const c = r.cells[f];
                  if (!c) return <div key={f} className="rounded-md bg-sunk" />;
                  const excl = c.ci[0] > 1 || c.ci[1] < 1;
                  return (
                    <Tip key={f} text={<div className="space-y-1">
                      <div className="font-semibold">{r.name}, {FMT_LABEL[f]}</div>
                      <div>failing steps per 100: BF16 {c.rate_ref.toFixed(1)}, 4-bit {c.rate_4bit.toFixed(1)}</div>
                      <div>{fmtInt(c.pairs)} paired episodes over {fmtInt(c.tasks)} tasks</div>
                      {c.shifts.length > 0 && <div>classes whose rate moved (CI excludes 1): {c.shifts.join(", ")}</div>}
                    </div>}>
                      <button type="button" className={cx("flex h-[66px] flex-col items-center justify-center rounded-md text-ink transition-shadow hover:shadow-[0_0_0_2px_var(--color-ink)]", excl && "ring-1 ring-inset ring-ink/25")}
                        style={{ background: diverging(c.ratio) }}>
                        <span className="num text-[19px] font-bold leading-none">{c.ratio.toFixed(2)}</span>
                        <span className="num mt-1 text-[13px] text-ink-2">[{c.ci[0].toFixed(2)}, {c.ci[1].toFixed(2)}]</span>
                      </button>
                    </Tip>
                  );
                })}
              </Fragment>
            ))}
          </div>
          <Legend />
        </Panel>
        <Panel title="Episode success, % of episodes" aside="mean ± 1 SD over seeds; own scale per model">
          <div className="grid grid-cols-3 gap-x-5 gap-y-6">
            {d.rows.map((r) => <SuccessBars key={r.model} name={r.name} success={r.success} />)}
          </div>
          <div className="mt-5 flex flex-wrap gap-x-5 gap-y-1 text-[14px] text-ink-2">
            {Object.entries(SERIES).map(([k, c]) => <span key={k} className="inline-flex items-center gap-1.5"><span className="inline-block size-2.5 rounded-sm" style={{ background: c }} />{k}</span>)}
          </div>
        </Panel>
      </div>
    </Screen>
  );
}

function Legend() {
  const stops = [0.5, 0.75, 1, 1.5, 2];
  return (
    <div className="mt-4 flex items-center gap-3 text-[14px] text-ink-2">
      <span className="inline-flex items-center gap-1"><ArrowDown size={13} />fewer failures</span>
      <div className="flex h-3 flex-1 overflow-hidden rounded-full">
        {Array.from({ length: 40 }, (_, i) => <span key={i} className="flex-1" style={{ background: diverging(2 ** (-1 + (2 * i) / 39)) }} />)}
      </div>
      <span className="inline-flex items-center gap-1">more failures<ArrowUp size={13} /></span>
      <span className="num text-muted">{stops.join(" · ")}</span>
    </div>
  );
}

function SuccessBars({ name, success }: { name: string; success: Record<string, { mean: number; sd: number; n: number }> }) {
  const keys = Object.keys(SERIES).filter((k) => success[k]);
  const max = Math.max(...keys.map((k) => success[k].mean + success[k].sd), 1e-6) * 1.12;
  const W = 200, H = 110, TOP = 18;
  const bw = W / keys.length;
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between">
        <span className="text-[14px] font-semibold">{name}</span>
      </div>
      <svg viewBox={`0 ${-TOP} ${W} ${H + TOP + 2}`} className="w-full" role="img" aria-label={`${name} episode success by format`}>
        <line x1="0" x2={W} y1={H} y2={H} stroke="var(--color-line-strong)" />
        {keys.map((k, i) => {
          const s = success[k];
          const h = (s.mean / max) * H;
          const x = i * bw + bw * 0.14;
          const w = bw * 0.72;
          const top = H - ((s.mean + s.sd) / max) * H, bot = H - (Math.max(0, s.mean - s.sd) / max) * H;
          return (
            <g key={k}>
              <title>{`${k}: ${pct(s.mean, 1)} ± ${pct(s.sd, 1)} (n = ${s.n})`}</title>
              <rect x={x} y={H - h} width={w} height={h} rx="3" fill={SERIES[k]} />
              <line x1={x + w / 2} x2={x + w / 2} y1={top} y2={bot} stroke="var(--color-ink)" strokeWidth="1.2" />
              <line x1={x + w / 2 - 4} x2={x + w / 2 + 4} y1={top} y2={top} stroke="var(--color-ink)" strokeWidth="1.2" />
              <text x={x + w / 2} y={top - 5} textAnchor="middle" fontSize="13" fill="var(--color-ink)" style={{ fontVariantNumeric: "tabular-nums" }}>{(s.mean * 100).toFixed(1)}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- formats and repairs (shot 8)
function seq(v: number, max: number) {   // magnitude, one neutral hue: the reds stay for "more failures"
  const t = Math.min(1, v / max);
  return mix([248, 247, 244], [178, 172, 160], t);
}

export function KlScreen({ data }: { data?: Data }) {
  const k = data?.kl;
  if (!k || k.error) return <Screen title="Formats and repairs"><Missing what="the KL files" error={k?.error} /></Screen>;
  const max = Math.max(...k.table.flatMap((r) => r.values.filter((x): x is number => x != null)));
  return (
    <Screen title="Formats and repairs are real files on the real runtime"
      lede="Mean KL divergence of each file's next-token distribution from BF16 on WikiText-2, measured with llama.cpp on CUDA. Lower is closer to BF16. The repairs are model files too, and each is checked before it runs.">
      <Panel title="Mean KL divergence from BF16" aside="results/m3/kl_cuda_*.json" pad={false}>
        <table className="w-full text-[15px]">
          <thead>
            <tr className="text-[14px] text-muted">
              <th className="px-5 py-2 text-left font-medium">model</th>
              {k.columns.map((c) => <th key={c} className="px-2 text-right font-semibold text-ink-2">{c}</th>)}
            </tr>
          </thead>
          <tbody>
            {k.table.map((r) => (
              <tr key={r.model} className="border-t border-line/70">
                <td className="px-5 py-2 font-semibold">{r.model}</td>
                {r.values.map((v, i) => (
                  <td key={i} className="px-1 py-1">
                    <div className="num rounded-md px-2 py-1.5 text-right" style={{ background: v == null ? "transparent" : seq(v, max) }}>{v == null ? <span className="text-line-strong">–</span> : v.toFixed(3)}</div>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
      <div className="grid grid-cols-2 gap-5">
        <Panel title="R2b: layer-selective added bits" aside="target 5.5 bits per weight, within 0.1">
          <ul className="space-y-2">
            {k.r2b.map((r) => (
              <li key={r.model} className="flex items-center justify-between gap-4 text-[15px]">
                <span>{r.model}</span>
                <span className="num inline-flex items-center gap-2"><b>{r.bpw.toFixed(3)}</b> bits/weight <CheckMark ok={r.ok} /></span>
              </li>
            ))}
          </ul>
        </Panel>
        <Panel title="R3: QAD exports" aside="Q4_0 codes in the file = the trained fake-quant weights">
          <ul className="grid grid-cols-1 gap-1.5">
            {k.r3.map((r) => (
              <li key={r.export} className="flex items-center justify-between gap-4 text-[14.5px]">
                <code className="mono">{r.export}</code><CheckMark ok={r.match} />
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </Screen>
  );
}

function CheckMark({ ok }: { ok: boolean }) {
  return <span className={cx("inline-flex items-center gap-1 text-[14.5px] font-semibold", ok ? "text-good-ink" : "text-bad-ink")}>{ok ? <Check size={16} strokeWidth={3} /> : <X size={16} />}{ok ? "checked" : "fails"}</span>;
}

// ---------------------------------------------------------------- registered tests (shot 9)
function verdictTone(v: string) {
  if (v.startsWith("supported") || v.startsWith("significant")) return "good";
  if (v.includes("not")) return "neutral";
  return "neutral";
}

export function TestsScreen({ data }: { data?: Data }) {
  const t = data?.tests;
  if (!t || t.error) return <Screen title="Registered tests"><Missing what="the test results" error={t?.error} /></Screen>;
  return (
    <Screen title="Registered tests on the confirmatory holdout"
      lede="The analyses filed on OSF before the holdout ran, run as registered. Holm correction within each family. Labels are the result files' own.">
      <div className="grid grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)] gap-5">
        <Panel title="H1: 4-bit formats raise per-step failures above BF16" aside="supported / tests">
          <ul className="space-y-3">
            {t.h1.map((f) => (
              <li key={f.family}>
                <div className="flex items-baseline justify-between text-[15px]"><code className="mono font-semibold">{f.family}</code><span className="num"><b>{f.supported}</b> of {f.m}</span></div>
                <div className="mt-1 flex gap-[3px]">
                  {Array.from({ length: f.m }, (_, i) => <span key={i} className={cx("h-3 flex-1 rounded-[2px]", i < f.supported ? "bg-ink" : "bg-sunk")} />)}
                </div>
              </li>
            ))}
          </ul>
          <p className="mt-4 text-[14px] text-muted">{t.h1_label}</p>
        </Panel>
        <Panel title="RQ2 (H2): each repair against its control" aside="stage C3" pad={false}>
          <table className="w-full text-[14.5px]">
            <thead><tr className="text-left text-[13px] text-muted"><th className="px-5 py-2 font-medium">#</th><th className="font-medium">contrast</th><th className="px-3 font-medium">outcome</th><th className="px-3 font-medium">test</th><th className="text-right font-medium">p (Holm)</th><th className="px-5 font-medium">verdict</th></tr></thead>
            <tbody>
              {t.rq2.map((c) => (
                <tr key={c.id} className="border-t border-line/70">
                  <td className="num px-5 py-2 text-muted">{c.id}</td>
                  <td><b>{c.treatment}</b> <span className="text-muted">vs</span> {c.comparison}</td>
                  <td className="px-3 text-ink-2">{c.outcome}</td>
                  <td className="px-3 text-ink-2">{c.kind}</td>
                  <td className="num text-right">{c.p_holm.toFixed(4)}</td>
                  <td className="px-5"><VerdictChip v={c.verdict} /></td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="px-5 py-3 text-[14px] text-muted">{t.rq2_label}</p>
        </Panel>
      </div>
      <Panel title="RQ3: do repairs fix the underlying failures, or only the score?" aside="H3: repairs close more of the success gap than of the failure gap">
        <div className="grid grid-cols-[140px_minmax(0,1fr)_170px_170px_150px] items-center gap-x-5 gap-y-3 text-[14.5px]">
          <span className="text-[13px] text-muted">repair</span>
          <span className="text-[13px] text-muted">D = share of success gap closed − share of failure gap closed, 95% CI</span>
          <span className="text-right text-[13px] text-muted">failure gap closed</span>
          <span className="text-right text-[13px] text-muted">success gap closed</span>
          <span className="text-[13px] text-muted">verdict</span>
          <span /><ForestAxis /><span /><span /><span />
          {t.rq3.map((r) => (
            <Fragment key={r.repair}>
              <b>{r.repair}</b>
              <Forest d={r.D} ci={r.D_ci95} />
              <span className="num text-right">{pct(r.share_failure)} <span className="text-muted">[{pct(r.share_failure_ci95[0])}, {pct(r.share_failure_ci95[1])}]</span></span>
              <span className="num text-right">{pct(r.share_success)} <span className="text-muted">[{pct(r.share_success_ci95[0])}, {pct(r.share_success_ci95[1])}]</span></span>
              <VerdictChip v={r.verdict} />
            </Fragment>
          ))}
        </div>
        <p className="mt-4 text-[14px] text-muted">{t.rq3_label}</p>
      </Panel>
    </Screen>
  );
}

function VerdictChip({ v }: { v: string }) {
  const good = verdictTone(v) === "good";
  return (
    <span className={cx("inline-flex h-7 items-center gap-1.5 whitespace-nowrap rounded-md px-2 text-[14px] font-semibold", good ? "bg-good-wash text-good-ink" : "bg-sunk text-ink-2")}>
      {good ? <Check size={15} strokeWidth={3} aria-hidden /> : <Minus size={15} strokeWidth={3} aria-hidden />}{v}
    </span>
  );
}

function ForestAxis() {
  return (
    <div className="relative h-4 text-[13px] text-muted num" aria-hidden>
      {[-1, -0.5, 0, 0.5, 1].map((v) => (
        <span key={v} className="absolute -translate-x-1/2" style={{ left: `${((v + 1) / 2) * 100}%` }}>{v > 0 ? `+${v}` : v}</span>
      ))}
    </div>
  );
}

function Forest({ d, ci }: { d: number; ci: number[] }) {
  const lo = -1, hi = 1, W = 100;
  const x = (v: number) => ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * W;
  return (
    <svg viewBox={`0 0 ${W} 14`} className="h-6 w-full" preserveAspectRatio="none" role="img" aria-label={`D ${d.toFixed(2)}, CI ${ci[0].toFixed(2)} to ${ci[1].toFixed(2)}`}>
      <line x1={x(0)} x2={x(0)} y1="0" y2="14" stroke="var(--color-line-strong)" strokeWidth="0.6" vectorEffect="non-scaling-stroke" />
      <line x1={x(ci[0])} x2={x(ci[1])} y1="7" y2="7" stroke="var(--color-ink)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      <rect x={x(d) - 1.2} y="3" width="2.4" height="8" rx="1" fill="var(--color-ink)" />
    </svg>
  );
}

// ---------------------------------------------------------------- cost pipeline (shot 9b)
export function CostScreen({ data }: { data?: Data }) {
  const c = data?.cost;
  if (!c || c.error) return <Screen title="Cost pipeline"><Missing what="the C4 pilot" error={c?.error} /></Screen>;
  const wall = c.episode_wall as Record<string, { episodes: number; median: number; mean: number; total_h: number }>;
  return (
    <Screen title="The cost pipeline for 295B runs end to end"
      lede="A pilot of the C4 cost harness: the same runner and server with a profiler, on CPU and CUDA. It shows the pipeline works and what the full runs will take. Not confirmatory.">
      <ul className="flex flex-wrap gap-x-8 gap-y-2 rounded-xl border border-line bg-surface px-5 py-3.5 text-[15px] text-ink-2">
        <li><b className="text-ink">{c.pilot.model}</b>: {c.pilot.configurations} configurations × {c.pilot.backends.length} backends ({c.pilot.backends.join(", ")}), {c.pilot.reps} repetition</li>
        <li><b className="num text-ink">{c.pilot.tasks}</b> development tasks (in the holdout: {c.pilot.in_holdout}, in the cost set: {c.pilot.in_cost_set})</li>
        <li>blocks complete: <b className="num text-ink">{c.blocks.complete} of {c.blocks.ended}</b>, {c.blocks.shared_node} on a shared node, {c.blocks.warmups} warm-ups timed</li>
        <li>GPU idle power: <b className="num text-ink">{c.blocks.idle_mean_w.toFixed(1)} W</b> (pooled, {c.blocks.idle_s} s window, {c.blocks.idle_blocks} CUDA blocks)</li>
      </ul>
      <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-5">
        <Panel title="Wall time per episode, configurations pooled">
          <div className="space-y-4">
            {Object.entries(wall).map(([k, v]) => (
              <div key={k}>
                <div className="flex items-baseline justify-between text-[15px]"><code className="mono">{k}</code><span className="num">median <b>{v.median.toFixed(1)} s</b> · {v.episodes} episodes · {v.total_h.toFixed(2)} h</span></div>
                <div className="mt-1 h-3 rounded-full bg-sunk"><div className="h-full rounded-full bg-ink" style={{ width: `${Math.max(1.2, (100 * v.median) / Math.max(...Object.values(wall).map((w) => w.median)))}%` }} /></div>
              </div>
            ))}
            <p className="text-[15px]">CPU / CUDA, median episode: <b className="num">{c.cpu_over_cuda.toFixed(1)}×</b></p>
          </div>
        </Panel>
        <Panel title="Metric coverage" aside="share of step records with the field">
          <ul className="grid grid-cols-2 gap-x-6 gap-y-2 text-[15px]">
            {Object.entries(c.coverage as Record<string, number>).map(([k, v]) => (
              <li key={k} className="flex items-center justify-between"><code className="mono text-[14px]">{k}</code><span className="num font-semibold">{v.toFixed(2)}</span></li>
            ))}
            <li className="flex items-center justify-between"><code className="mono text-[14px]">extra_tokens_r2c</code><span className="text-[14px] text-muted">{c.r2c_coverage == null ? "no R2c block in the pilot" : c.r2c_coverage.toFixed(2)}</span></li>
            <li className="flex items-center justify-between"><span className="text-[14px]">memory peak recorded</span><span className="num font-semibold">{c.memory_blocks[0]} of {c.memory_blocks[1]} blocks</span></li>
          </ul>
        </Panel>
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-5">
        <Panel title={`CPU speed, ${c.speed.threads} threads against the ${c.speed.threads_c2}-thread holdout runs`} aside={`pilot's Q4_0 steps only (${c.speed.steps})`}>
          <div className="grid grid-cols-3 gap-4">
            <Stat label="prompt processing" value={`${c.speed.prefill[1].toFixed(0)} tok/s`} sub={`from ${c.speed.prefill[0].toFixed(0)}`} />
            <Stat label="decoding" value={`${c.speed.decode[1].toFixed(1)} tok/s`} sub={`from ${c.speed.decode[0].toFixed(1)}`} />
            <Stat label="time-weighted speed-up" value={`${c.speed.speedup.toFixed(2)}×`} sub={`prompt processing is ${pct(c.speed.prefill_share)} of CPU time`} />
          </div>
        </Panel>
        <Panel title={`Full CPU arm (${c.estimate.what})`} aside={`${c.estimate.tasks} cost-set tasks × ${c.estimate.reps} repetitions, ${c.estimate.nodes} whole nodes`} pad={false}>
          <table className="w-full text-[15px]">
            <thead><tr className="text-[13px] text-muted"><th className="px-5 py-2 text-left font-medium">node-hours</th><th className="text-right font-medium">low</th><th className="px-5 text-right font-medium">high</th></tr></thead>
            <tbody>
              {c.estimate.node_hours.map((r: any) => (
                <tr key={r.model} className={cx("border-t border-line/70", r.model === "total" && "font-bold")}><td className="px-5 py-1.5"><code className="mono">{r.model}</code></td><td className="num text-right">{r.low.toFixed(0)}</td><td className="num px-5 text-right">{r.high.toFixed(0)}</td></tr>
              ))}
              {c.estimate.wall.map((w: any) => (
                <tr key={w.what} className="border-t border-line/70 text-ink-2"><td className="px-5 py-1.5">wall time, {w.what}</td><td className="num text-right">{w.low.toFixed(0)} h</td><td className="num px-5 text-right">{w.high.toFixed(0)} h</td></tr>
              ))}
            </tbody>
          </table>
          <p className="px-5 py-3 text-[14px] text-muted">Low: Q8_0 (no CPU measurement) costed as {c.estimate.low_as}; high: as {c.estimate.high_as}. LFM2.5-1.2B has no CPU run: seconds per prompt token {c.estimate.lfm_note}.</p>
        </Panel>
      </div>
      <Note><Lock size={14} className="mr-1 inline" />Not shown: any repair-vs-Q4_0 cost. That is a confirmatory RQ4 claim; it is filed on OSF first and measured only on the cost set.</Note>
    </Screen>
  );
}
