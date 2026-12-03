import { ArrowRight, Check, FileBox, GitCompareArrows, Loader2, X } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { Lanes } from "../components/Lanes";
import { RunBar } from "../components/RunBar";
import { StepDrawer } from "../components/StepDrawer";
import { ClassBadge, cx, Dot, Hash, Note, Panel, Tip } from "../components/ui";
import type { ConfigKey, Lane, RunState, Status, Step, TaskInfo } from "../lib/api";
import { fmtBytes, pct } from "../lib/api";
import { info } from "../lib/classes";
import type { Data } from "../lib/data";
import { Screen } from "./Screen";

type RunApi = { state: RunState; start: (m: "live" | "replay") => void };

const DEV_NOTE = "Development task, in neither the holdout nor the cost set: a demonstration, not study data.";

function lanesFor(run: RunState, keys: ConfigKey[]): Lane[] {
  return keys.map((k) => run.lanes[k] ?? { key: k, phase: "waiting", steps: [] });
}

function ErrorLine({ run, onReplay }: { run: RunState; onReplay: () => void }) {
  if (run.status !== "error") return null;
  return (
    <div className="flex items-center justify-between gap-4 rounded-xl border border-bad/40 bg-bad-wash px-5 py-3 text-[14px] text-bad-ink">
      <span><b>The run stopped.</b> {run.error}</span>
      <button type="button" onClick={onReplay} className="shrink-0 rounded-lg bg-surface px-3 py-1.5 font-semibold text-ink border border-line-strong hover:bg-sunk">Replay the rehearsal instead</button>
    </div>
  );
}

function SpecLine({ task, run }: { task?: TaskInfo; run: RunState }) {
  const h = run.header;
  const dec = h?.decoding && typeof h.decoding === "object"
    ? `temperature ${h.decoding.temperature}, top-p ${h.decoding.top_p}, top-k ${h.decoding.top_k}` : "temperature 0.7, top-p 0.8, top-k 20";
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-[14px] text-ink-2">
      <span>Qwen3-0.6B</span>
      <span>BFCL multi-turn · <code className="mono">{task?.task ?? "multi_turn_base_122"}</code> · {task?.involved_classes.join(", ")} tools</span>
      <span>seed <b className="num">{h?.seed ?? 1}</b> · {dec}</span>
      <span className="text-muted">{DEV_NOTE}</span>
    </div>
  );
}

// ---------------------------------------------------------------- break: BF16 vs Q4_0
export function BreakScreen({ status, run, data, openTrace }: { status?: Status; run: RunApi; data?: Data; openTrace: (id: string) => void }) {
  const [sel, setSel] = useState<{ key: ConfigKey; step: Step } | null>(null);
  const task = run.state.header?.task_info ?? data?.record?.task_info;
  const s = run.state;
  return (
    <Screen compact title="BF16 and Q4_0 on the same task, live"
      lede="The registry rebuilds both run specs from the study's experiment files (the cluster's run ids); the same code runs them here: llama-server, prompt format and parser, bfcl's tool executor and checker, step logger, classifier.">
      <RunBar op="break" status={status} run={s} onStart={run.start} liveLabel="Run both live" note="BF16 first, then Q4_0 · about 25 s" />
      <SpecLine task={task} run={s} />
      <ErrorLine run={s} onReplay={() => run.start("replay")} />
      {task && <Lanes task={task} lanes={lanesFor(s, ["bf16", "q4_0"])} showTiming mode={s.mode}
        selected={sel && { key: sel.key, turn: sel.step.turn, step: sel.step.step }} onSelect={(key, step) => setSel({ key, step })} />}
      {s.status === "done" && <BreakSummary run={s} openTrace={openTrace} />}
      <StepDrawer sel={sel} onClose={() => setSel(null)} showTiming side={sel?.key === "bf16" ? "right" : "left"} />
    </Screen>
  );
}

function BreakSummary({ run, openTrace }: { run: RunState; openTrace: (id: string) => void }) {
  const a = run.lanes.bf16?.episode, b = run.lanes.q4_0?.episode;
  if (!a || !b) return null;
  const cv = run.header?.cluster_verdicts;
  const same = cv?.bf16?.valid === a.valid && cv?.q4_0?.valid === b.valid;
  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }}>
      <Note>
        Same task, same seed: BF16 {a.valid ? "passes" : "fails"}, Q4_0 {b.valid ? "passes" : `fails (${b.error_type})`}.
        {same ? " The cluster's recorded runs of the same two specs got the same verdicts." : " The cluster's recorded runs got different verdicts."}
        {" "}Click any step for its raw output, the parsed call, the classifier's rule and the cluster's step at the same position.
        {" "}<button type="button" onClick={() => openTrace(run.outDir ? run.outDir.split("/").slice(-2).join("/") : "rehearsal/break")}
          className="font-semibold text-ink underline decoration-line-strong underline-offset-4 hover:decoration-ink">See where each step's time went</button>.
      </Note>
    </motion.div>
  );
}

// ---------------------------------------------------------------- repair: Q4_0 vs Q4_0 + R1
export function RepairScreen({ status, run, data }: { status?: Status; run: RunApi; data?: Data }) {
  const [sel, setSel] = useState<{ key: ConfigKey; step: Step } | null>(null);
  const task = run.state.header?.task_info ?? data?.record?.task_info;
  const s = run.state;
  const rq3 = data?.tests?.rq3?.find((t) => t.repair === "R1");
  const rq2 = data?.tests?.rq2?.find((c) => c.treatment === "R1" && c.outcome === "format");
  return (
    <Screen compact title="Repair R1: the same 4-bit file with a tool-call grammar"
      lede="R1 constrains decoding so that a tool call can only come out well-formed (plain text stays allowed). Same model file, same seed, same decoding: the two run specs differ only in the grammar.">
      <RunBar op="repair" status={status} run={s} onStart={run.start} liveLabel="Run both live" note="Q4_0, then Q4_0 + R1 · timing not shown on this screen" />
      <SpecLine task={task} run={s} />
      <ErrorLine run={s} onReplay={() => run.start("replay")} />
      {task && <Lanes task={task} lanes={lanesFor(s, ["q4_0", "r1"])} showTiming={false} showParity={false} mode={s.mode}
        selected={sel && { key: sel.key, turn: sel.step.turn, step: sel.step.step }} onSelect={(key, step) => setSel({ key, step })} />}
      <div className="grid grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] gap-5">
        <RepairReading run={s} task={task} />
        <Panel title="What the registered tests say, on the holdout" aside={rq3 ? "confirmatory" : undefined}>
          {rq3 ? (
            <div className="space-y-3 text-[14px]">
              {rq2 && <p className="text-ink-2"><b className="text-ink">H2</b>, as registered: R1 removes format failures (malformed call, unknown tool, schema-invalid arguments) but not the others. RQ2 contrast {rq2.id}, R1 vs Q4_0 on format failures: <b className="text-ink">{rq2.verdict}</b> <span className="num text-muted">(p<sub>Holm</sub> = {rq2.p_holm.toFixed(4)})</span>.</p>}
              <p className="text-ink-2"><b className="text-ink">H3</b>: repairs close more of the success gap than of the failure gap (Q4_0 vs BF16).</p>
              <div className="grid grid-cols-2 gap-4">
                <Share label="failure gap closed by R1" v={rq3.share_failure} ci={rq3.share_failure_ci95} />
                <Share label="success gap closed by R1" v={rq3.share_success} ci={rq3.share_success_ci95} />
              </div>
              <p className="text-ink-2">H3 for R1: <b className="text-ink">{rq3.verdict}</b> <span className="num text-muted">(D = {rq3.D.toFixed(2)}, p<sub>Holm</sub> = {rq3.p_holm.toFixed(4)})</span></p>
            </div>
          ) : <p className="text-muted">Loading…</p>}
        </Panel>
      </div>
      <StepDrawer sel={sel} onClose={() => setSel(null)} showTiming={false} side={sel?.key === "q4_0" ? "right" : "left"} />
    </Screen>
  );
}

/** What this run shows, read off its steps: failures of Q4_0 that R1 removed, and those it kept. */
function RepairReading({ run, task }: { run: RunState; task?: TaskInfo }) {
  const q = run.lanes.q4_0, r = run.lanes.r1;
  const done = q?.episode && r?.episode;
  const fail = (c: string) => info(c).failure;
  const what = (t: number) => task?.turns[t]?.expected[0]?.split("(")[0] ?? "";
  const fixed = done ? q!.steps.filter((s) => fail(s.failure_class) && !r!.steps.some((x) => x.turn === s.turn && x.step === s.step && x.failure_class === s.failure_class)) : [];
  const kept = done ? r!.steps.filter((s) => fail(s.failure_class)) : [];
  return (
    <Panel title="What this one episode shows" aside={done ? (run.mode === "live" ? "this run" : "the rehearsal run") : undefined}>
      {!done ? (
        <p className="text-[15px] text-ink-2">Run both to see which of Q4_0's failing steps the grammar changes, and which it leaves.</p>
      ) : (
        <ul className="space-y-2 text-[15px] leading-snug text-ink-2">
          {fixed.map((s) => (
            <li key={`f${s.turn}`} className="flex gap-2"><Check size={18} className="mt-0.5 shrink-0 text-good-ink" aria-hidden />
              <span>Turn {s.turn + 1} ({what(s.turn)}): Q4_0's <ClassBadge cls={s.failure_class} size="sm" withShort={false} /> step is gone with R1. The grammar fixes the <b className="text-ink">form</b> of a call.</span></li>
          ))}
          {kept.map((s) => (
            <li key={`k${s.turn}`} className="flex gap-2"><X size={18} className="mt-0.5 shrink-0 text-bad-ink" aria-hidden />
              <span>Turn {s.turn + 1} ({what(s.turn)}): still <ClassBadge cls={s.failure_class} size="sm" withShort={false} />. The grammar allows plain text, so it cannot make the model <b className="text-ink">decide</b> to call.</span></li>
          ))}
          <li className="flex gap-2"><span className="w-[18px] shrink-0" />
            <span>Episode: Q4_0 {q!.episode!.valid ? "passes" : "fails"}; with R1 it {r!.episode!.valid ? "passes" : `still fails (${r!.episode!.error_type})`}.</span></li>
          <li className="text-[14px] text-muted">One development episode illustrates; it does not measure. The registered test on the right does.</li>
        </ul>
      )}
    </Panel>
  );
}

function Share({ label, v, ci }: { label: string; v: number; ci: number[] }) {
  return (
    <div className="rounded-lg bg-ground px-4 py-3">
      <div className="text-[14px] text-muted">{label}</div>
      <div className="num text-[28px] font-bold leading-tight">{pct(v)}</div>
      <div className="num text-[14px] text-ink-2">95% CI {pct(ci[0])} to {pct(ci[1])}</div>
    </div>
  );
}

// ---------------------------------------------------------------- quantize
export function QuantizeScreen({ status, run }: { status?: Status; run: RunApi }) {
  const s = run.state;
  const q = s.quantize;
  const n = q.progress?.n ?? 311;
  const i = q.progress?.i ?? 0;
  const running = s.status === "running";
  const converted = q.tensors.filter((t) => t.to !== t.from).length;
  return (
    <Screen compact title="Make the 4-bit file here, compare it with the cluster's"
      lede="Every 4-bit file in the study comes from llama.cpp's own quantizer. Run it on this laptop on the BF16 file, then compare the result with the file the cluster ran, byte for byte.">
      <RunBar op="quantize" status={status} run={s} onStart={run.start} liveLabel="Quantize live" note="about 2 s, including both SHA-256 checks" />
      <ErrorLine run={s} onReplay={() => run.start("replay")} />

      <div className="grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1.35fr)_auto_minmax(0,1fr)] items-stretch gap-4">
        <FileCard title="Input" color="var(--color-bf16)" file={q.input?.file ?? "Qwen3-0.6B-BF16.gguf"} bytes={q.input?.bytes}
          sha={q.input?.sha256} hashing={q.hashing === "Qwen3-0.6B-BF16.gguf"}
          check={q.input ? { ok: !!q.input.match, text: q.input.match ? "same SHA-256 as the cluster's BF16 file" : "differs from the cluster's BF16 file" } : undefined} />
        <Arrow />
        <Panel className="min-w-0" title={<span className="inline-flex items-center gap-2"><FileBox size={17} aria-hidden />llama-quantize</span>}
          aside={s.header ? `llama.cpp ${s.header.llama_build?.replace(/^.*\(build (\d+).*$/, "build $1")}` : undefined}>
          <code className="mono block truncate rounded-lg bg-sunk/70 px-3 py-2 text-[14.5px]">{s.header?.command ?? "llama-quantize --pure Qwen3-0.6B-BF16.gguf Qwen3-0.6B-Q4_0-pure.gguf Q4_0"}</code>
          <div className="mt-4 flex items-baseline justify-between text-[14px]">
            <span className="text-ink-2">tensors</span>
            <span className="num font-semibold">{i} / {n}</span>
          </div>
          <TensorStrip tensors={q.tensors} n={n} />
          <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 text-[14px] text-ink-2">
            <span className="inline-flex items-center gap-1.5"><span className="inline-block size-2.5 rounded-sm bg-q40" />to Q4_0: <b className="num">{converted}</b></span>
            <span className="inline-flex items-center gap-1.5"><span className="inline-block size-2.5 rounded-sm bg-line-strong" />kept in F32 (norms): <b className="num">{q.tensors.length - converted}</b></span>
            {q.progress && running && <span className="mono truncate text-muted">{q.progress.tensor}</span>}
            {q.output && <span className="num ml-auto font-semibold text-ink">{q.output.seconds.toFixed(2)} s</span>}
          </div>
        </Panel>
        <Arrow />
        <FileCard title="Output" color="var(--color-q40)" file={q.output?.file ?? "Qwen3-0.6B-Q4_0-pure.gguf"} bytes={q.output?.bytes}
          sha={q.output?.sha256} hashing={q.hashing === "Qwen3-0.6B-Q4_0-pure.gguf"}
          sub={q.output && q.input ? `${pct(q.output.bytes / q.input.bytes)} of the BF16 file` : undefined} />
      </div>

      <Compare q={q} />
      <Note>The cluster's SHA-256 comes from the <code className="mono">.sha256</code> file copied with the model from <code className="mono">/scratch/cmpe295-bertin/models</code>; the laptop's is computed now. <code className="mono">--pure</code> puts every weight matrix in Q4_0 (no mixed formats), as in the study.</Note>
    </Screen>
  );
}

function Arrow() {
  return <div className="flex items-center text-line-strong"><ArrowRight size={26} aria-hidden /></div>;
}

function FileCard({ title, color, file, bytes, sha, hashing, check, sub }: {
  title: string; color: string; file: string; bytes?: number; sha?: string; hashing?: boolean;
  check?: { ok: boolean; text: string }; sub?: string;
}) {
  return (
    <Panel className="min-w-0" title={<span className="inline-flex items-center gap-2"><Dot color={color} />{title}</span>}>
      <code className="mono block truncate text-[15px] font-semibold">{file}</code>
      <div className="num mt-2 text-[26px] font-bold leading-tight">{bytes ? fmtBytes(bytes) : <span className="text-line-strong">–</span>}</div>
      {sub && <div className="text-[14px] text-ink-2">{sub}</div>}
      <div className="mt-3 text-[14px] text-muted">SHA-256</div>
      <div className="mt-0.5 min-h-6 text-[14px]">
        {sha ? <Hash value={sha} n={24} /> : hashing ? <span className="inline-flex items-center gap-1.5 text-ink-2"><Loader2 size={14} className="animate-spin" aria-hidden />computing</span> : <span className="text-line-strong">–</span>}
      </div>
      {check && (
        <div className={cx("mt-2 inline-flex items-center gap-1.5 text-[14px] font-semibold", check.ok ? "text-good-ink" : "text-bad-ink")}>
          {check.ok ? <Check size={15} strokeWidth={3} aria-hidden /> : <X size={15} aria-hidden />}{check.text}
        </div>
      )}
    </Panel>
  );
}

function TensorStrip({ tensors, n }: { tensors: { name: string; from: string; to: string }[]; n: number }) {
  return (
    <div className="mt-2 grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${Math.ceil(n / 4)}, minmax(0, 1fr))` }} aria-label={`${tensors.length} of ${n} tensors written`}>
      {Array.from({ length: n }, (_, i) => {
        const t = tensors[i];
        return (
          <Tip key={i} text={t ? <><code>{t.name}</code>: {t.from} → {t.to}</> : "not written yet"}>
            <span className={cx("block h-3.5 rounded-[2px] transition-colors duration-100", !t ? "bg-sunk" : t.to !== t.from ? "bg-q40" : "bg-line-strong")} />
          </Tip>
        );
      })}
    </div>
  );
}

function Compare({ q }: { q: RunState["quantize"] }) {
  const c = q.compare;
  return (
    <Panel title={<span className="inline-flex items-center gap-2"><GitCompareArrows size={17} aria-hidden />Byte for byte against the cluster's file</span>}
      aside={c ? <code className="mono">{c.cluster_file}</code> : undefined}>
      <div className="grid grid-cols-[180px_minmax(0,1fr)] items-center gap-x-6 gap-y-2 text-[16px]">
        <span className="text-ink-2">made on this laptop</span>
        <span>{q.output ? <Hash value={q.output.sha256} n={64} /> : <span className="text-line-strong">waiting for the quantizer</span>}</span>
        <span className="text-ink-2">ran on the cluster</span>
        <span>{c ? <Hash value={c.cluster_sha256} n={64} /> : <span className="text-line-strong">–</span>}</span>
      </div>
      {c && (
        <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
          className={cx("mt-4 flex items-center gap-3 rounded-lg px-4 py-3 text-[17px] font-bold", c.match ? "bg-good-wash text-good-ink" : "bg-bad-wash text-bad-ink")}>
          {c.match ? <Check size={22} strokeWidth={3} aria-hidden /> : <X size={22} aria-hidden />}
          {c.match ? "Identical: the 4-bit file this laptop just made is the file the study ran." : "Different: this file is not the cluster's file."}
        </motion.div>
      )}
    </Panel>
  );
}
