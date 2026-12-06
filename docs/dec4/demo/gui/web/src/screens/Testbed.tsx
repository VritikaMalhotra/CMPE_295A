import { Check, Hash as HashIcon, Loader2, RefreshCw, Users, X } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { Lanes } from "../components/Lanes";
import { StepDrawer } from "../components/StepDrawer";
import { Button, ClassBadge, cx, Note, Panel, Stat } from "../components/ui";
import type { ConfigKey, Lane, RunState, Step } from "../lib/api";
import { fmtInt, getJSON } from "../lib/api";
import type { Data, Registry } from "../lib/data";
import { Missing, Screen } from "./Screen";

// ---------------------------------------------------------------- config and registry (shot 2)
export function ConfigScreen({ data }: { data?: Data }) {
  const c = data?.config;
  const [reg, setReg] = useState<Registry | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const expand = async () => {
    setBusy(true); setErr(null);
    try { setReg(await getJSON<Registry>("/api/registry")); } catch (e: any) { setErr(String(e.message ?? e)); }
    setBusy(false);
  };
  return (
    <Screen title="One config file describes the whole run"
      lede="The registry expands an experiment file into run specs, each with a stable id; the hash over all of them is what the OSF pre-registration lists. Recompute it here from the committed file.">
      {!c || c.error ? <Missing what="the experiment file" error={c?.error} /> : (
        <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)] gap-5">
          <Panel title={<code className="mono text-[15px]">{c.path}</code>}>
            <dl className="grid grid-cols-[150px_minmax(0,1fr)] gap-x-5 gap-y-3 text-[15px]">
              {Object.entries(c.fields).map(([k, v]) => (
                <div key={k} className="contents">
                  <dt className="mono text-[14px] text-muted">{k}</dt>
                  <dd className="mono min-w-0 break-words text-[14px]">{Array.isArray(v) ? v.join(", ") : typeof v === "object" ? Object.entries(v as object).map(([a, b]) => `${a}: ${b}`).join(", ") : String(v)}</dd>
                </div>
              ))}
              <dt className="mono text-[14px] text-muted">formats</dt>
              <dd className="mono text-[14px]">{c.formats.join(", ")} on {c.backend}</dd>
              <dt className="mono text-[14px] text-muted">+ benchmarks</dt>
              <dd className="mono text-[14px]">{c.extra_benchmarks.join(", ")}</dd>
            </dl>
          </Panel>
          <Panel title="Registry" aside={reg ? "recomputed just now" : undefined}>
            {!reg ? (
              <div className="flex flex-col items-start gap-3">
                <p className="text-[15px] text-ink-2">Expand the file into run specs and hash them, as the cluster submission does.</p>
                <Button onClick={expand} disabled={busy} icon={busy ? <Loader2 size={16} className="animate-spin" /> : <HashIcon size={16} />}>Expand and hash</Button>
                {err && <p className="text-[14px] text-bad-ink">{err}</p>}
              </div>
            ) : (
              <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-4">
                <div className="grid grid-cols-3 gap-4">
                  <Stat label="run specs" value={fmtInt(reg.n)} sub={Object.entries(reg.by_benchmark).map(([b, n]) => `${fmtInt(n)} ${b.replace("bfcl_multi_turn_", "")}`).join(" · ")} />
                  <Stat label="experiment hash" value={<code className="mono">{reg.hash}</code>} />
                  <div>
                    <div className="text-[14px] text-muted">in the filed pre-registration (§7)</div>
                    <div className={cx("mt-1 inline-flex items-center gap-1.5 text-[18px] font-bold", reg.filed ? "text-good-ink" : "text-bad-ink")}>
                      {reg.filed ? <Check size={20} strokeWidth={3} /> : <X size={20} />}{reg.filed ? "listed" : "not listed"}
                    </div>
                  </div>
                </div>
                {reg.filed_lines[0] && (
                  <div>
                    <div className="mb-1 text-[14px] text-muted">the row in docs/preregistration_osf.md (model | reference | 4-bit | CPU)</div>
                    <code className="mono block rounded-lg bg-sunk/70 px-3 py-2 text-[14px]">
                      {reg.filed_lines[0].split(reg.hash).map((part, i, arr) => (
                        <span key={i}>{part}{i < arr.length - 1 && <mark className="rounded bg-good-wash px-0.5 text-good-ink">{reg.hash}</mark>}</span>
                      ))}
                    </code>
                  </div>
                )}
                <table className="w-full text-[14px]">
                  <thead><tr className="text-left text-[13px] text-muted"><th className="pb-1 font-medium">run_id</th><th className="font-medium">task</th><th className="font-medium">seed</th><th className="font-medium">format / backend</th></tr></thead>
                  <tbody className="mono num">
                    {reg.first.map((s) => (
                      <tr key={s.run_id} className="border-t border-line/70"><td className="py-1.5">{s.run_id}</td><td>{s.task_id}</td><td>{s.seed}</td><td>{s.variant} / {s.backend}</td></tr>
                    ))}
                  </tbody>
                </table>
                <div className="flex items-center justify-between">
                  {c.ran.map((r) => <span key={r.dir} className="text-[14.5px] text-ink-2">Ran as <code className="mono">{r.dir}</code>: <b className="num">{fmtInt(r.episodes)}</b> episodes, <b className="num">{fmtInt(r.steps)}</b> steps</span>)}
                  <Button variant="ghost" onClick={expand} icon={<RefreshCw size={15} />}>Again</Button>
                </div>
              </motion.div>
            )}
          </Panel>
        </div>
      )}
    </Screen>
  );
}

// ---------------------------------------------------------------- the cluster (shot 3)
export function ClusterScreen({ data }: { data?: Data }) {
  const c = data?.cluster;
  if (!c || c.error) return <Screen title="Runs on the CoE HPC"><Missing what="the cluster checks" error={c?.error} /></Screen>;
  const s10 = c.s10, s7 = c.s7;
  return (
    <Screen title="Slurm arrays on the CoE HPC, restartable after a walltime cut"
      lede="Two checks the confirmatory runs rely on: an array cut by its walltime requeues and finishes every planned episode, and a training job cut and resumed reproduces the uncut run exactly.">
      <div className="grid grid-cols-2 gap-5">
        <Panel title="Walltime requeue (S10)" aside="results/m2/s10_check_rerun.json">
          <div className="grid grid-cols-3 gap-4">
            <Stat label="planned episodes" value={fmtInt(Number(s10.planned))} sub={`${s10.configs} configurations`} />
            <Stat label="finished after requeue" value={fmtInt(Number(s10.done))} />
            <PassStat ok={!!s10.pass} />
          </div>
          <Progress a={Number(s10.done)} b={Number(s10.planned)} />
        </Panel>
        <Panel title="Training resume (S7)" aside="results/m2/s7_compare.json">
          <div className="grid grid-cols-3 gap-4">
            <Stat label="steps, uncut run A" value={fmtInt(Number(s7.steps_a))} />
            <Stat label="steps, run B cut and resumed" value={fmtInt(Number(s7.steps_b))} sub={s7.b_was_cut_and_resumed ? "B was cut and resumed" : undefined} />
            <Stat label="largest difference, A vs B" value={<code className="mono">{String(s7.max_abs_diff)}</code>} sub={s7.identical ? "identical at every step" : `first difference at step ${s7.first_diff_step}`} />
          </div>
        </Panel>
      </div>
      <Panel title="Confirmatory submissions for Qwen3-0.6B" aside="recorded copy of holdout_submissions.txt" pad={false}>
        <table className="w-full text-[14.5px]">
          <thead>
            <tr className="text-left text-[13px] text-muted">
              <th className="px-5 py-2 font-medium">submitted</th><th className="font-medium">stage</th><th className="font-medium">experiment hash</th><th className="font-medium">Slurm job</th><th className="font-medium">starts after</th><th className="pr-5 font-medium">note</th>
            </tr>
          </thead>
          <tbody>
            {c.submissions.map((s, i) => (
              <tr key={i} className="border-t border-line/70">
                <td className="num px-5 py-2 text-ink-2">{s.time.replace("T", " ")}</td>
                <td><code className="mono">{s.experiment}</code></td>
                <td><code className="mono">{s.hash}</code></td>
                <td className="num">{s.job}</td>
                <td className="text-ink-2">{s.after ? `${s.after} jobs` : "no dependency"}</td>
                <td className="pr-5 text-[14.5px] text-ink-2">{s.note}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
      <Note>Stages chain by Slurm dependency: BF16 references, then the 4-bit cells, then CPU (C2) and the repairs (C3). The log holds each experiment once per account's share, then the reruns.</Note>
    </Screen>
  );
}

function PassStat({ ok }: { ok: boolean }) {
  return (
    <div>
      <div className="text-[14px] text-muted">check</div>
      <div className={cx("mt-1 inline-flex items-center gap-1.5 text-[20px] font-bold", ok ? "text-good-ink" : "text-bad-ink")}>{ok ? <Check size={22} strokeWidth={3} /> : <X size={22} />}{ok ? "pass" : "fail"}</div>
    </div>
  );
}

function Progress({ a, b }: { a: number; b: number }) {
  return (
    <div className="mt-4 h-2.5 overflow-hidden rounded-full bg-sunk" role="progressbar" aria-valuenow={a} aria-valuemax={b}>
      <div className="h-full rounded-full bg-good" style={{ width: `${(100 * a) / b}%` }} />
    </div>
  );
}

// ---------------------------------------------------------------- the cluster's runs of the worked example (shot 5)
export function RecordScreen({ data }: { data?: Data }) {
  const r = data?.record;
  const [sel, setSel] = useState<{ key: ConfigKey; step: Step } | null>(null);
  if (!r || r.error) return <Screen title="The cluster's runs of the same episode"><Missing what="the recorded step logs" error={r?.error} /></Screen>;
  const lanes: Lane[] = (["bf16", "q4_0"] as const).map((k) => ({
    key: k, phase: "done", steps: r.sides[k].steps,
    episode: { config: k, valid: r.sides[k].valid, error_type: r.sides[k].error_type, n_turns: 4, n_steps: r.sides[k].n_steps, run_id: r.sides[k].run_id },
    config: { config: k, label: r.sides[k].label },
  }));
  return (
    <Screen title="The cluster's runs of the same episode"
      lede="The step logs the cluster wrote for these two run specs (CUDA, the pinned llama.cpp build): the source of the worked example. Development runs, seeds 1 to 4; the worked-example tool picked this episode, not a person.">
      <Lanes task={r.task_info} lanes={lanes} showTiming showParity={false} mode="recorded"
        selected={sel && { key: sel.key, turn: sel.step.turn, step: sel.step.step }} onSelect={(key, step) => setSel({ key, step })} />
      <Note>Recorded read-only copies in <code className="mono">docs/dec4/demo/recorded/</code>, made on 2026-11-30: <code className="mono">{r.sides.bf16.dir.split("/runs/")[1]}/steps/{r.sides.bf16.run_id}.jsonl</code> and <code className="mono">{r.sides.q4_0.dir.split("/runs/")[1]}/steps/{r.sides.q4_0.run_id}.jsonl</code>.</Note>
      <StepDrawer sel={sel} onClose={() => setSel(null)} showTiming side={sel?.key === "bf16" ? "right" : "left"} />
    </Screen>
  );
}

// ---------------------------------------------------------------- failure classes (shot 6)
export function ClassesScreen({ data, live }: { data?: Data; live: RunState }) {
  const c = data?.classes;
  if (!c || c.error) return <Screen title="Failure classes"><Missing what="the codebook" error={c?.error} /></Screen>;
  const seenLive = new Set(Object.values(live.lanes).flatMap((l) => l?.steps.map((s) => s.failure_class) ?? []));
  const counts = c.worked_example_counts;
  const all = [...c.rows.map((r) => ({ ...r, decision: undefined as string | undefined })),
    ...c.added.map((a, i) => ({ n: c.rows.length + i + 1, class: a.class, failure: true, rule: a.rule, decision: a.decision }))];
  return (
    <Screen title="One failure class per step"
      lede="Codebook v0 (docs/codebook_v0.md); the rules live in testbed/classifier.py. They are checked in order and the first that fires gives the class, so format problems win over content problems. Every step gets a class, failures and non-failures alike, so rates have a denominator.">
      <div className="grid grid-cols-[minmax(0,1fr)_340px] gap-5">
        <Panel pad={false}>
          <table className="w-full text-[14.5px]">
            <thead>
              <tr className="text-left text-[13px] text-muted">
                <th className="w-10 px-5 py-2 font-medium">#</th><th className="font-medium">class</th><th className="font-medium">decision rule (first match wins)</th>
                <th className="w-[92px] text-right font-medium">cluster BF16</th><th className="w-[92px] pr-5 text-right font-medium">cluster Q4_0</th>
              </tr>
            </thead>
            <tbody>
              {all.map((r) => (
                <tr key={r.class} className={cx("border-t border-line/70 align-top", seenLive.has(r.class) && "bg-ground/60")}>
                  <td className="num px-5 py-2.5 text-muted">{r.decision ? "+" : r.n}</td>
                  <td className="py-2.5 pr-4"><ClassBadge cls={r.class} size="sm" withShort={false} /></td>
                  <td className="py-2.5 pr-4 leading-snug text-ink-2">{r.rule}</td>
                  <td className="num py-2.5 text-right">{counts.bf16?.[r.class] ?? ""}</td>
                  <td className="num py-2.5 pr-5 text-right">{counts.q4_0?.[r.class] ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
        <div className="space-y-5">
          <Panel title="In this demo">
            <p className="text-[14px] leading-snug text-ink-2">The two right columns count the classes of the worked example's cluster runs (BF16: {Object.values(counts.bf16 ?? {}).reduce((a, b) => a + b, 0)} steps, Q4_0: {Object.values(counts.q4_0 ?? {}).reduce((a, b) => a + b, 0)}).</p>
            {seenLive.size > 0 && <p className="mt-2 text-[14px] leading-snug text-ink-2">Shaded rows: classes the {live.mode === "live" ? "live run" : "replayed run"} on the BF16 vs Q4_0 screen produced.</p>}
          </Panel>
          <Panel title={<span className="inline-flex items-center gap-2"><Users size={17} />Agreement between two raters</span>}>
            <p className="text-[14px] leading-snug text-ink-2">No κ is shown yet. Codebook v1 and the 300-step labelling study are in progress; a κ appears only once two people have labelled the steps.</p>
          </Panel>
        </div>
      </div>
    </Screen>
  );
}
