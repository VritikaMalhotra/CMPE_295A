import { CornerDownRight, Equal, EqualNot, GitFork, Loader2, MessageSquareText, User, Wrench } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useMemo, useRef } from "react";
import type { ConfigKey, Lane, Step, TaskInfo } from "../lib/api";
import { fmtInt, fnName } from "../lib/api";
import { info, LANE_STYLE } from "../lib/classes";
import { ClassBadge, cx, Dot, Hash, Tip, Verdict } from "./ui";

const ease = [0.16, 1, 0.3, 1] as const;
const prettyCall = (c: string) => c.replace(/,(?=\s*\w+=)/g, ", ");
const k = (s: { turn: number; step: number }) => `${s.turn}:${s.step}`;

function nextSlot(lane: Lane): { turn: number; step: number } | null {
  if (lane.phase !== "generating" && lane.phase !== "loading") return null;
  if (lane.phase === "loading") return null;
  const last = lane.steps[lane.steps.length - 1];
  if (!last) return { turn: 0, step: 0 };
  return last.is_last_step_of_turn ? { turn: last.turn + 1, step: 0 } : { turn: last.turn, step: last.step + 1 };
}

function same(a?: Step, b?: Step) {
  if (!a || !b) return false;
  return a.failure_class === b.failure_class && a.decoded_calls.map(fnName).join() === b.decoded_calls.map(fnName).join();
}

/** First (turn, step) where this run stopped being identical to the cluster's recorded run of the same spec. */
export function parity(lane: Lane) {
  const withC = lane.steps.filter((s) => s.cluster);
  if (!withC.length) return null;
  const n = withC.filter((s) => s.cluster!.status === "same").length;
  const split = withC.find((s) => s.cluster!.status === "differs");
  return { n, split };
}

export function Lanes({ task, lanes, showTiming, onSelect, showParity = true, selected, mode }: {
  task: TaskInfo; lanes: Lane[]; showTiming: boolean; onSelect: (key: ConfigKey, s: Step) => void; showParity?: boolean;
  selected?: { key: ConfigKey; turn: number; step: number } | null; mode?: "live" | "replay" | "recorded";
}) {
  const [L, R] = lanes;
  const byKey = useMemo(() => lanes.map((l) => new Map(l.steps.map((s) => [k(s), s]))), [lanes]);
  const pending = lanes.map(nextSlot);
  const lastRef = useRef<HTMLDivElement | null>(null);
  const total = lanes.reduce((a, l) => a + l.steps.length, 0);
  useEffect(() => {
    lastRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [total, pending[0]?.turn, pending[1]?.turn]);

  return (
    <div className="rounded-xl border border-line bg-surface shadow-[0_1px_2px_rgba(26,26,25,0.05)]">
      {/* lane headers */}
      <div className="grid grid-cols-[minmax(0,1fr)_48px_minmax(0,1fr)] border-b border-line">
        <LaneHeader lane={L} showTiming={showTiming} showParity={showParity} mode={mode} />
        <div className="border-x border-line bg-ground/60" />
        <LaneHeader lane={R} showTiming={showTiming} showParity={showParity} mode={mode} />
      </div>

      {task.turns.map((turn, ti) => {
        const stepsHere = new Set<number>();
        lanes.forEach((l, i) => {
          l.steps.filter((s) => s.turn === ti).forEach((s) => stepsHere.add(s.step));
          const p = pending[i];
          if (p && p.turn === ti) stepsHere.add(p.step);
        });
        const rows = [...stepsHere].sort((a, b) => a - b);
        const reached = rows.length > 0;
        return (
          <div key={ti} className={cx("border-b border-line last:border-b-0", !reached && "opacity-55")}>
            <TurnHeader n={ti} of={task.turns.length} user={turn.user} expected={turn.expected} />
            {rows.map((si) => {
              const a = byKey[0].get(`${ti}:${si}`);
              const b = byKey[1].get(`${ti}:${si}`);
              const aPend = !a && pending[0]?.turn === ti && pending[0]?.step === si;
              const bPend = !b && pending[1]?.turn === ti && pending[1]?.step === si;
              const bothDone = (a || L.phase === "done") && (b || R.phase === "done");
              const differ = bothDone && !same(a, b);
              const agree = bothDone && same(a, b);
              const isLast = aPend || bPend;
              return (
                <div key={si} ref={isLast ? lastRef : undefined}
                  className="grid grid-cols-[minmax(0,1fr)_48px_minmax(0,1fr)] border-t border-line/70">
                  <Cell lane={L} s={a} at={{ turn: ti, step: si }} pending={aPend} showTiming={showTiming} showParity={showParity} onSelect={onSelect} sel={!!a && selected?.key === L.key && selected.turn === ti && selected.step === si} />
                  <Spine differ={differ} agree={agree} />
                  <Cell lane={R} s={b} at={{ turn: ti, step: si }} pending={bPend} showTiming={showTiming} showParity={showParity} onSelect={onSelect} sel={!!b && selected?.key === R.key && selected.turn === ti && selected.step === si} />
                </div>
              );
            })}
          </div>
        );
      })}

      {/* verdicts */}
      <div className="grid grid-cols-[minmax(0,1fr)_48px_minmax(0,1fr)] border-t border-line bg-ground/50 rounded-b-xl">
        <VerdictCell lane={L} />
        <div className="border-x border-line" />
        <VerdictCell lane={R} />
      </div>
    </div>
  );
}

function LaneHeader({ lane, showTiming, showParity, mode }: { lane: Lane; showTiming: boolean; showParity: boolean; mode?: string }) {
  const st = LANE_STYLE[lane.key];
  const c = lane.config;
  const p = showParity ? parity(lane) : null;
  const status = {
    waiting: <span className="text-muted">Waiting</span>,
    loading: <span className="inline-flex items-center gap-1.5 text-ink-2"><Loader2 size={15} className="animate-spin" aria-hidden />Loading the model</span>,
    generating: <span className="inline-flex items-center gap-1.5 text-ink"><span className="live-dot inline-block size-2 rounded-full" style={{ background: st.color }} />Running</span>,
    done: lane.episode ? (
      <span className="inline-flex items-center gap-2">
        {mode && <span className="text-[14px] text-muted">{mode === "live" ? "live run" : mode === "replay" ? "replay" : "cluster log"}</span>}
        <Verdict valid={lane.episode.valid} error={lane.episode.valid ? undefined : lane.episode.error_type} size="sm" />
      </span>
    ) : <span className="text-muted">Finished</span>,
  }[lane.phase];
  return (
    <div className="min-w-0 px-5 py-3" style={{ boxShadow: `inset 0 3px 0 ${st.color}` }}>
      <div className="flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-baseline gap-2">
          <Dot color={st.color} size={11} />
          <span className="text-[19px] font-bold">{st.name}</span>
          <span className="truncate text-[14px] text-muted">{st.role}</span>
        </div>
        <div className="shrink-0 text-[14px]">{status}</div>
      </div>
      <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-[14px] text-ink-2">
        {c?.model_file ? <code className="mono">{c.model_file}</code> : <span className="text-muted">model file loads when its run starts</span>}
        {c?.sha256 && (
          <Tip text={<>SHA-256 of the file on this laptop, compared with the cluster's .sha256 of the same file.</>}>
            <span tabIndex={0} className={cx("inline-flex items-center gap-1", c.sha_ok ? "text-good-ink" : "text-bad-ink")}>
              SHA-256 <Hash value={c.sha256} n={8} /> {c.sha_ok ? "= cluster's file" : "≠ cluster's file"}
            </span>
          </Tip>
        )}
        {c?.grammar && <span className="rounded bg-r1-wash px-1.5 font-semibold text-[#4a33a8]">tool-call grammar on</span>}
        {showTiming && c?.load_s != null && <span className="num text-muted">server up in {c.load_s.toFixed(1)} s</span>}
      </div>
      {p && (
        <div className="mt-1 text-[14px] text-ink-2">
          <span className="text-muted">vs the cluster's run of this spec: </span>
          {p.split ? (
            <>first <b className="num">{p.n}</b> {p.n === 1 ? "step" : "steps"} identical, then sampling parts at turn {p.split.turn + 1}, step {p.split.step + 1}</>
          ) : (
            <>all <b className="num">{p.n}</b> steps so far identical (prompt tokens and output)</>
          )}
        </div>
      )}
    </div>
  );
}

function TurnHeader({ n, of, user, expected }: { n: number; of: number; user: string; expected: string[] }) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-6 bg-ground/55 px-5 py-2">
      <div className="flex min-w-0 items-center gap-3">
        <span className="shrink-0 text-[14px] font-bold uppercase tracking-[0.06em] text-muted">Turn {n + 1}<span className="font-normal normal-case tracking-normal">/{of}</span></span>
        <User size={15} className="shrink-0 text-muted" aria-hidden />
        <Tip text={user}>
          <p tabIndex={0} className="min-w-0 truncate text-[15px] text-ink">{user}</p>
        </Tip>
      </div>
      <Tip text={<>The call bfcl's ground truth expects in this turn: <code>{expected.join("; ") || "none"}</code></>}>
        <span tabIndex={0} className="inline-flex shrink-0 items-center gap-2 text-[14px] text-muted">
          expected
          <code className="mono whitespace-nowrap rounded-md border border-line bg-surface px-2 py-0.5 text-[14px] text-ink">{expected.map(prettyCall).join("; ") || "no call"}</code>
        </span>
      </Tip>
    </div>
  );
}

function Cell({ lane, s, at, pending, showTiming, showParity, onSelect, sel }: {
  lane: Lane; s?: Step; at: { turn: number; step: number }; pending: boolean; showTiming: boolean; showParity: boolean;
  onSelect: (key: ConfigKey, s: Step) => void; sel: boolean;
}) {
  if (pending) {
    return (
      <div className="px-5 py-3">
        <div className="flex items-center gap-2 text-[14px] text-ink-2">
          <Loader2 size={14} className="animate-spin" aria-hidden /> generating…
        </div>
        <div className="shimmer mt-2 h-4 w-3/4 rounded" />
      </div>
    );
  }
  if (!s) {
    if (lane.phase !== "done") return <div className="px-5 py-3 text-[14px] text-transparent">.</div>;
    const later = lane.steps.some((x) => x.turn > at.turn);
    const here = lane.steps.filter((x) => x.turn === at.turn).length;
    return (
      <div className={cx("px-5 py-3 text-[14px]", later ? "text-muted" : "text-bad-ink")}>
        {later ? `no step ${at.step + 1}: the model closed this turn after step ${here}` : "no step: the episode ended here"}
      </div>
    );
  }
  const i = info(s.failure_class);
  const call = s.decoded_calls[0];
  const text = s.raw_text.trim();
  const isMalformed = s.failure_class === "malformed";
  return (
    <motion.button type="button" onClick={() => onSelect(lane.key, s)}
      initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.22, ease }}
      style={sel ? { boxShadow: `inset 0 0 0 2px ${LANE_STYLE[lane.key].color}` } : undefined}
      className={cx("group block w-full min-w-0 px-5 py-2.5 text-left transition-colors duration-150",
        i.failure ? "bg-bad-wash/70 hover:bg-bad-wash" : "hover:bg-ground/70")}>
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
          <span className="num whitespace-nowrap text-[14px] font-semibold text-muted">step {s.step + 1}</span>
          <ClassBadge cls={s.failure_class} size="sm" withShort={!i.proposed} />
        </div>
        <div className="flex shrink-0 items-center gap-3 pt-0.5 text-[13px] text-muted">
          {showParity && s.cluster && s.cluster.status !== "after" && (
            <span className={cx("inline-flex items-center gap-1", s.cluster.status === "same" ? "text-muted" : "text-warn-ink font-semibold")}>
              {s.cluster.status === "same" ? <><Equal size={13} aria-hidden />cluster</> : <><GitFork size={13} aria-hidden />parts from cluster</>}
            </span>
          )}
          {showTiming && s.prompt_tokens != null && (
            <span className="num">{fmtInt(s.prompt_tokens)} → {s.completion_tokens} tok · {((s.latency_ms ?? 0) / 1000).toFixed(1)} s</span>
          )}
        </div>
      </div>
      {call ? (
        <div className="mt-1 min-w-0 space-y-0.5">
          <div className="flex min-w-0 items-center gap-2">
            <Wrench size={14} className="shrink-0 text-muted" aria-hidden />
            <code className="mono truncate text-[14px] text-ink">{prettyCall(call)}</code>
          </div>
          {s.execution_results[0] && (
            <div className="flex min-w-0 items-center gap-2 pl-0.5">
              <CornerDownRight size={14} className="shrink-0 text-muted" aria-hidden />
              <code className="mono truncate text-[14px] text-ink-2">{s.execution_results[0]}</code>
            </div>
          )}
        </div>
      ) : isMalformed ? (
        <code className="mono mt-1 block truncate text-[14px] text-bad-ink">{text.replace(/\s+/g, " ")}</code>
      ) : (
        <div className="mt-1 flex min-w-0 items-start gap-2">
          <MessageSquareText size={14} className="mt-[3px] shrink-0 text-muted" aria-hidden />
          <p className="line-clamp-1 text-[14px] leading-snug text-ink-2">{text || "(empty)"}</p>
        </div>
      )}
    </motion.button>
  );
}

function Spine({ differ, agree }: { differ: boolean; agree: boolean }) {
  return (
    <div className="relative flex items-center justify-center border-x border-line bg-ground/60">
      <span aria-hidden className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-line-strong/60" />
      {differ && (
        <Tip text="The two runs differ at this step: a different class or a different call">
          <motion.span tabIndex={0} initial={{ scale: 0.4, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}
            transition={{ duration: 0.35, ease }}
            className="relative z-10 inline-flex size-7 items-center justify-center rounded-full bg-ink text-surface shadow-[0_2px_6px_rgba(0,0,0,0.25)]"><EqualNot size={16} strokeWidth={2.75} aria-label="differs" /></motion.span>
        </Tip>
      )}
      {agree && <span className="relative z-10 inline-flex size-5 items-center justify-center rounded-full border border-line-strong bg-surface text-muted"><Equal size={12} strokeWidth={2.5} aria-label="same" /></span>}
    </div>
  );
}

function VerdictCell({ lane }: { lane: Lane }) {
  const e = lane.episode;
  return (
    <div className="flex min-h-[56px] flex-wrap items-center gap-x-4 gap-y-2 px-5 py-2.5">
      <span className="text-[14px] font-semibold text-ink-2">BFCL checker</span>
      {e ? <Verdict valid={e.valid} error={e.error_type} size="md" /> : <span className="text-[14px] text-muted">after the last turn</span>}
      {e?.cluster_verdict && (
        <span className="text-[14px] text-muted">
          cluster's run: {e.cluster_verdict.valid ? "pass" : `fail, ${e.cluster_verdict.error_type}`}
          {e.cluster_verdict.valid === e.valid && <span className="ml-1 font-semibold text-ink-2">(same verdict)</span>}
        </span>
      )}
    </div>
  );
}
