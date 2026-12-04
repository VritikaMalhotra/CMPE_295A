import { AlertTriangle, Check, Equal, EqualNot, GitFork } from "lucide-react";
import { useMemo, useState } from "react";
import type { ReactNode } from "react";
import { RunBar } from "../components/RunBar";
import { ClassBadge, cx, Dot, Hash, Note, Panel, Verdict } from "../components/ui";
import type { ConfigKey, Lane, RunState, Status, Step } from "../lib/api";
import { fmtInt } from "../lib/api";
import { LANE_STYLE } from "../lib/classes";
import { Screen } from "./Screen";

type RunApi = { state: RunState; start: (m: "live" | "replay") => void };
type Tok = [string, number, [string, number][]];

const P = (lp: number) => Math.exp(lp);
const pctP = (p: number) => (p >= 0.995 ? ">99%" : p < 0.005 ? "<1%" : `${Math.round(p * 100)}%`);
/** Whitespace made visible for a token shown on its own. */
const vis = (t: string) => (t === "" ? "∅" : t.replace(/\n/g, "⏎").replace(/\t/g, "⇥").replace(/^ +| +$/g, (m) => "␣".repeat(m.length)));
/** A token on its own, quoted so a lone "." or "," reads as a token. */
const q = (t: string) => `“${vis(t)}”`;

// Sequential, one neutral hue: darker = the model was less sure of the token it produced
const BUCKETS = [
  { min: 0.9, bg: "transparent", fg: "var(--color-ink)", label: "90% or more" },
  { min: 0.7, bg: "#e8e6df", fg: "var(--color-ink)", label: "70–90%" },
  { min: 0.5, bg: "#d2cfc5", fg: "var(--color-ink)", label: "50–70%" },
  { min: 0.3, bg: "#aca89d", fg: "var(--color-ink)", label: "30–50%" },
  { min: 0, bg: "#6e6a61", fg: "#ffffff", label: "under 30%" },
];
const bucket = (p: number) => BUCKETS.find((b) => p >= b.min) ?? BUCKETS[BUCKETS.length - 1];

interface Part { turn: number; step: number; index: number; prompt: number; a: Step; b: Step; next: "differs" | "same" | null }

/** The first token where the two runs' outputs differ, at a step where both got the same prompt (token ids). */
function firstPart(A: Step[], B: Step[]): Part | null | "prompt" {
  const byKey = new Map(B.map((s) => [`${s.turn}:${s.step}`, s]));
  for (const [ai, a] of A.entries()) {
    const b = byKey.get(`${a.turn}:${a.step}`);
    if (!b) return null;
    if (a.prompt_tokens_sha256 !== b.prompt_tokens_sha256) return "prompt";
    if (a.raw_text === b.raw_text) continue;
    if (!a.probs || !b.probs) return null;
    let i = 0;
    while (i < a.probs.length && i < b.probs.length && a.probs[i][0] === b.probs[i][0]) i++;
    // the next step of both runs: do their prompts differ too (they include this step's output)?
    const na = A[ai + 1], nb = na ? byKey.get(`${na.turn}:${na.step}`) : undefined;
    const next = na && nb ? (na.prompt_tokens_sha256 === nb.prompt_tokens_sha256 ? "same" : "differs") : null;
    return { turn: a.turn, step: a.step, index: i, prompt: a.prompt_tokens ?? 0, a, b, next };
  }
  return null;
}

function TopK({ tok, color, title, narrow }: { tok: Tok; color: string; title: ReactNode; narrow?: boolean }) {
  const [chosen, , top] = tok;
  return (
    <div className="min-w-0">
      <div className="mb-2 flex items-center gap-2 text-[14px] font-semibold">{title}</div>
      <div className="space-y-1.5">
        {top.map(([t, lp], i) => {
          const p = P(lp), on = t === chosen;
          return (
            <div key={i} className={cx("grid items-center gap-2.5", narrow ? "grid-cols-[minmax(0,1fr)_64px_40px]" : "grid-cols-[104px_minmax(0,1fr)_48px]")}>
              <code className={cx("mono truncate rounded px-2 py-0.5 font-bold leading-tight", narrow ? "text-[14px]" : "text-[16px]", on ? "bg-ink text-surface" : "bg-sunk text-ink")}>{q(t)}</code>
              <span className="relative h-[14px] rounded-[3px] bg-ground">
                <span className="absolute inset-y-0 left-0 rounded-[3px]" style={{ width: `${Math.max(p * 100, 0.8)}%`, background: on ? color : `color-mix(in oklab, ${color} 35%, white)` }} />
              </span>
              <span className={cx("num text-right text-[14px]", on ? "font-bold" : "text-ink-2")}>{pctP(p)}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Parting({ part }: { part: Part }) {
  const { a, b, index } = part;
  const pa = a.probs!, pb = b.probs!;
  if (index >= pa.length || index >= pb.length) {      // one output is a prefix of the other: one run stopped first
    const shorter = pa.length < pb.length ? "BF16" : "Q4_0";
    return <p className="text-[15px] text-ink-2">Turn {part.turn + 1}, step {part.step + 1}: same prompt, and the same first {fmtInt(index)} tokens; {shorter} stops there, the other run goes on.</p>;
  }
  const prefix = pa.slice(0, index).map((t) => t[0]).join("");
  const tail = prefix.length > 96 ? "…" + prefix.slice(-96) : prefix;
  const rest = (p: Tok[]) => p.slice(index + 1, index + 14).map((t) => t[0]).join("");
  const A = LANE_STYLE.bf16, B = LANE_STYLE.q4_0;
  const branch = (L: { color: string; name: string }, p: Tok[]) => (
    <div className="flex min-w-0 items-baseline gap-3">
      <span className="flex w-[64px] shrink-0 items-center gap-2 font-sans text-[14px] font-semibold"><Dot color={L.color} />{L.name}</span>
      <code className="mono min-w-0 truncate text-[15px]">
        <span className="text-muted">…</span>
        <span className="rounded-[3px] px-[3px] text-[17px] font-bold text-surface" style={{ background: L.color }}>{vis(p[index][0])}</span>
        <span className="text-ink-2">{rest(p).replace(/\n/g, "⏎")}</span>
      </code>
    </div>
  );
  return (
    <div className="space-y-4">
      <p className="text-[15px] text-ink-2">
        Turn {part.turn + 1}, step {part.step + 1}: both models got the same prompt (<b className="num text-ink">{fmtInt(part.prompt)}</b> tokens, identical
        token ids) and wrote the same <b className="num text-ink">{index}</b> tokens. At token <b className="num text-ink">{index + 1}</b> they part:
      </p>
      <div className="rounded-lg border border-line bg-ground/60 px-4 py-3">
        <code className="mono block whitespace-pre-wrap break-all text-[14.5px] text-ink-2">{tail.replace(/\n/g, "⏎")}</code>
        <div className="mt-2.5 space-y-1.5 border-t border-line pt-2.5">
          {branch(A, pa)}
          {branch(B, pb)}
        </div>
      </div>
      <div className="grid grid-cols-2 gap-8">
        <TopK tok={pa[index]} color={A.color} title={<><Dot color={A.color} /> BF16 at token {index + 1}: top five</>} />
        <TopK tok={pb[index]} color={B.color} title={<><Dot color={B.color} /> Q4_0 at token {index + 1}: top five</>} />
      </div>
      <Note>
        Both runs sample with the same seed (temperature 0.7, top-k 20, top-p 0.8), each from its own probabilities: BF16 put {pctP(P(pa[index][1]))} on
        {" "}<code className="mono font-bold">{q(pa[index][0])}</code>, Q4_0 put {pctP(P(pb[index][1]))} on <code className="mono font-bold">{q(pb[index][0])}</code>.
        {" "}{part.next === "differs" ? "From this token on the outputs differ, so the next prompts differ too. " : ""}One step of one development task: a diagnostic, not a registered measure.
      </Note>
    </div>
  );
}

function laneStats(l: Lane) {
  const toks = l.steps.flatMap((s) => s.probs ?? []);
  const ps = toks.map((t) => P(t[1]));
  const meanLp = toks.length ? toks.reduce((a, t) => a + t[1], 0) / toks.length : NaN;
  return { n: toks.length, below: ps.filter((p) => p < 0.5).length, ppl: Math.exp(-meanLp), min: ps.length ? Math.min(...ps) : NaN };
}

function TokenMap({ lanes, part, onHover }: { lanes: Lane[]; part: Part | null; onHover: (h: { key: ConfigKey; s: Step; i: number }) => void }) {
  return (
    <div className="space-y-4">
      {lanes.map((l) => {
        const L = LANE_STYLE[l.key];
        const st = laneStats(l);
        return (
          <section key={l.key} className="rounded-xl border border-line bg-surface">
            <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-2.5" style={{ boxShadow: `inset 3px 0 0 ${L.color}` }}>
              <span className="flex items-center gap-2 text-[16px] font-bold"><Dot color={L.color} />{L.name}</span>
              <span className="num flex flex-wrap items-center gap-x-4 gap-y-1 text-[14px] text-ink-2">
                {st.n > 0 && <>
                  <span><b className="text-ink">{fmtInt(st.n)}</b> tokens</span>
                  <span><b className="text-ink">{st.below}</b> below 50%</span>
                  <span>perplexity <b className="text-ink">{st.ppl.toFixed(2)}</b></span>
                </>}
                {l.episode && <Verdict valid={l.episode.valid} error={l.episode.error_type.replace(/^multi_turn:/, "")} size="sm" />}
                {!l.episode && l.phase !== "done" && <span className="text-muted">{l.phase === "waiting" ? "waiting" : l.phase === "loading" ? "loading the model…" : "generating…"}</span>}
              </span>
            </header>
            <div className="divide-y divide-line/70">
              {l.steps.map((s) => {
                const isPart = part && part.turn === s.turn && part.step === s.step;
                return (
                  <div key={`${s.turn}:${s.step}`} className="grid grid-cols-[150px_minmax(0,1fr)] gap-4 px-5 py-2.5">
                    <div className="space-y-1">
                      <div className="num text-[14px] font-semibold">turn {s.turn + 1} · step {s.step + 1}</div>
                      <ClassBadge cls={s.failure_class} size="sm" withShort={false} />
                    </div>
                    <div className="mono text-[14px] leading-[1.75] [overflow-wrap:anywhere]">
                      {(s.probs ?? []).map((t, i) => {
                        const p = P(t[1]);
                        const b = bucket(p);
                        const here = isPart && i === part!.index;
                        return (
                          <span key={i} onMouseEnter={() => onHover({ key: l.key, s, i })}
                            className={cx("cursor-default rounded-[3px] px-[1px] whitespace-pre-wrap", here && "outline-2 outline-offset-1")}
                            style={{ background: b.bg, color: b.fg, outlineColor: here ? L.color : undefined, outlineStyle: here ? "solid" : undefined }}>
                            {t[0].includes("\n") ? t[0].replace(/\n/g, "⏎\n") : t[0]}
                          </span>
                        );
                      })}
                      {!s.probs && <span className="font-sans text-muted">no token probabilities in this recording</span>}
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        );
      })}
    </div>
  );
}

export function ConfidenceScreen({ status, run }: { status?: Status; run: RunApi }) {
  const s = run.state;
  const lanes = (["bf16", "q4_0"] as ConfigKey[]).map((k) => s.lanes[k] ?? { key: k, phase: "waiting" as const, steps: [] });
  const found = useMemo(() => firstPart(lanes[0].steps, lanes[1].steps), [lanes[0].steps, lanes[1].steps]); // eslint-disable-line react-hooks/exhaustive-deps
  const part = found && found !== "prompt" ? found : null;
  const [hover, setHover] = useState<{ key: ConfigKey; s: Step; i: number } | null>(null);
  const insp = hover && hover.s.probs?.[hover.i];
  const done = lanes.every((l) => l.episode);

  return (
    <Screen compact title="Where the two models part, token by token"
      lede="The BF16 vs Q4_0 run again, with llama-server also reporting the five most likely tokens at every token it generates (n_probs). These are the model's own probabilities, before temperature and the top-k/top-p cut. A separate run, so the timed one stays as it was; this screen shows no timing.">
      <RunBar op="confidence" status={status} run={s} onStart={run.start} liveLabel="Run both live" note="BF16, then Q4_0, with token probabilities · about 25 s" />
      {s.status === "error" && (
        <div className="flex items-center justify-between gap-4 rounded-xl border border-bad/40 bg-bad-wash px-5 py-3 text-[14px] text-bad-ink">
          <span><b>The run stopped.</b> {s.error}</span>
          <button type="button" onClick={() => run.start("replay")} className="shrink-0 rounded-lg border border-line-strong bg-surface px-3 py-1.5 font-semibold text-ink hover:bg-sunk">Replay the rehearsal instead</button>
        </div>
      )}
      {done && <SameSteps lanes={lanes} />}
      {s.status === "idle" ? (
        <div className="rounded-xl border border-dashed border-line-strong bg-surface px-6 py-10 text-center text-[15px] text-ink-2">
          Run both live (R) or replay the rehearsal (P): each step's tokens appear here as they are generated.
        </div>
      ) : (
        <>
          <Panel title={<span className="flex items-center gap-2"><GitFork size={17} aria-hidden /> The first token where the two runs differ</span>}>
            {part ? <Parting part={part} /> : found === "prompt"
              ? <p className="text-[15px] text-ink-2">The prompts differ before the outputs do.</p>
              : <p className="text-[15px] text-muted">{done ? "The two runs wrote the same tokens at every shared step." : "Waiting for both runs' first steps…"}</p>}
          </Panel>
          <div className="grid grid-cols-[minmax(0,1fr)_300px] items-start gap-5">
            <TokenMap lanes={lanes} part={part} onHover={setHover} />
            <aside className="sticky top-0 space-y-4">
              <Panel title="Token under the pointer">
                {insp && hover ? (
                  <div className="space-y-3">
                    <div className="text-[14px] text-ink-2">{LANE_STYLE[hover.key].name} · turn {hover.s.turn + 1}, step {hover.s.step + 1} · token {hover.i + 1}</div>
                    <TopK tok={insp as Tok} color={LANE_STYLE[hover.key].color} title="top five" narrow />
                  </div>
                ) : <p className="text-[14px] text-muted">Point at any token to see the five tokens the model found most likely there.</p>}
              </Panel>
              <Panel title="Shading">
                <div className="space-y-1.5 text-[14px]">
                  {BUCKETS.map((b) => (
                    <div key={b.label} className="flex items-center gap-2.5">
                      <span className="inline-block h-4 w-7 rounded-[3px] border border-line" style={{ background: b.bg }} />
                      <span className="text-ink-2">{b.label}</span>
                    </div>
                  ))}
                  <p className="pt-1 text-muted">The model's probability for the token it produced; darker means less sure.</p>
                </div>
              </Panel>
            </aside>
          </div>
        </>
      )}
    </Screen>
  );
}

function SameSteps({ lanes }: { lanes: Lane[] }) {
  const rows = lanes.map((l) => ({ l, fp: l.episode?.fingerprint, ref: l.episode?.reference_fingerprint }));
  if (rows.some((r) => !r.fp || !r.ref)) return null;
  const all = rows.every((r) => r.fp === r.ref);
  return (
    <div className={cx("flex flex-wrap items-center gap-x-5 gap-y-1.5 rounded-xl border px-5 py-2.5 text-[14px]",
      all ? "border-good/40 bg-good-wash text-good-ink" : "border-warn bg-warn-wash text-warn-ink")}>
      <span className="flex items-center gap-2 font-semibold">
        {all ? <Check size={16} strokeWidth={2.5} aria-hidden /> : <AlertTriangle size={16} aria-hidden />}
        {all ? "Asking for the probabilities changed no token: same steps as the BF16 vs Q4_0 rehearsal" : "Steps differ from the BF16 vs Q4_0 rehearsal"}
      </span>
      {rows.map((r) => (
        <span key={r.l.key} className="flex items-center gap-2 text-ink-2"><Dot color={LANE_STYLE[r.l.key].color} />{LANE_STYLE[r.l.key].name}
          <Hash value={r.fp!} n={8} />{r.fp === r.ref ? <Equal size={14} aria-label="equals" /> : <EqualNot size={14} aria-label="differs from" />}<Hash value={r.ref!} n={8} /></span>
      ))}
    </div>
  );
}
