import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import type { ReactNode } from "react";
import type { ConfigKey, Step } from "../lib/api";
import { fmtInt } from "../lib/api";
import { info, LANE_STYLE } from "../lib/classes";
import { ClassBadge, cx, Dot, Hash } from "./ui";

function pretty(s: string) {
  try {
    return JSON.stringify(JSON.parse(s), null, 2);
  } catch {
    return s;
  }
}

export function StepDrawer({ sel, onClose, showTiming, side = "right" }: {
  sel: { key: ConfigKey; step: Step } | null; onClose: () => void; showTiming: boolean; side?: "left" | "right";
}) {
  const s = sel?.step;
  const st = sel ? LANE_STYLE[sel.key] : null;
  return (
    <Dialog.Root open={!!sel} onOpenChange={(o) => !o && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-ink/10" />
        <Dialog.Content
          className={cx("fixed inset-y-0 z-50 flex w-[min(620px,46vw)] flex-col border-line bg-surface outline-none",
            side === "right" ? "right-0 border-l shadow-[-12px_0_40px_rgba(0,0,0,0.12)]" : "left-0 border-r shadow-[12px_0_40px_rgba(0,0,0,0.12)]")}>
          {s && st && (
            <>
              <header className="flex items-start justify-between gap-4 border-b border-line px-6 py-4" style={{ boxShadow: `inset 0 3px 0 ${st.color}` }}>
                <div>
                  <Dialog.Title className="flex items-center gap-2 text-[19px] font-bold">
                    <Dot color={st.color} /> {st.name} · turn {s.turn + 1}, step {s.step + 1}
                  </Dialog.Title>
                  <Dialog.Description className="mt-1 text-[14px] text-muted">One step as the step logger wrote it: what the model produced, what ran, how it was classified.</Dialog.Description>
                </div>
                <Dialog.Close className="rounded-lg p-2 text-muted hover:bg-sunk hover:text-ink" aria-label="Close"><X size={18} /></Dialog.Close>
              </header>
              <div className="flex-1 space-y-6 overflow-y-auto px-6 py-5">
                <Section title="Classification (codebook v0)">
                  <ClassBadge cls={s.failure_class} />
                  <p className="mt-2 text-[14px] leading-snug text-ink-2">{info(s.failure_class).why}</p>
                  <p className="mt-1 text-[14px] text-muted">The rules are checked in order; the first that fires gives the class.</p>
                </Section>
                <Section title="Model output (raw)">
                  <Pre>{s.raw_text || "(empty)"}</Pre>
                </Section>
                {s.decoded_calls.length > 0 && (
                  <Section title="Parsed call → executed by bfcl's tool executor">
                    {s.decoded_calls.map((c, i) => (
                      <div key={i} className="space-y-2">
                        <Pre>{c}</Pre>
                        {s.execution_results[i] && <Pre muted>{pretty(s.execution_results[i])}</Pre>}
                      </div>
                    ))}
                  </Section>
                )}
                {showTiming && s.prompt_tokens != null && (
                  <Section title="Measured on this step">
                    <dl className="grid grid-cols-3 gap-x-6 gap-y-3 text-[14px]">
                      <Field k="prompt tokens" v={fmtInt(s.prompt_tokens)} />
                      <Field k="generated tokens" v={fmtInt(s.completion_tokens ?? 0)} />
                      <Field k="stop" v={s.stop_reason ?? "–"} />
                      <Field k="first token" v={`${(s.ttft_ms ?? 0).toFixed(0)} ms`} />
                      <Field k="decoding" v={`${(s.decode_ms ?? 0).toFixed(0)} ms`} />
                      <Field k="whole step" v={`${((s.latency_ms ?? 0) / 1000).toFixed(2)} s`} />
                    </dl>
                  </Section>
                )}
                {s.prompt_tokens_sha256 && (
                  <Section title="Prompt identity">
                    <div className="text-[14px] text-ink-2">SHA-256 of the prompt's token ids: <Hash value={s.prompt_tokens_sha256} n={24} /></div>
                  </Section>
                )}
                {s.cluster && (
                  <Section title="The cluster's recorded run, same turn and step">
                    <p className={cx("text-[14px] font-semibold", s.cluster.status === "same" ? "text-good-ink" : "text-warn-ink")}>
                      {s.cluster.status === "same" ? "Identical: same prompt token ids and the same output."
                        : s.cluster.status === "differs" ? "Same prompt, different sampled output: the runs part here (another GPU, another llama.cpp build)."
                          : "After the runs parted, prompts differ, so this step is not comparable."}
                    </p>
                    {s.cluster.raw_text != null && s.cluster.status !== "same" && (
                      <div className="mt-2 space-y-2">
                        {s.cluster.failure_class && <ClassBadge cls={s.cluster.failure_class} size="sm" />}
                        <Pre muted>{s.cluster.raw_text}</Pre>
                      </div>
                    )}
                  </Section>
                )}
              </div>
            </>
          )}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h3 className="mb-2 text-[14px] font-bold uppercase tracking-[0.05em] text-muted">{title}</h3>
      {children}
    </section>
  );
}

function Pre({ children, muted }: { children: ReactNode; muted?: boolean }) {
  return (
    <pre className={cx("mono overflow-x-auto whitespace-pre-wrap break-words rounded-lg border border-line px-4 py-3 text-[14.5px] leading-relaxed",
      muted ? "bg-ground text-ink-2" : "bg-sunk/60 text-ink")}>{children}</pre>
  );
}

function Field({ k, v }: { k: string; v: ReactNode }) {
  return (
    <div>
      <dt className="text-[13px] text-muted">{k}</dt>
      <dd className="num font-semibold">{v}</dd>
    </div>
  );
}
