import { ArrowRight } from "lucide-react";
import type { ReactNode } from "react";
import type { ScreenId } from "../App";
import { cx, Tip } from "../components/ui";
import { Screen } from "./Screen";

/** The pipeline map (docs/dec4/demo/frames/pipeline.png) as a working page: every part opens the screen that shows it. */
export function OverviewScreen({ go }: { go: (s: ScreenId) => void }) {
  return (
    <Screen title="How one run moves through the testbed"
      lede="Where in a small agent's conversation does 4-bit damage appear, and which repair fixes it, at what cost? Each part below opens the screen that shows it; the three marked live run on this laptop during the meeting.">
      <div>
        {/* pre-registration band */}
        <Node onClick={() => go("tests")} className="w-full !min-h-0 bg-ground" title="Pre-registration on OSF (xwq5y)"
          body="Hypotheses, analysis plan, holdout task list, and the hash of every run spec, filed before the confirmatory runs" />
        <div className="grid grid-cols-[1fr_1fr_3.2fr_0.9fr_1fr_1fr] gap-0 px-[4%] max-[1759px]:hidden">
          <Link label="hash of the run specs" />
          <div /><div /><div /><div />
          <Link label="registered analysis" />
        </div>

        {/* main row: one line on a wide screen, two on a laptop-width window */}
        <div className="flex flex-col items-stretch max-[1759px]:mt-4 min-[1760px]:flex-row">
        <div className="grid flex-[5.2] grid-cols-[1fr_auto_1fr_auto_3.2fr] items-stretch">
          <Node onClick={() => go("config")} title="Experiment config + run registry" body="One YAML file expands into run specs with stable ids" />
          <Flow />
          <Node onClick={() => go("cluster")} title="Slurm arrays on the CoE HPC" body="Requeued after a walltime cut; resume is exact" />
          <Flow />
          <div className="rounded-xl border border-line bg-ground p-3">
            <div className="mb-2 flex items-center justify-between px-1 text-[14px] font-semibold text-ink-2">
              <span>The episode loop, one step at a time</span>
              <span className="text-muted">cluster and laptop</span>
            </div>
            <div className="grid grid-cols-[1fr_auto_1fr_auto_1fr] items-stretch">
              <Node onClick={() => go("break")} live title="llama-server" body="CUDA or CPU on the cluster; Metal here" />
              <Flow both />
              <Node onClick={() => go("break")} live title="Episode runner" body="Prompt format, call parser, turn loop" />
              <Flow both />
              <Node onClick={() => go("record")} title="BFCL tools + checker" body="Executes each call; checks the episode" />
            </div>
          </div>
        </div>
          <div className="max-[1759px]:hidden"><Flow /></div>
          <div className="flex items-center gap-2 py-2 pl-2 text-[14px] text-muted min-[1760px]:hidden" aria-hidden>
            <svg width="14" height="22" viewBox="0 0 14 22"><path d="M7 1 V20 M2 15 L7 21 L12 15" fill="none" stroke="currentColor" strokeWidth="1.8" /></svg>each step then goes to
          </div>
        <div className="grid flex-[2.9] grid-cols-[0.9fr_auto_1fr_auto_1fr] items-stretch">
          <Node onClick={() => go("record")} title="Step logger" body="Every step: prompt hash, output, call, result" />
          <Flow />
          <Node onClick={() => go("classes")} title="Failure classifier + codebook" body="One class per step, first rule wins" />
          <Flow />
          <Node onClick={() => go("damage")} title="Damage map + registered tests" body="Where 4-bit hurts; what the holdout says" />
        </div>
        </div>

        {/* repairs and cost */}
        <div className="mt-8 grid grid-cols-[3fr_1.35fr] gap-6">
          <div className="rounded-xl border border-line bg-ground p-3">
            <div className="mb-2 px-1 text-[14px] font-semibold text-ink-2">Formats and repairs, as model files and grammars on the same runtime</div>
            <div className="grid grid-cols-4 gap-3">
              <Node onClick={() => go("quantize")} live title="4-bit formats" body="Q4_0 · Q4_K_M · IQ4_XS, with KL checks" />
              <Node onClick={() => go("repair")} live title="R1 grammar" body="Tool calls constrained to well-formed JSON" />
              <Node onClick={() => go("kl")} title="R2 added bits" body="Q8_0 · R2b layer-selective · R2c routing" />
              <Node onClick={() => go("kl")} title="R3 QAD" body="Q4_0 trained against BF16 (KL, KL + CE)" />
            </div>
          </div>
          <Node onClick={() => go("cost")} className="bg-surface" title="C4 cost harness (295B, M6)"
            body="The same runner and server with a profiler: latency, decode time, energy, memory. Pilot ran end to end." />
        </div>
      </div>
      <p className="flex items-center gap-2 text-[14px] text-muted">
        <span className="inline-flex items-center gap-1 rounded px-1.5 text-[12px] font-bold tracking-[0.05em] text-bad-ink border border-bad/50">LIVE</span>
        runs on this laptop during the meeting; everything else reads the study's committed results and recorded cluster logs.
      </p>
    </Screen>
  );
}

function Node({ title, body, onClick, live, className }: { title: string; body: ReactNode; onClick: () => void; live?: boolean; className?: string }) {
  return (
    <button type="button" onClick={onClick}
      className={cx("group flex h-full min-h-[118px] min-w-0 flex-col justify-between rounded-lg border border-line-strong/70 bg-surface p-3.5 text-left transition-[border-color,box-shadow,transform] duration-150 hover:-translate-y-px hover:border-ink hover:shadow-[0_4px_14px_rgba(26,26,25,0.10)]", className)}>
      <div>
        <div className="flex items-start justify-between gap-2">
          <span className="text-[15px] font-bold leading-snug">{title}</span>
          {live && <span className="mt-0.5 inline-flex shrink-0 items-center rounded px-1.5 text-[12px] font-bold tracking-[0.05em] text-bad-ink border border-bad/50">LIVE</span>}
        </div>
        <p className="mt-1 text-[14.5px] leading-snug text-ink-2">{body}</p>
      </div>
      <span className="mt-2 inline-flex items-center gap-1 text-[13px] font-semibold text-muted group-hover:text-ink">open <ArrowRight size={13} aria-hidden /></span>
    </button>
  );
}

function Flow({ both }: { both?: boolean }) {
  return (
    <div className="flex items-center justify-center px-1.5 text-line-strong" aria-hidden>
      <svg width="22" height="12" viewBox="0 0 22 12">
        {both && <path d="M7 1 L1 6 L7 11" fill="none" stroke="currentColor" strokeWidth="1.8" />}
        <path d="M1 6 H21 M15 1 L21 6 L15 11" fill="none" stroke="currentColor" strokeWidth="1.8" />
      </svg>
    </div>
  );
}

function Link({ label }: { label: string }) {
  return (
    <Tip text={label}>
      <div className="flex h-10 flex-col items-center justify-center" aria-hidden>
        <svg width="12" height="40" viewBox="0 0 12 40"><path d="M6 0 V34 M1 29 L6 35 L11 29" fill="none" stroke="var(--color-line-strong)" strokeWidth="1.6" strokeDasharray="3 3" /></svg>
      </div>
    </Tip>
  );
}
