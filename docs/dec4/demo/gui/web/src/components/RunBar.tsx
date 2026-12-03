import { History, Play, RotateCcw } from "lucide-react";
import type { ReactNode } from "react";
import type { Op, RunState, Status } from "../lib/api";
import { Button, cx, Tip } from "./ui";

/** Run controls and the mode line every live screen carries: LIVE on this laptop, or REPLAY of a named rehearsal. */
export function RunBar({ op, status, run, onStart, liveLabel, note }: {
  op: Op; status?: Status; run: RunState; onStart: (mode: "live" | "replay") => void; liveLabel: string; note?: ReactNode;
}) {
  const running = run.status === "running";
  const canLive = !!status?.live && !status?.busy;
  const reh = status?.rehearsal?.[op];
  const liveWhy = !status ? "Checking this laptop…" : status.live ? (status.busy ? "Another run is in progress" : undefined)
    : `Live run unavailable here: ${status.reasons.join("; ")}`;
  return (
    <div className="flex flex-wrap items-center justify-between gap-4">
      <div className="flex items-center gap-3">
        <Button onClick={() => onStart("live")} disabled={running || !canLive} title={liveWhy} kbd="R"
          icon={run.status === "idle" || running ? <Play size={16} fill="currentColor" aria-hidden /> : <RotateCcw size={16} aria-hidden />}>
          {run.status === "idle" || running ? liveLabel : "Run again"}
        </Button>
        <Button variant="secondary" onClick={() => onStart("replay")} disabled={running || !reh || (!!status?.busy && !running)} kbd="P"
          title={reh ? `Replays the rehearsal run of ${reh.recorded_at} (${reh.device}), step by step` : "No rehearsal file"}
          icon={<History size={16} aria-hidden />}>
          Replay rehearsal
        </Button>
      </div>
      <ModeLine run={run} status={status} note={note} />
    </div>
  );
}

function ModeLine({ run, status, note }: { run: RunState; status?: Status; note?: ReactNode }) {
  const h = run.header;
  if (run.status === "idle") {
    return (
      <div className="text-right text-[14px] text-ink-2">
        {status && (
          <span>
            This laptop: <b>{status.device}</b>, {status.gpu} · llama.cpp <span className="num">{status.llama_build?.replace(/^.*\(build (\d+).*$/, "build $1") ?? "not found"}</span>
          </span>
        )}
        {note && <div className="text-[14px] text-muted">{note}</div>}
      </div>
    );
  }
  const live = run.mode === "live";
  return (
    <div className="flex items-center gap-3 text-right">
      <Tip text={live ? "Running now on this laptop through the study's code path" : "A saved run, replayed step by step; nothing is running"}>
        <span tabIndex={0} className={cx("inline-flex h-8 items-center gap-2 rounded-lg px-3 text-[14px] font-bold tracking-[0.04em]",
          live ? "bg-bad text-white" : "bg-warn-wash text-warn-ink border border-warn")}>
          {live ? <span className={cx("inline-block size-2 rounded-full bg-white", run.status === "running" && "live-dot")} /> : <History size={15} aria-hidden />}
          {live ? "LIVE" : "REPLAY"}
        </span>
      </Tip>
      <div className="text-[14px] leading-snug text-ink-2">
        {h ? (
          live ? <>on this laptop · {h.device}{h.gpu ? `, ${h.gpu}` : ""} · llama.cpp {shortBuild(h.llama_build)}</>
            : <>rehearsal of {h.recorded_at} · {h.device}{h.gpu ? `, ${h.gpu}` : ""} · llama.cpp {shortBuild(h.llama_build)}</>
        ) : "starting…"}
        {note && <div className="text-muted">{note}</div>}
      </div>
    </div>
  );
}

const shortBuild = (b?: string | null) => b?.replace(/^.*\(build (\d+).*$/, "build $1") ?? "";
