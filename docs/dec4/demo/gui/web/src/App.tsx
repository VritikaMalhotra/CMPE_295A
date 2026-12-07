import * as Tooltip from "@radix-ui/react-tooltip";
import {
  Binary, ChartColumnBig, ChartGantt, Cpu, FlaskConical, GitBranch, History, Layers, ListChecks, Map, Network, Server, ShieldCheck,
  ScanSearch, Tags, Wrench,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { ComponentType } from "react";
import { cx, Kbd } from "./components/ui";
import type { Op, Status } from "./lib/api";
import { useFetch, useRun } from "./lib/api";
import type { Data } from "./lib/data";
import { BreakScreen, QuantizeScreen, RepairScreen } from "./screens/Live";
import { OverviewScreen } from "./screens/Overview";
import { ClassesScreen, ClusterScreen, ConfigScreen, RecordScreen } from "./screens/Testbed";
import { CostScreen, DamageScreen, KlScreen, TestsScreen } from "./screens/Results";
import { HistoryScreen, TraceScreen } from "./screens/Diagnostics";
import { ConfidenceScreen } from "./screens/Confidence";

export type ScreenId = "overview" | "config" | "cluster" | "quantize" | "break" | "record" | "classes" | "repair"
  | "damage" | "kl" | "tests" | "cost" | "trace" | "confidence" | "history";

interface NavItem { id: ScreenId; label: string; icon: ComponentType<{ size?: number; className?: string }>; live?: Op }
const NAV: { group: string; items: NavItem[] }[] = [
  { group: "The testbed", items: [
    { id: "overview", label: "How a run flows", icon: Network },
    { id: "config", label: "Config and registry", icon: Binary },
    { id: "cluster", label: "Runs on the cluster", icon: Server },
  ] },
  { group: "Live on this laptop", items: [
    { id: "quantize", label: "Quantize", icon: Layers, live: "quantize" },
    { id: "break", label: "BF16 vs Q4_0", icon: FlaskConical, live: "break" },
    { id: "record", label: "The cluster's runs", icon: GitBranch },
    { id: "classes", label: "Failure classes", icon: Tags },
    { id: "repair", label: "Repair R1", icon: Wrench, live: "repair" },
  ] },
  { group: "Results", items: [
    { id: "damage", label: "Damage map", icon: Map },
    { id: "kl", label: "Formats and repairs", icon: ChartColumnBig },
    { id: "tests", label: "Registered tests", icon: ListChecks },
    { id: "cost", label: "Cost pipeline (295B)", icon: Cpu },
  ] },
  { group: "Diagnostics", items: [
    { id: "trace", label: "Trace and signals", icon: ChartGantt },
    { id: "confidence", label: "Token view", icon: ScanSearch, live: "confidence" },
    { id: "history", label: "Run history", icon: History },
  ] },
];
const ORDER = NAV.flatMap((g) => g.items.map((i) => i.id));

function useHashScreen(): [ScreenId, (s: ScreenId) => void] {
  const read = () => (ORDER.includes(location.hash.slice(2) as ScreenId) ? (location.hash.slice(2) as ScreenId) : "overview");
  const [id, setId] = useState<ScreenId>(read);
  useEffect(() => {
    const f = () => setId(read());
    addEventListener("hashchange", f);
    return () => removeEventListener("hashchange", f);
  }, []);
  return [id, (s) => { location.hash = `/${s}`; }];
}

export default function App() {
  const [screen, go] = useHashScreen();
  const status = useFetch<Status>("/api/status");
  const data = useFetch<Data>("/api/data");
  const runs = { quantize: useRun("quantize"), break: useRun("break"), repair: useRun("repair"), confidence: useRun("confidence") };
  const [traceRun, setTraceRun] = useState<string | null>(null);
  const openTrace = (id: string) => { setTraceRun(id); go("trace"); };
  const anyRunning = Object.values(runs).some((r) => r.state.status === "running");

  // refresh "busy" and availability after each run
  useEffect(() => {
    if (!anyRunning) status.reload();
  }, [anyRunning]); // eslint-disable-line react-hooks/exhaustive-deps

  const move = useCallback((d: number) => {
    const i = ORDER.indexOf(screen);
    go(ORDER[Math.min(ORDER.length - 1, Math.max(0, i + d))]);
  }, [screen]); // eslint-disable-line react-hooks/exhaustive-deps

  // presenter keys: PageDown/PageUp or →/← move between screens (a clicker sends these); R runs live, P replays
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
      const t = e.target as HTMLElement;
      if (t?.closest("input, textarea, [role=dialog]")) return;
      if (e.key === "PageDown" || e.key === "ArrowRight") { e.preventDefault(); move(1); }
      else if (e.key === "PageUp" || e.key === "ArrowLeft") { e.preventDefault(); move(-1); }
      else if (e.key === "r" || e.key === "p") {
        const op = NAV.flatMap((g) => g.items).find((i) => i.id === screen)?.live;
        if (op && !anyRunning) {
          if (e.key === "r" && status.data?.live) runs[op].start("live");
          if (e.key === "p") runs[op].start("replay");
        }
      }
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  });

  const body = useMemo(() => {
    const d = data.data;
    // one operation at a time: while any runs, the other screens' run buttons are off too
    const st = status.data ? { ...status.data, busy: status.data.busy || anyRunning } : undefined;
    switch (screen) {
      case "overview": return <OverviewScreen go={go} />;
      case "config": return <ConfigScreen data={d} />;
      case "cluster": return <ClusterScreen data={d} />;
      case "quantize": return <QuantizeScreen status={st} run={runs.quantize} />;
      case "break": return <BreakScreen status={st} run={runs.break} data={d} openTrace={openTrace} />;
      case "record": return <RecordScreen data={d} />;
      case "classes": return <ClassesScreen data={d} live={runs.break.state} />;
      case "repair": return <RepairScreen status={st} run={runs.repair} data={d} />;
      case "damage": return <DamageScreen data={d} />;
      case "kl": return <KlScreen data={d} />;
      case "tests": return <TestsScreen data={d} />;
      case "cost": return <CostScreen data={d} />;
      case "trace": return <TraceScreen runId={traceRun} setRunId={setTraceRun} />;
      case "confidence": return <ConfidenceScreen status={st} run={runs.confidence} />;
      case "history": return <HistoryScreen openTrace={openTrace} goLive={() => go("break")} />;
    }
  }, [screen, data.data, status.data, anyRunning, runs.quantize.state, runs.break.state, runs.repair.state, runs.confidence.state, traceRun]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <Tooltip.Provider>
      <div className="grid h-dvh grid-cols-[272px_minmax(0,1fr)] overflow-hidden">
        <Rail screen={screen} go={go} status={status.data} running={Object.fromEntries(Object.entries(runs).map(([k, r]) => [k, r.state.status === "done" ? `done:${r.state.mode}` : r.state.status]))} />
        <main className="overflow-y-auto px-10 pb-12 pt-6" id="main">{body}</main>
      </div>
    </Tooltip.Provider>
  );
}

function Rail({ screen, go, status, running }: { screen: ScreenId; go: (s: ScreenId) => void; status?: Status; running: Record<string, string> }) {
  return (
    <nav className="flex min-h-0 flex-col bg-rail text-rail-ink" aria-label="Screens">
      <div className="px-6 pb-4 pt-6 [@media(max-height:1000px)]:pb-3 [@media(max-height:1000px)]:pt-5">
        <div className="flex items-center gap-2.5">
          <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden>
            <rect x="3" y="8" width="26" height="5" rx="2.5" fill="var(--color-bf16)" />
            <rect x="3" y="19" width="15" height="5" rx="2.5" fill="var(--color-q40)" />
          </svg>
          <span className="text-[17px] font-bold leading-tight">Quantization testbed</span>
        </div>
        <p className="mt-2 text-[14px] leading-snug text-rail-muted [@media(max-height:1000px)]:hidden">Where 4-bit quantization breaks small tool-calling agents, and which repairs fix it</p>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-3 pb-4">
        {NAV.map((g) => (
          <div key={g.group} className="mb-3">
            <div className="px-3 pb-1.5 text-[13px] font-bold uppercase tracking-[0.08em] text-rail-muted">{g.group}</div>
            <ul className="space-y-0.5">
              {g.items.map((it) => {
                const Icon = it.icon;
                const active = it.id === screen;
                const run = it.live ? running[it.live] : undefined;
                return (
                  <li key={it.id}>
                    <a href={`#/${it.id}`} onClick={(e) => { e.preventDefault(); go(it.id); }}
                      aria-current={active ? "page" : undefined}
                      className={cx("flex h-9 items-center gap-3 rounded-lg px-3 text-[15px] transition-colors duration-150 [@media(max-height:1000px)]:h-8",
                        active ? "bg-rail-2 text-white font-semibold" :"text-rail-ink/85 hover:bg-rail-2/70 hover:text-white")}>
                      <Icon size={17} className={active ? "text-white" : "text-rail-muted"} />
                      <span className="flex-1 truncate">{it.label}</span>
                      {it.live && (
                        <span className={cx("inline-flex items-center gap-1 rounded px-1.5 text-[12px] font-bold tracking-[0.05em]",
                          run === "running" ? "bg-bad text-white" : run?.startsWith("done") ? "bg-rail-line text-rail-ink" : "text-rail-muted border border-rail-line")}>
                          {run === "running" && <span className="live-dot inline-block size-1.5 rounded-full bg-white" />}
                          {run === "running" ? "RUNNING" : run === "done:live" ? "RAN LIVE" : run === "done:replay" ? "REPLAYED" : "LIVE"}
                        </span>
                      )}
                    </a>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>
      <div className="border-t border-rail-line px-6 py-3 text-[13px] leading-relaxed text-rail-muted">
        <div className="flex items-center gap-2 text-rail-ink">
          <ShieldCheck size={15} className={status?.live ? "text-[#6fd38a]" : "text-rail-muted"} />
          {status ? (status.live ? "Live runs ready on this laptop" : "Replays only on this machine") : "Checking this laptop…"}
        </div>
        {status && <div className="mt-1">{status.device} · {status.gpu} · llama.cpp {status.llama_build?.replace(/^.*\(build (\d+).*$/, "build $1") ?? "missing"}</div>}
        <div className="mt-2.5 grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-2 gap-y-1.5 [@media(max-height:1000px)]:hidden">
          <span className="flex gap-1"><Kbd>←</Kbd><Kbd>→</Kbd></span><span>move between screens</span>
          <span className="flex gap-1"><Kbd>R</Kbd><Kbd>P</Kbd></span><span>run live · replay</span>
        </div>
      </div>
    </nav>
  );
}
