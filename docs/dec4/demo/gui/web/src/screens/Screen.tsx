import type { ReactNode } from "react";

/** One screen: a heading that says what the screen shows, one paragraph of context, then the work area. */
export function Screen({ title, lede, children, compact }: { title: string; lede?: ReactNode; children: ReactNode; compact?: boolean }) {
  return (
    <div className={compact ? "mx-auto max-w-[1680px] space-y-4" : "mx-auto max-w-[1680px] space-y-5"}>
      <header className="max-w-[1180px]">
        <h1 className={compact ? "text-[25px] font-bold leading-tight tracking-[-0.01em] text-balance" : "text-[28px] font-bold leading-tight tracking-[-0.01em] text-balance"}>{title}</h1>
        {lede && <p className={compact ? "mt-1.5 text-[15px] leading-relaxed text-ink-2 text-pretty" : "mt-2 text-[16px] leading-relaxed text-ink-2 text-pretty"}>{lede}</p>}
      </header>
      {children}
    </div>
  );
}

export function Missing({ what, error }: { what: string; error?: string }) {
  return (
    <div className="rounded-xl border border-dashed border-line-strong bg-surface px-6 py-10 text-center text-[15px] text-ink-2">
      {error ? <>Could not read {what}: <code className="mono text-[13px]">{error}</code></> : <>Loading {what}…</>}
    </div>
  );
}
