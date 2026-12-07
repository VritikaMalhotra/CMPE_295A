import * as Tooltip from "@radix-ui/react-tooltip";
import { AlertTriangle, Check, CircleSlash, Info, X } from "lucide-react";
import type { ReactNode } from "react";
import { info } from "../lib/classes";

export function cx(...c: (string | false | null | undefined)[]) {
  return c.filter(Boolean).join(" ");
}

export function Button({ children, onClick, variant = "primary", disabled, title, kbd, icon }: {
  children: ReactNode; onClick?: () => void; variant?: "primary" | "secondary" | "ghost"; disabled?: boolean;
  title?: string; kbd?: string; icon?: ReactNode;
}) {
  const base = "inline-flex items-center gap-2 h-10 px-4 rounded-lg text-[15px] font-semibold transition-colors duration-150 disabled:cursor-not-allowed select-none";
  const v = {
    primary: "bg-ink text-surface hover:bg-[#33322e] active:bg-black disabled:bg-sunk disabled:text-muted",
    secondary: "bg-surface text-ink border border-line-strong hover:bg-sunk active:bg-line disabled:text-muted disabled:border-line",
    ghost: "text-ink-2 hover:bg-sunk hover:text-ink disabled:text-muted",
  }[variant];
  const btn = (
    <button type="button" className={cx(base, v)} onClick={onClick} disabled={disabled}>
      {icon}
      {children}
      {kbd && <Kbd dark={variant === "primary" && !disabled}>{kbd}</Kbd>}
    </button>
  );
  return title ? <Tip text={title}>{disabled ? <span tabIndex={0}>{btn}</span> : btn}</Tip> : btn;
}

export function Kbd({ children, dark }: { children: ReactNode; dark?: boolean }) {
  return (
    <kbd className={cx("ml-1 inline-flex min-w-5 h-5 items-center justify-center rounded px-1 text-[11px] font-medium",
      dark ? "bg-white/15 text-white/80" : "bg-sunk text-muted border border-line")}>{children}</kbd>
  );
}

export function Tip({ text, children, side = "top" }: { text: ReactNode; children: ReactNode; side?: "top" | "bottom" | "left" | "right" }) {
  return (
    <Tooltip.Root delayDuration={250}>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content side={side} sideOffset={6}
          className="z-50 max-w-sm rounded-lg bg-ink px-3 py-2 text-[14px] leading-snug text-surface shadow-[0_6px_24px_rgba(0,0,0,0.18)]">
          {text}
          <Tooltip.Arrow className="fill-ink" />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

/** A failure class as the codebook names it: icon + class id + plain words; proposed classes carry their status. */
export function ClassBadge({ cls, size = "md", withShort = true }: { cls: string; size?: "sm" | "md"; withShort?: boolean }) {
  const i = info(cls);
  const tone = i.failure ? "bg-bad-wash text-bad-ink" : "bg-sunk text-ink-2";
  const Icon = i.failure ? X : Check;
  return (
    <span className="inline-flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-1">
      <span className={cx("inline-flex items-center gap-1 rounded-md font-mono font-medium", tone,
        size === "sm" ? "h-6 px-1.5 text-[14px]" : "h-7 px-2 text-[14px]")}>
        <Icon size={size === "sm" ? 13 : 14} strokeWidth={2.5} aria-hidden />
        {cls}
      </span>
      {withShort && <span className={cx("truncate text-[14px]", i.failure ? "text-bad-ink" : "text-muted")}>{i.short}</span>}
      {i.proposed && <ProposedTag decision={i.proposed.decision} otherwise={i.proposed.otherwise} />}
    </span>
  );
}

export function ProposedTag({ decision, otherwise }: { decision: string; otherwise?: string }) {
  return (
    <Tip text={<>Proposed class (decision {decision}), not yet confirmed by the advisor.{otherwise && <> Without it this step is <code>{otherwise}</code>.</>}</>}>
      <span tabIndex={0} className="inline-flex h-6 shrink-0 items-center gap-1 rounded-md border border-warn bg-warn-wash px-1.5 text-[14px] font-semibold text-warn-ink">
        <AlertTriangle size={12} strokeWidth={2.5} aria-hidden /> proposed · {decision} · advisor to confirm
      </span>
    </Tip>
  );
}

export function Verdict({ valid, error, size = "md" }: { valid: boolean; error?: string; size?: "sm" | "md" | "lg" }) {
  const big = size === "lg";
  return (
    <span className={cx("inline-flex items-center gap-2 rounded-lg font-semibold",
      valid ? "bg-good-wash text-good-ink" : "bg-bad-wash text-bad-ink",
      big ? "h-11 px-4 text-[18px]" : size === "md" ? "h-8 px-3 text-[15px]" : "h-7 px-2 text-[14px]")}>
      {valid ? <Check size={big ? 20 : 16} strokeWidth={3} aria-hidden /> : <CircleSlash size={big ? 20 : 16} strokeWidth={2.5} aria-hidden />}
      {valid ? "Pass" : "Fail"}
      {!valid && error && <span className="font-mono text-[14px] font-medium opacity-90">{error}</span>}
    </span>
  );
}

export function Panel({ children, className, title, aside, pad = true }: {
  children: ReactNode; className?: string; title?: ReactNode; aside?: ReactNode; pad?: boolean;
}) {
  return (
    <section className={cx("rounded-xl border border-line bg-surface shadow-[0_1px_2px_rgba(26,26,25,0.05)]", className)}>
      {title && (
        <header className="flex items-center justify-between gap-4 border-b border-line px-5 py-3">
          <h2 className="text-[16px] font-bold">{title}</h2>
          {aside && <div className="text-[14px] text-muted">{aside}</div>}
        </header>
      )}
      <div className={pad ? "p-5" : ""}>{children}</div>
    </section>
  );
}

export function Note({ children, tone = "info" }: { children: ReactNode; tone?: "info" | "warn" }) {
  return (
    <p className={cx("flex items-start gap-2 text-[14px] leading-snug", tone === "warn" ? "text-warn-ink" : "text-ink-2")}>
      {tone === "warn" ? <AlertTriangle size={16} className="mt-0.5 shrink-0" aria-hidden /> : <Info size={16} className="mt-0.5 shrink-0 text-muted" aria-hidden />}
      <span>{children}</span>
    </p>
  );
}

/** A SHA-256 or hash, grouped for reading aloud; `match` highlights the shared prefix. */
export function Hash({ value, n = 16, className }: { value: string; n?: number; className?: string }) {
  const v = value.slice(0, n);
  const groups = v.match(/.{1,4}/g) ?? [];
  return (
    <code className={cx("mono num tracking-tight", className)}>
      {groups.map((g, i) => (
        <span key={i} className={i ? "ml-[0.35em]" : ""}>{g}</span>
      ))}
      {value.length > n && <span className="text-muted">…</span>}
    </code>
  );
}

export function Dot({ color, size = 10 }: { color: string; size?: number }) {
  return <span aria-hidden className="inline-block shrink-0 rounded-full" style={{ width: size, height: size, background: color }} />;
}

export function Stat({ label, value, sub }: { label: ReactNode; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="text-[14px] text-muted">{label}</div>
      <div className="num mt-0.5 text-[22px] font-bold leading-tight">{value}</div>
      {sub && <div className="mt-0.5 text-[14px] text-ink-2">{sub}</div>}
    </div>
  );
}
