// Failure classes of codebook v0 (docs/codebook_v0.md; rules in testbed/classifier.py). The plain-language "why" is
// the decision rule as the terminal driver prints it (docs/dec4/demo/live_episode.py, WHY). Two classes were added by
// decisions 3a/3b and are not yet confirmed by the advisor: the screen says so wherever they appear.
export interface ClassInfo {
  failure: boolean;
  short: string;
  why: string;
  proposed?: { decision: string; otherwise: string };
}

export const CLASSES: Record<string, ClassInfo> = {
  ok_call: { failure: false, short: "tool call", why: "Parsed, known, schema-valid call that executed." },
  end_turn: { failure: false, short: "closes the turn", why: "No call after one or more calls in the turn: the model closes the turn." },
  abstain_ok: { failure: false, short: "correct refusal", why: "No call on a turn whose ground truth is empty." },
  reply: { failure: false, short: "message to the user", why: "τ²: no call, a text message to the simulated user." },
  truncated: { failure: true, short: "hit the token budget", why: "Generation hit the token budget (n_predict)." },
  malformed: { failure: true, short: "broken call", why: "A tool-call block that is not one {\"name\", \"arguments\"} object." },
  forced_quit: { failure: true, short: "step limit", why: "The 21st step of a turn (bfcl's 20-step limit)." },
  unknown_tool: { failure: true, short: "unknown tool", why: "A call names a tool that is not in the task's tool list." },
  invalid_args: { failure: true, short: "bad arguments", why: "A call breaks the tool's schema (missing required, unknown argument, wrong type)." },
  exec_error: { failure: true, short: "tool raised", why: "The tool executor raised an error." },
  tool_error_payload: {
    failure: true, short: "tool returned an error", why: "The tool returned an error object without raising.",
    proposed: { decision: "3b", otherwise: "ok_call" },
  },
  missing_call: { failure: true, short: "no call", why: "The turn needs a call; the model answered in text without one." },
  missing_call_direct_answer: {
    failure: true, short: "answered without the tool",
    why: "The turn needs a call; the model answered the request itself in text instead.",
    proposed: { decision: "3a", otherwise: "missing_call" },
  },
};

export const info = (c: string): ClassInfo => CLASSES[c] ?? { failure: false, short: c, why: "" };

export const LANE_STYLE = {
  bf16: { color: "var(--color-bf16)", wash: "var(--color-bf16-wash)", name: "BF16", role: "reference, 16-bit" },
  q4_0: { color: "var(--color-q40)", wash: "var(--color-q40-wash)", name: "Q4_0", role: "4-bit (pure)" },
  r1: { color: "var(--color-r1)", wash: "var(--color-r1-wash)", name: "Q4_0 + R1", role: "same 4-bit file, tool-call grammar" },
} as const;
