#!/usr/bin/env python3
"""Node-hour and wall-time estimate for the CPU arm of C4, scope option C (docs/m3_c4_plan.md §5), from the pilot.

Inputs (read-only):
- the C2 CPU holdout runs at 4 threads (hold_cpu_qwen3_0p6b, hold_cpu_qwen3_1p7b): mean episode wall time, BF16 and
  Q4_0;
- the C1/C3 CUDA holdout runs (hold_ref_, hold_h1_, hold_c3_<model>, all seeds): prompt tokens per episode for every
  option C configuration, and for R2c the probe's tokens and which copy served each step;
- the pilot (c4_pilot_qwen3_0p6b): Q4_0 steps only, for the whole-node speedup and the per-block overhead.

Only Q4_0 is read from the pilot: the speedup is the time C2's 4-thread median rates would take on the pilot's Q4_0
steps, divided by the measured time. No repair configuration is read from the pilot.

Model (CPU time is about 93% prompt processing, so cost follows prompt tokens):
- 4-thread seconds per CUDA prompt token, per model and format: k = C2 episode time / C1 prompt tokens per episode.
- A configuration's episode time = k(format) x its own C1/C3 prompt tokens per episode. R1 and both QAD models use
  k(Q4_0). R2c = k(Q4_0) x (probe tokens + tokens served by the Q4_0 copy) + k(Q8_0) x tokens served by the Q8_0 copy:
  with the prompt cache off, every R2c step processes its prompt twice.
- Q8_0 has no CPU measurement: the high estimate uses k(BF16), the low one k(Q4_0).
- LFM2.5-1.2B has no CPU run: k is interpolated by nominal size between Qwen3-0.6B and Qwen3-1.7B.

    python scripts/estimate_c4_cpu.py --pilot <runs_c4>/c4_pilot_qwen3_0p6b/<hash> [--runs /scratch/.../runs]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd
import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "results/m3/c4_cpu_estimate.json"
CONFIGS = ["BF16", "Q4_0", "R1", "Q8_0", "R2c", "QAD-KL", "QAD-KL+CE"]      # option C, per model
SOURCE = {"BF16": ("hold_ref", "bf16", None), "Q4_0": ("hold_h1", "q4_0", "none"), "R1": ("hold_c3", "q4_0", "r1"),
          "Q8_0": ("hold_c3", "q8_0", "r2"), "R2c": ("hold_c3", "r2c_tool", "r2"),
          "QAD-KL": ("hold_c3", "r3_qad_kl", "r3"), "QAD-KL+CE": ("hold_c3", "r3_qad_klce", "r3")}
SIZE_B = {"qwen3_0p6b": 0.6, "qwen3_1p7b": 1.7, "lfm2p5_1p2b": 1.2}
TASKS, REPS, NODES = 20, 10, 3                     # cost set, repetitions, cpuqs QoS cpu200 = 3 whole c-nodes


def _run_dir(runs: str, prefix: str, m: str) -> str:
    dirs = [d for d in glob.glob(os.path.join(runs, f"{prefix}_{m}", "*/"))
            if os.path.exists(os.path.join(d, "steps.parquet"))]
    return max(dirs, key=lambda d: len(glob.glob(os.path.join(d, "episodes", "*.json"))))


def _rates(steps: pd.DataFrame) -> tuple[float, float]:
    prefill_ms = steps.latency_ms - steps.decode_ms
    return (float((steps.prompt_tokens / (prefill_ms / 1000)).median()),
            float((steps.completion_tokens / (steps.decode_ms / 1000)).median()))


def speedup(pilot: str, c2: str) -> dict:
    s = pd.read_parquet(os.path.join(pilot, "c4_steps.parquet"))
    s = s[(s.backend == "cpu") & (s.config == "Q4_0")]
    s2 = pd.read_parquet(os.path.join(c2, "steps.parquet"))
    s2 = s2[s2.variant == "q4_0"]
    (p1, d1), (p4, d4) = _rates(s), _rates(s2)
    at_c2 = float((s.prompt_tokens / p4 + s.completion_tokens / d4).sum())
    measured = float((s.latency_ms / 1000).sum())
    blocks = []
    for f in glob.glob(os.path.join(pilot, "block_logs", "*.jsonl")) + glob.glob(os.path.join(pilot, "blocks.jsonl")):
        for line in open(f):
            if '"end"' in line:
                b = json.loads(line)
                if b["backend"] == "cpu" and b["label"] == "Q4_0":
                    blocks.append(b)
    ep = s.groupby("run_id").episode_wall_s.first()
    overhead = [b["end"] - b["start"] - float(ep.sum()) for b in blocks]
    return {"prefill_tok_s_28t": p1, "prefill_tok_s_4t": p4, "decode_tok_s_28t": d1, "decode_tok_s_4t": d4,
            "prefill_share_28t": float(((s.latency_ms - s.decode_ms).sum()) / s.latency_ms.sum()),
            "time_speedup": at_c2 / measured, "pilot_q4_0_steps": int(len(s)),
            "block_overhead_s": max(overhead) if overhead else 60.0}


def prompt_tokens(runs: str, m: str) -> dict:
    """Mean prompt tokens per episode on CUDA (C1/C3, all seeds) per option C configuration; R2c split by copy."""
    cols = ["run_id", "variant", "repair", "prompt_tokens", "probe_prompt_tokens", "served_by"]
    cache, out = {}, {}
    for c, (prefix, variant, repair) in SOURCE.items():
        if prefix not in cache:
            path = os.path.join(_run_dir(runs, prefix, m), "steps.parquet")
            have = set(pq.read_schema(path).names)
            cache[prefix] = pd.read_parquet(path, columns=[x for x in cols if x in have])
        s = cache[prefix]
        s = s[s.variant == variant] if repair is None else s[(s.variant == variant) & (s.repair == repair)]
        n = s.run_id.nunique()
        if c == "R2c":
            high = s.served_by == "q8_0"
            out[c] = {"low": float((s.probe_prompt_tokens.sum() + s[~high].prompt_tokens.sum()) / n),
                      "high": float(s[high].prompt_tokens.sum() / n), "share_high_steps": float(high.mean())}
        else:
            out[c] = float(s.prompt_tokens.sum() / n)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--runs", default="/scratch/cmpe295-bertin/runs")
    ap.add_argument("--out", default=os.path.join(REPO, OUT))
    a = ap.parse_args()

    c2 = {m: _run_dir(a.runs, "hold_cpu", m) for m in ("qwen3_0p6b", "qwen3_1p7b")}
    sp = speedup(a.pilot, c2["qwen3_0p6b"])
    tok = {m: prompt_tokens(a.runs, m) for m in SIZE_B}
    c2_s = {}
    k = {}                                         # 4-thread CPU seconds per CUDA prompt token, per model and format
    for m, d in c2.items():
        e = pd.read_parquet(os.path.join(d, "episodes.parquet"))
        c2_s[m] = {v: float(e[e.variant == v].wall_s.mean()) for v in ("bf16", "q4_0")}
        k[m] = {"bf16": c2_s[m]["bf16"] / tok[m]["BF16"], "q4_0": c2_s[m]["q4_0"] / tok[m]["Q4_0"]}
    w = (SIZE_B["lfm2p5_1p2b"] - SIZE_B["qwen3_0p6b"]) / (SIZE_B["qwen3_1p7b"] - SIZE_B["qwen3_0p6b"])
    k["lfm2p5_1p2b"] = {v: (1 - w) * k["qwen3_0p6b"][v] + w * k["qwen3_1p7b"][v] for v in ("bf16", "q4_0")}

    def episode_s(m: str, k_q8: str) -> dict:
        t, kq, kh = tok[m], k[m]["q4_0"], k[m][k_q8]
        return {"BF16": k[m]["bf16"] * t["BF16"], "Q4_0": kq * t["Q4_0"], "R1": kq * t["R1"],
                "Q8_0": kh * t["Q8_0"], "R2c": kq * t["R2c"]["low"] + kh * t["R2c"]["high"],
                "QAD-KL": kq * t["QAD-KL"], "QAD-KL+CE": kq * t["QAD-KL+CE"]}

    def node_hours(k_q8: str) -> tuple[dict, dict]:
        eps = {m: episode_s(m, k_q8) for m in SIZE_B}
        jobs = {m: (sum(eps[m].values()) * TASKS * REPS / sp["time_speedup"]
                    + len(CONFIGS) * REPS * sp["block_overhead_s"]) / 3600 for m in SIZE_B}
        return eps, jobs

    def wall(job_hours: list[float]) -> float:     # submission order; a job starts when a node frees
        free = [0.0] * NODES
        for h in job_hours:
            i = free.index(min(free))
            free[i] += h
        return max(free)

    def walls(jobs: dict) -> dict:
        half = jobs["qwen3_1p7b"] / 2
        return {"split_1p7b": wall([half, half, jobs["lfm2p5_1p2b"], jobs["qwen3_0p6b"]]),
                "unsplit": wall([jobs["qwen3_1p7b"], jobs["lfm2p5_1p2b"], jobs["qwen3_0p6b"]])}

    runs = {}
    for name, k_q8 in (("high", "bf16"), ("low", "q4_0")):
        eps, jobs = node_hours(k_q8)
        runs[name] = {"q8_0_cost_as": k_q8, "episode_s_4_threads": eps,
                      "node_hours": {**jobs, "total": sum(jobs.values())}, "wall_hours": walls(jobs)}
    out = {
        "what": "C4 CPU arm (option C) estimate: node-hours per model and wall time on 3 whole c-nodes",
        "inputs": {"c2_cpu_4_threads": c2, "pilot": a.pilot, "pilot_rows_read": "backend=cpu, config=Q4_0 only",
                   "prompt_tokens_from": {c: v[0] for c, v in SOURCE.items()}},
        "assumptions": {"lfm2p5_1p2b": f"k interpolated by nominal size (w={w:.2f})", "nodes": NODES, "tasks": TASKS,
                        "reps": REPS, "order_split": ["qwen3_1p7b reps 1-5", "qwen3_1p7b reps 6-10", "lfm2p5_1p2b",
                                                      "qwen3_0p6b"]},
        "speed": sp,
        "c2_episode_s_4_threads": c2_s,
        "k_s_per_prompt_token_4_threads": k,
        "cuda_prompt_tokens_per_episode": tok,
        "estimate": runs,
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"speedup {sp['time_speedup']:.2f}x (prefill {sp['prefill_tok_s_28t'] / sp['prefill_tok_s_4t']:.2f}x, "
          f"decode {sp['decode_tok_s_28t'] / sp['decode_tok_s_4t']:.2f}x), block overhead {sp['block_overhead_s']:.0f} s")
    for name, r in runs.items():
        print(f"{name}: node-hours " + ", ".join(f"{m} {v:.0f}" for m, v in r["node_hours"].items())
              + f"; wall split {r['wall_hours']['split_1p7b']:.0f} h, unsplit {r['wall_hours']['unsplit']:.0f} h")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
