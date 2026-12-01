#!/usr/bin/env python3
"""Node-hour and wall-time estimate for the CPU arm of C4, scope option C (docs/m3_c4_plan.md §5), from the pilot.

Inputs (read-only):
- the C2 CPU holdout runs at 4 threads (hold_cpu_qwen3_0p6b, hold_cpu_qwen3_1p7b): mean episode wall time per variant;
- the C1 CUDA holdout reference runs (hold_ref_<model>, BF16, seed 0): prompt tokens per episode, to scale
  LFM2.5-1.2B, which has no CPU run;
- the pilot (c4_pilot_qwen3_0p6b): Q4_0 steps only, for the whole-node speedup and the per-block overhead.

Only Q4_0 is read from the pilot: the speedup is the time C2's 4-thread median rates would take on the pilot's Q4_0
steps, divided by the measured time. No repair configuration is read.

Assumptions (written into the output):
- R1, QAD-KL and QAD-KL+CE cost what Q4_0 costs (same Q4_0 weights);
- Q8_0 and R2c cost what BF16 costs (the upper bound reported first: BF16 is the slowest format measured on CPU);
  the lower bound has them cost what Q4_0 costs;
- LFM2.5-1.2B: seconds per prompt token (C2 time / C1 BF16 tokens) interpolated between Qwen3-0.6B and Qwen3-1.7B by
  nominal size, times its own C1 BF16 prompt tokens per episode, for both formats.

    python scripts/estimate_c4_cpu.py --pilot <runs_c4>/c4_pilot_qwen3_0p6b/<hash> [--runs /scratch/.../runs]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "results/m3/c4_cpu_estimate.json"
CONFIGS = ["BF16", "Q4_0", "R1", "Q8_0", "R2c", "QAD-KL", "QAD-KL+CE"]      # option C, per model
COST_AS = {"BF16": "bf16", "Q4_0": "q4_0", "R1": "q4_0", "QAD-KL": "q4_0", "QAD-KL+CE": "q4_0",
           "Q8_0": "bf16", "R2c": "bf16"}
COST_AS_LOW = {**COST_AS, "Q8_0": "q4_0", "R2c": "q4_0"}
SIZE_B = {"qwen3_0p6b": 0.6, "qwen3_1p7b": 1.7, "lfm2p5_1p2b": 1.2}
TASKS, REPS, NODES = 20, 10, 3                     # cost set, repetitions, cpuqs QoS cpu200 = 3 whole c-nodes


def _largest(pattern: str) -> str:
    return max(glob.glob(pattern), key=lambda d: len(glob.glob(os.path.join(d, "episodes", "*.json"))))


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--runs", default="/scratch/cmpe295-bertin/runs")
    ap.add_argument("--out", default=os.path.join(REPO, OUT))
    a = ap.parse_args()

    c2 = {m: _largest(os.path.join(a.runs, f"hold_cpu_{m}", "*/")) for m in ("qwen3_0p6b", "qwen3_1p7b")}
    sp = speedup(a.pilot, c2["qwen3_0p6b"])
    ep4 = {}                                                     # 4-thread mean episode seconds per model and variant
    for m, d in c2.items():
        e = pd.read_parquet(os.path.join(d, "episodes.parquet"))
        ep4[m] = {v: float(e[e.variant == v].wall_s.mean()) for v in ("bf16", "q4_0")}
    tok = {}                                                     # C1 BF16 prompt tokens per episode, same holdout
    for m in SIZE_B:
        st = pd.read_parquet(os.path.join(_largest(os.path.join(a.runs, f"hold_ref_{m}", "*/")), "steps.parquet"),
                             columns=["run_id", "seed", "prompt_tokens"])
        tok[m] = float(st[st.seed == 0].groupby("run_id").prompt_tokens.sum().mean())
    w = (SIZE_B["lfm2p5_1p2b"] - SIZE_B["qwen3_0p6b"]) / (SIZE_B["qwen3_1p7b"] - SIZE_B["qwen3_0p6b"])
    ep4["lfm2p5_1p2b"] = {}
    for v in ("bf16", "q4_0"):
        per_tok = {m: ep4[m][v] / tok[m] for m in c2}
        ep4["lfm2p5_1p2b"][v] = ((1 - w) * per_tok["qwen3_0p6b"] + w * per_tok["qwen3_1p7b"]) * tok["lfm2p5_1p2b"]

    blocks_per_job = len(CONFIGS) * REPS

    def node_hours(cost_as: dict) -> dict:
        jobs = {}
        for m in SIZE_B:
            episodes_s = sum(ep4[m][cost_as[c]] for c in CONFIGS) * TASKS * REPS / sp["time_speedup"]
            jobs[m] = (episodes_s + blocks_per_job * sp["block_overhead_s"]) / 3600
        return jobs

    def wall(job_hours: list[float]) -> float:               # submission order; a job starts when a node frees
        free = [0.0] * NODES
        for h in job_hours:
            i = free.index(min(free))
            free[i] += h
        return max(free)

    def walls(jobs: dict) -> dict:
        half = jobs["qwen3_1p7b"] / 2
        return {"split_1p7b": wall([half, half, jobs["lfm2p5_1p2b"], jobs["qwen3_0p6b"]]),
                "unsplit": wall([jobs["qwen3_1p7b"], jobs["lfm2p5_1p2b"], jobs["qwen3_0p6b"]])}

    jobs, low = node_hours(COST_AS), node_hours(COST_AS_LOW)
    out = {
        "what": "C4 CPU arm (option C) estimate: node-hours per model and wall time on 3 whole c-nodes",
        "inputs": {"c2_cpu_4_threads": c2, "pilot": a.pilot, "pilot_rows_read": "backend=cpu, config=Q4_0 only"},
        "assumptions": {"cost_as": COST_AS, "cost_as_lower_bound": COST_AS_LOW, "lfm2p5_1p2b": f"s per prompt token interpolated by size (w={w:.2f}) x "
                        "its C1 prompt tokens per episode", "nodes": NODES, "tasks": TASKS, "reps": REPS},
        "speed": sp,
        "episode_s_4_threads": ep4,
        "c1_bf16_seed0_prompt_tokens_per_episode": tok,
        "node_hours": {**jobs, "total": sum(jobs.values())},
        "wall_hours": {**walls(jobs),
                       "order_split": ["qwen3_1p7b reps 1-5", "qwen3_1p7b reps 6-10", "lfm2p5_1p2b", "qwen3_0p6b"]},
        "lower_bound": {"node_hours": {**low, "total": sum(low.values())}, "wall_hours": walls(low)},
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    nh, wh = out["node_hours"], out["wall_hours"]
    print(f"speedup {sp['time_speedup']:.2f}x (prefill {sp['prefill_tok_s_28t'] / sp['prefill_tok_s_4t']:.2f}x, "
          f"decode {sp['decode_tok_s_28t'] / sp['decode_tok_s_4t']:.2f}x), block overhead {sp['block_overhead_s']:.0f} s")
    print("node-hours " + ", ".join(f"{k} {v:.0f}" for k, v in nh.items()))
    lb = out["lower_bound"]
    print(f"wall hours: split {wh['split_1p7b']:.0f}, unsplit {wh['unsplit']:.0f}; lower bound: "
          f"{lb['node_hours']['total']:.0f} node-hours, split {lb['wall_hours']['split_1p7b']:.0f} h  -> {a.out}")


if __name__ == "__main__":
    main()
