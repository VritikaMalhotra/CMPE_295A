#!/usr/bin/env python3
"""Write the C4 experiment files (docs/m3_c4_plan.md §2, §5) from the confirmatory C1–C3 files, so every C4
configuration uses the same model files, server settings and greedy decoding as its registered greedy pass.

    configs/experiment/c4_cuda_<model>.yaml   all 6 models: BF16 + Q4_0, Q4_K_M, IQ4_XS; core models also the 9 repairs
    configs/experiment/c4_cpu_<model>.yaml    3 core models, option C: BF16, Q4_0, R1, Q8_0, R2c, QAD-KL, QAD-KL+CE
    configs/experiment/c4_pilot_qwen3_0p6b.yaml  plan §7 pilot: Q4_0 and R1 on both backends, 1 repetition, on 20
                                                 development tasks (results/m3/c4_pilot_tasks_dev.json), not the cost set

    python scripts/make_c4_configs.py           # write the files
    python scripts/make_c4_configs.py --check   # regenerate and compare with the committed files
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(REPO, "configs", "experiment")
SLUGS = ["qwen3_0p6b", "qwen3_1p7b", "lfm2p5_1p2b", "qwen3_4b", "smollm3_3b", "lfm2p5_2p6b"]
CORE = SLUGS[:3]
# CPU arm, Qwen3-1.7B (about 150 node-hours, the longest job): repetitions on two identical c-nodes (user, 2026-11-30)
SPLIT = {"qwen3_1p7b": [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]}
GREEDY = {"temperature": 0.0, "top_k": 1}
FORMATS = ["bf16", "q4_0", "q4_k_m", "iq4_xs"]
R2C = {"route": {"policy": "tool_call", "high": "q8_0"}}
CUDA_REPAIRS = [("r1", "q4_0", "free", None), ("r2", "q5_0", "none", None), ("r2", "q6_k", "none", None),
                ("r2", "q8_0", "none", None), ("r2", "r2b", "none", None), ("r2", "r2c_tool", "none", R2C),
                ("r3", "r3_qad_kl", "none", None), ("r3", "r3_qad_klce", "none", None), ("r3", "r3_ctrl", "none", None)]
CPU_FORMATS = ["bf16", "q4_0"]
CPU_REPAIRS = [r for r in CUDA_REPAIRS if r[1] in ("q4_0", "q8_0", "r2c_tool", "r3_qad_kl", "r3_qad_klce")]
COST_SET = "results/m3/c4_cost_set.json"
PILOT_TASKS = "results/m3/c4_pilot_tasks_dev.json"


def flow(x) -> str:
    """Compact YAML flow style, as the hand-written experiment files use."""
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k}: {flow(v)}" for k, v in x.items()) + "}"
    if isinstance(x, list):
        return "[" + ", ".join(flow(v) for v in x) + "]"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, str):
        return json.dumps(x) if any(c in x for c in ":#{}[],") else x
    return str(x)


def source(slug: str) -> dict:
    """Model name, files and harness settings from the registered C1 (ref, h1) and C3 files."""
    out = {"files": {}, "sha256": {}}
    for kind in ("hold_ref", "hold_h1", "hold_c3"):
        p = os.path.join(EXP, f"{kind}_{slug}.yaml")
        if not os.path.exists(p):
            continue
        c = OmegaConf.to_container(OmegaConf.load(p), resolve=True)
        e = c["experiment"]
        (name, m), = c["models"].items()
        for k in ("model", "thinking", "max_steps_per_turn", "decoding", "server"):
            if k in out and out[k] != e[k]:
                raise ValueError(f"{slug}: {k} differs between the registered files")
            out[k] = e[k]
        out["hf_repo"] = m["hf_repo"]
        out["files"].update(m["files"])
        out["sha256"].update(m.get("sha256") or {})
    return out


def render(name: str, slug: str, backend: str, formats: list[str], repairs: list, tasks_file: str, reps: int,
           confirmatory: bool, header: list[str], src: dict, backends: tuple[str, ...] | None = None,
           rep_groups: list | None = None) -> str:
    backends = backends or (backend,)
    used = set(formats) | {r[1] for r in repairs} | ({"q8_0"} if any(r[3] for r in repairs) else set())
    files = {k: v for k, v in src["files"].items() if k in used}
    lines = ["# @package _global_", *[f"# {h}" for h in header],
             "# Written by scripts/make_c4_configs.py from the registered hold_ref/hold_h1/hold_c3 files; edit that script.",
             "experiment:", f"  name: {name}", f"  model: {src['model']}", "  benchmark: bfcl_multi_turn_base",
             f"  task_ids_file: {tasks_file}", "  n_tasks: 20", f"  thinking: {flow(src['thinking'])}",
             f"  max_steps_per_turn: {src['max_steps_per_turn']}", "  baselines:" if formats else "  baselines: []"]
    lines += [f"    - {flow({'variant': f, 'backend': be, 'decoding': GREEDY, 'seeds': [0]})}"
              for be in backends for f in formats]
    lines += ["  baseline_seeds: [0]", "  repairs:" if repairs else "  repairs: []"]
    for be in backends:
        for rep, var, con, server in repairs:
            d = {"repair": rep, "variant": var, "backend": be, "constraint": con}
            if server:
                d["server"] = server
            d.update({"decoding": GREEDY, "seeds": [0]})
            lines.append(f"    - {flow(d)}")
    lines += ["  repair_seeds: [0]", f"  decoding: {flow(src['decoding'])}", f"  server: {flow(src['server'])}",
              "  extra_benchmarks:", "    - {name: bfcl_multi_turn_miss_func}", "    - {name: bfcl_multi_turn_miss_param}",
              "c4:",
              f"  confirmatory: {flow(confirmatory)}",
              "  registered: null        # confirmatory runs refuse to start until this holds the OSF update's filing date"
              if confirmatory else "  registered: null        # not confirmatory: never registered, never pooled with C4",
              f"  reps: {reps}", "  only_reps: null",
              f"  rep_groups: {flow(rep_groups)}   # one job per group, on identical nodes" if rep_groups
              else "  rep_groups: null        # one job runs every repetition", "  order_seed: 295", "  idle_s: 30", "  warmup_tokens: 16",
              "  gres_gpu: gpu:a100:4     # all GPUs of the node, one used (no exclusive nodes on gpuqs: 56-CPU cap)",
              "  cpus_cuda: 56",
              "  cpu_threads: 28          # all physical cores of a cpuqs c-node (2 x 14), fixed so outputs match across nodes",
              "  exclude: cs002          # docs/cluster.md: CUDA context fails on cs002",
              '  time_cuda: "1-00:00:00"', '  time_cpu: "5-00:00:00"', "  collect: false",
              "slurm:", "  max_requeue: 5",
              "models:", f"  {src['model']}:", f"    hf_repo: {src['hf_repo']}", f"    files: {flow(files)}"]
    sha = {k: v for k, v in src["sha256"].items() if k in used}
    if sha:
        lines.append(f"    sha256: {flow(sha)}")
    return "\n".join(lines) + "\n"


def build() -> dict[str, str]:
    out = {}
    for slug in SLUGS:
        src = source(slug)
        core = slug in CORE
        n = len(FORMATS) + (len(CUDA_REPAIRS) if core else 0)
        out[f"c4_cuda_{slug}.yaml"] = render(
            f"c4_cuda_{slug}", slug, "cuda", FORMATS, CUDA_REPAIRS if core else [], COST_SET, 10, True,
            ["Confirmatory C4 (H4/RQ4), CUDA, docs/m3_c4_plan.md. Do not run before the OSF update with the RQ4 claims.",
             f"{n} configurations x 20 cost-set tasks x 10 repetitions, greedy, one exclusive A100 node."], src)
        if core:
            out[f"c4_cpu_{slug}.yaml"] = render(
                f"c4_cpu_{slug}", slug, "cpu", CPU_FORMATS, CPU_REPAIRS, COST_SET, 10, True,
                ["Confirmatory C4 (H4/RQ4), CPU, scope option C (plan §5; a deviation filed with the RQ4 claims).",
                 "7 configurations x 20 cost-set tasks x 10 repetitions, greedy, one exclusive cpuqs node"
                 + (" per repetition group." if slug in SPLIT else ".")], src,
                rep_groups=SPLIT.get(slug))
    src = source("qwen3_0p6b")
    out["c4_pilot_qwen3_0p6b.yaml"] = render(
        "c4_pilot_qwen3_0p6b", "qwen3_0p6b", "cuda", ["q4_0"], [CUDA_REPAIRS[0]], PILOT_TASKS, 1, False,
        ["C4 pilot (plan §7): Q4_0 and R1 on CUDA and CPU, 1 repetition, 20 DEVELOPMENT tasks (not the cost set,",
         "not the holdout). Checks every metric and measures the CPU speed for the scope decision. Not confirmatory.",
         "Run each backend as its own job: backend=cuda or backend=cpu."], src, backends=("cuda", "cpu"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bad = 0
    for fn, text in build().items():
        p = os.path.join(EXP, fn)
        if a.check:
            same = os.path.exists(p) and open(p).read() == text
            bad += not same
            print(f"{fn}: {'matches' if same else 'DIFFERS'}")
        else:
            open(p, "w").write(text)
            print(f"wrote {fn}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
