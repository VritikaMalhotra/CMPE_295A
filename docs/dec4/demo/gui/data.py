"""What the demo GUI's result screens show, read from the same committed files as docs/dec4/demo/demo.py.

Nothing is typed in: every number comes from results/, configs/, docs/ or the recorded copies of cluster files in
docs/dec4/demo/recorded/. `build()` returns one JSON-ready dict per screen; `registry()` expands the experiment and
recomputes its hash when the screen asks (a fraction of a second). Needs python3 with PyYAML; `registry()` also
imports testbed.registry, which needs nothing beyond that.
"""
from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(DEMO, "..", "..", ".."))
REC = os.path.join(DEMO, "recorded")
R = lambda *p: os.path.join(ROOT, *p)
load = lambda *p: json.load(open(R(*p)))

MODELS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "smollm3-3b", "lfm2.5-1.2b", "lfm2.5-2.6b"]
MODEL_NAMES = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B",
               "smollm3-3b": "SmolLM3-3B", "lfm2.5-1.2b": "LFM2.5-1.2B", "lfm2.5-2.6b": "LFM2.5-2.6B"}
KL_FILES = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B",
            "smollm3-3b": "SmolLM3-3B", "lfm2.5-1.2b": "LFM2.5-1.2B-Instruct", "lfm2.5-2.6b": "LFM2.5-2.6B"}
DEMO_MODEL = "qwen3-0.6b"
DEMO_EXPERIMENT = "hold_h1_qwen3_0p6b"
DEMO_DOMAIN = "bfcl_multi_turn_base"


def _scalars(d: dict) -> dict:
    return {k: v for k, v in d.items() if not isinstance(v, (dict, list))}


# ---------------------------------------------------------------- config and registry (shot 2)
def config() -> dict:
    import yaml
    path = f"configs/experiment/{DEMO_EXPERIMENT}.yaml"
    exp = yaml.safe_load(open(R(path)))["experiment"]
    ran = [r for r in load("results/m3/h1_holdout.json")["runs"] if r["experiment"] == DEMO_EXPERIMENT]
    return {"path": path, "fields": {k: exp[k] for k in ("name", "model", "benchmark", "task_ids_file",
                                                          "baseline_seeds", "decoding")},
            "formats": sorted({b["variant"] for b in exp["baselines"]}), "backend": exp["baselines"][0]["backend"],
            "extra_benchmarks": [e["name"] for e in exp.get("extra_benchmarks", [])],
            "ran": [{"dir": r["dir"], "episodes": r["episodes"], "steps": r["steps"]} for r in ran]}


def registry() -> dict:
    import yaml
    sys.path.insert(0, ROOT)
    from testbed import registry as reg
    exp = yaml.safe_load(open(R(f"configs/experiment/{DEMO_EXPERIMENT}.yaml")))["experiment"]
    specs = reg.expand_all(exp, load(exp["task_ids_file"])["categories"])
    h = reg.experiment_hash(specs)
    filed = [ln.strip() for ln in open(R("docs/preregistration_osf.md")) if h in ln]
    by = {}
    for s in specs:
        by[s.benchmark] = by.get(s.benchmark, 0) + 1
    return {"n": len(specs), "hash": h, "filed": bool(filed), "filed_lines": filed[:2],
            "by_benchmark": by, "first": [{"run_id": s.run_id, "task_id": s.task_id, "seed": s.seed,
                                           "variant": s.variant, "backend": s.backend} for s in specs[:6]]}


# ---------------------------------------------------------------- cluster runs (shot 3)
def cluster() -> dict:
    slug = DEMO_EXPERIMENT.split("_", 2)[2]
    raw = open(os.path.join(REC, f"holdout_submissions_{slug}.txt")).read().splitlines()
    subs = []
    for ln in raw:
        if not ln.strip() or ln.startswith("#"):
            continue
        ts, exp, h, *rest = ln.split(" ", 3) + [""]
        if not exp.endswith(slug):
            continue
        f = dict(x.split("=", 1) for x in rest[0].split(" (", 1)[0].split() if "=" in x)
        dep = f.get("dep", "none")
        subs.append({"time": ts[:19], "experiment": exp, "hash": h,
                     "job": f"array {f['array']}" if "array" in f else f"report {f.get('report', '-')}",
                     "after": 0 if dep == "none" else len(dep.split(":")),
                     "note": rest[0].split(" (", 1)[1].rstrip(")") if " (" in rest[0] else ""})
    return {"s10": _scalars(load("results/m2/s10_check_rerun.json")),
            "s7": _scalars(load("results/m2/s7_compare.json")), "submissions": subs}


# ---------------------------------------------------------------- the cluster's runs of the worked example (shot 5)
def record() -> dict:
    we = load(f"results/m3/worked_examples_{DEMO_MODEL}.json")
    ex = we["domains"][DEMO_DOMAIN]
    sides = {}
    for key, side in (("bf16", "ref"), ("q4_0", "cell")):
        run = ex["ref_run"] if side == "ref" else ex["cell_run"]
        steps = [json.loads(ln) for ln in open(os.path.join(REC, f"{run}.jsonl")) if ln.strip()]
        sides[key] = {"label": we["ref_label"] if side == "ref" else we["cell_label"], "run_id": run,
                      "dir": (we["ref_dir"] if side == "ref" else we["cell_dir"]),
                      "valid": ex[side]["valid"], "error_type": ex[side].get("error_type", ""),
                      "n_steps": ex[side]["n_steps"],
                      "steps": [{k: s.get(k) for k in ("turn", "step", "failure_class", "raw_text", "decoded_calls",
                                                       "execution_results", "prompt_tokens", "completion_tokens",
                                                       "latency_ms", "ttft_ms", "decode_ms", "prompt_sha256",
                                                       "prompt_tokens_sha256", "variant", "backend",
                                                       "is_last_step_of_turn", "stop_reason")} for s in steps]}
    return {"task": ex["task"], "model": DEMO_MODEL, "sides": sides,
            "task_info": json.load(open(os.path.join(REC, "task_multi_turn_base_122.json")))}


# ---------------------------------------------------------------- failure classes (shot 6)
def classes() -> dict:
    text = open(R("docs/codebook_v0.md")).read()
    rows = []
    for ln in text.splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|\s*`(\w+)`\s*\|\s*(yes|no)\s*\|\s*(.+)\s*\|[^|]*\|\s*$", ln)  # rule may hold a `|`
        if m:
            n, c, f, rule = m.groups()
            rows.append({"n": int(n), "class": c, "failure": f == "yes", "rule": re.sub(r"`", "", rule)})
    added = []
    for c, what, dec, status in re.findall(r"^### `(\w+)`: (.+)\n\*\*Status: in v0 \(decision (\w+), ([^)]*)\)",
                                            text, re.M):
        added.append({"class": c, "failure": True, "rule": re.sub(r"`", "", what), "decision": dec,
                      "status": status.split("; ")[-1]})
    counts = {}
    for key, s in record()["sides"].items():
        c = {}
        for st in s["steps"]:
            c[st["failure_class"]] = c.get(st["failure_class"], 0) + 1
        counts[key] = c
    return {"rows": rows, "added": added, "worked_example_counts": counts}


# ---------------------------------------------------------------- damage map (shot 7)
def damage() -> dict:
    d = load("results/m3/damage_map_v1.json")
    cells = ["Q4_0-pure", "Q4_K_M", "IQ4_XS"]
    out = []
    for m in MODELS:
        dm = d["models"][m]
        row = {"model": m, "name": MODEL_NAMES[m], "cells": {}, "success": {}}
        for c in cells:
            x = dm["cells"].get(c, {}).get("any_failure")
            if x:
                row["cells"][c] = {"ratio": x["ratio"], "ci": x["ratio_ci95"], "rate_ref": x["rate_ref_per100"],
                                   "rate_4bit": x["rate_4bit_per100"], "pairs": dm["cells"][c].get("pairs"),
                                   "tasks": dm["cells"][c].get("tasks"),
                                   "shifts": dm["cells"][c].get("ci_excludes_1", [])}
        for k, v in dm.get("success", {}).items():
            if "all" in v:
                row["success"][k] = {"mean": v["all"]["mean"], "sd": v["all"]["sd"], "n": v["all"]["n"]}
        out.append(row)
    return {"what": d["what"], "formats": cells, "rows": out}


# ---------------------------------------------------------------- formats and repairs (shot 8)
def kl() -> dict:
    cols = ["Q8_0", "Q4_K_M", "IQ4_XS", "Q4_0-pure", "R2b-LS5.5", "R3-QAD-KL-Q4_0-pure", "R3-QAD-KLCE-Q4_0-pure"]
    names = ["Q8_0", "Q4_K_M", "IQ4_XS", "Q4_0", "R2b", "R3 KL", "R3 KL+CE"]
    table = []
    for m in MODELS:
        p = f"results/m3/kl_cuda_{KL_FILES[m]}.json"
        if not os.path.exists(R(p)):
            continue
        v = load(p)["variants"]
        table.append({"model": KL_FILES[m], "values": [v[c]["kld_mean"] if c in v else None for c in cols]})
    r2b = []
    for f in sorted(x for x in os.listdir(R("results/m3")) if x.startswith("r2b_check_")):
        d = load("results/m3", f)
        r2b.append({"model": f[10:-5], "bpw": d["bpw_file"], "target": d["target"], "ok": d["within_0.1"]})
    r3 = []
    for f in sorted(x for x in os.listdir(R("results/m3")) if x.startswith("r3_export_")):
        d = load("results/m3", f)
        r3.append({"export": f[10:-5], "match": d["count_match"]})
    return {"columns": names, "table": table, "r2b": r2b, "r3": r3}


# ---------------------------------------------------------------- registered tests (shot 9)
def tests() -> dict:
    h1, rq2, rq3 = (load(f"results/m3/{n}_holdout.json") for n in ("h1", "rq2", "rq3"))
    return {"h1_label": h1["label"],
            "h1": [{"family": k, "supported": f["n_supported"], "m": f["m"]} for k, f in h1["families"].items()],
            "rq2_label": rq2["label"],
            "rq2": [{k: c[k] for k in ("id", "treatment", "comparison", "outcome", "kind", "p_holm", "verdict")}
                    for c in rq2["contrasts"]],
            "rq3_label": rq3["label"],
            "rq3": [{k: t.get(k) for k in ("repair", "D", "D_ci95", "p_holm", "verdict", "share_failure",
                                            "share_failure_ci95", "share_success", "share_success_ci95")}
                    for t in rq3["tests"]]}


# ---------------------------------------------------------------- C4 cost pipeline (shot 9b)
def cost() -> dict:
    """Counts, coverage, pooled or Q4_0-only timing and the CPU estimate, as shot 9b prints them; never a
    configuration-vs-configuration comparison (a confirmatory RQ4 claim, filed on OSF first)."""
    import yaml
    cfg = yaml.safe_load(open(R("configs/experiment/c4_pilot_qwen3_0p6b.yaml")))
    exp, c4 = cfg["experiment"], cfg["c4"]
    p, e = load("results/m3/c4_pilot_summary.json"), load("results/m3/c4_cpu_estimate.json")
    ids = lambda f: {(c, t) for c, v in load(f)["categories"].items() for t in v}
    pilot = ids(exp["task_ids_file"])
    b, idle, cov, s, A, est = p["blocks"], p["blocks"]["idle_power_w"], p["coverage"], e["speed"], e["assumptions"], \
        e["estimate"]
    t4 = re.search(r"(\d+)_threads", next(k for k in e["inputs"] if "threads" in k)).group(1)
    return {
        "pilot": {"name": exp["name"], "model": exp["model"],
                  "configurations": len({x["variant"] for x in exp["baselines"]} | {r["repair"] for r in exp["repairs"]}),
                  "backends": sorted({x["backend"] for x in exp["baselines"] + exp["repairs"]}), "reps": c4["reps"],
                  "tasks": len(pilot), "in_holdout": len(pilot & ids("results/m3/holdout_tasks_bfcl.json")),
                  "in_cost_set": len(pilot & ids("results/m3/c4_cost_set.json"))},
        "blocks": {"ended": b["ended"], "complete": b["complete"], "shared_node": b["shared_node"],
                   "warmups": len(b["warmup_ms"]), "idle_s": c4["idle_s"], "idle_blocks": len(idle),
                   "idle_mean_w": sum(idle) / len(idle)},
        "episode_wall": p["episode_wall_s"], "cpu_over_cuda": p["cpu_over_cuda_median_episode_wall"],
        "coverage": {k: cov[k] for k in ("decode_ms", "latency_ms", "completion_tokens_gt0", "energy_j_cuda")},
        "r2c_coverage": cov["extra_tokens_r2c"],
        "memory_blocks": [sum(bool(x) for x in cov["resident_memory"].values()), len(cov["resident_memory"])],
        "speed": {"steps": s["pilot_q4_0_steps"], "threads": c4["cpu_threads"], "threads_c2": int(t4),
                  "prefill": [s["prefill_tok_s_4t"], s["prefill_tok_s_28t"]],
                  "decode": [s["decode_tok_s_4t"], s["decode_tok_s_28t"]], "speedup": s["time_speedup"],
                  "prefill_share": s["prefill_share_28t"], "block_overhead_s": s["block_overhead_s"]},
        "estimate": {"tasks": A["tasks"], "reps": A["reps"], "nodes": A["nodes"],
                     "what": e["what"].split("(")[1].split(")")[0],
                     "node_hours": [{"model": m, "low": est["low"]["node_hours"][m], "high": est["high"]["node_hours"][m]}
                                    for m in est["low"]["node_hours"]],
                     "low_as": est["low"]["q8_0_cost_as"], "high_as": est["high"]["q8_0_cost_as"],
                     "lfm_note": A["lfm2p5_1p2b"].split("k ", 1)[-1],
                     "wall": [{"what": w, "low": est["low"]["wall_hours"][k], "high": est["high"]["wall_hours"][k]}
                              for k, w in (("split_1p7b", "Qwen3-1.7B split over two nodes"),
                                           ("unsplit", "one job per model"))]}}


def build() -> dict:
    out = {}
    for name, fn in (("config", config), ("cluster", cluster), ("record", record), ("classes", classes),
                     ("damage", damage), ("kl", kl), ("tests", tests), ("cost", cost)):
        try:
            out[name] = fn()
        except Exception as e:          # one screen's file missing must not take the others down
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


if __name__ == "__main__":
    d = build()
    print(json.dumps({k: (v.get("error") or "ok") for k, v in d.items()}, indent=1))
    print(json.dumps(registry())[:400])
