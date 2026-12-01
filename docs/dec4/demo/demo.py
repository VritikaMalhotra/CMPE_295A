#!/usr/bin/env python3
"""Dec 4 demo: print what each shot of docs/dec4/demo_storyboard.md puts on screen.

Every number comes from a committed file or is read live from a run directory on the cluster; nothing is typed
in. Run from the repository root:

    python3 docs/dec4/demo/demo.py 2          # one shot
    python3 docs/dec4/demo/demo.py all        # shots 2-9b in order, offline (no ssh)
    python3 docs/dec4/demo/demo.py 5 --live   # shots 3-5 read the cluster over `ssh hpc` instead (needs the VPN)

Offline, shots 3-5 read docs/dec4/demo/recorded/: the two step logs of the worked example's episode and the
submission-log lines for Qwen3-0.6B, copied read-only from the cluster on 2026-11-30. The live run of the same
episode on this laptop is docs/dec4/demo/live_episode.py (shot 4 in the talk track). Shots 1 and 10 are frames.
Shot 9b (C4 cost-run pilot) shows pooled or Q4_0-only timing, metric coverage and the CPU estimate, never a
repair-vs-Q4_0 comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
R = lambda *p: os.path.join(ROOT, *p)
REC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recorded")   # read-only copies from the cluster
SUBMISSIONS = "/scratch/cmpe295-bertin/runs/holdout_submissions.txt"
load = lambda *p: json.load(open(R(*p)))

MODELS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "smollm3-3b", "lfm2.5-1.2b", "lfm2.5-2.6b"]
KL_FILES = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B",
            "smollm3-3b": "SmolLM3-3B", "lfm2.5-1.2b": "LFM2.5-1.2B-Instruct", "lfm2.5-2.6b": "LFM2.5-2.6B"}
DEMO_MODEL = "qwen3-0.6b"
DEMO_EXPERIMENT = "hold_h1_qwen3_0p6b"
DEMO_DOMAIN = "bfcl_multi_turn_base"   # the worked example used in shots 4 and 5


def head(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def short(s, n=110) -> str:
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def ssh(cmd: str) -> str:
    return subprocess.run(["ssh", "-o", "ConnectTimeout=15", "hpc", cmd], capture_output=True, text=True,
                          timeout=120).stdout


# ---------------------------------------------------------------- shot 2: config -> registry -> hash
def shot2(a) -> None:
    import yaml
    from testbed import registry
    path = f"configs/experiment/{DEMO_EXPERIMENT}.yaml"
    head(f"Shot 2 · one config file describes the run: {path}")
    cfg = yaml.safe_load(open(R(path)))
    exp = cfg["experiment"]
    for k in ("name", "model", "benchmark", "task_ids_file", "baseline_seeds", "decoding"):
        print(f"  {k:15s} {exp[k]}")
    print(f"  {'formats':15s} {sorted({b['variant'] for b in exp['baselines']})} on {exp['baselines'][0]['backend']}")
    print(f"  {'+ benchmarks':15s} {[e['name'] for e in exp.get('extra_benchmarks', [])]}")
    tasks = load(exp["task_ids_file"])
    specs = registry.expand_all(exp, tasks["categories"])
    h = registry.experiment_hash(specs)
    print(f"\n  registry: {len(specs):,} run specs, each with a stable run_id; first three:")
    for s in specs[:3]:
        print(f"    {s.run_id}  {s.task_id:28s} seed {s.seed}  {s.variant}/{s.backend}")
    print(f"\n  experiment hash (recomputed now): {h}")
    filed = [ln.strip() for ln in open(R("docs/preregistration_osf.md")) if h in ln]
    print(f"  in the filed pre-registration (§7): {'yes' if filed else 'NO'}")
    for ln in filed[:2]:
        print("    " + short(ln, 96))
    ran = [r for r in load("results/m3/h1_holdout.json")["runs"] if r["experiment"] == DEMO_EXPERIMENT]
    for r in ran:
        print(f"  ran as {r['dir']}  ({r['episodes']:,} episodes, {r['steps']:,} steps)")


# ---------------------------------------------------------------- shot 3: Slurm, requeue, shares
def shot3(a) -> None:
    head("Shot 3 · runs on the CoE HPC as Slurm arrays; restartable after a walltime cut")
    s10 = load("results/m2/s10_check_rerun.json")
    keep = {k: v for k, v in s10.items() if not isinstance(v, (dict, list))}
    print("  S10 walltime-requeue check (results/m2/s10_check_rerun.json):")
    for k, v in list(keep.items())[:12]:
        print(f"    {k:28s} {short(v, 70)}")
    s7 = load("results/m2/s7_compare.json")
    print("  S7 training resume check (results/m2/s7_compare.json):")
    for k, v in list({k: v for k, v in s7.items() if not isinstance(v, (dict, list))}.items())[:8]:
        print(f"    {k:28s} {short(v, 70)}")
    print("\n  confirmatory submission: scripts/submit_holdout.sh (stages C1 refs -> C1 4-bit -> C2 CPU, C3 repairs)")
    # no squeue: it would show unrelated jobs on screen. The log holds every experiment once per account's share,
    # then the reruns; show the demo model's lines from every share, so the split is visible.
    slug = DEMO_EXPERIMENT.split("_", 2)[2]
    if a.live:
        lines = [ln for ln in ssh(f"cat {SUBMISSIONS} 2>/dev/null").splitlines() if ln.strip()]
        src = f"holdout_submissions.txt (read now over ssh): {len(lines)} submissions; those for {slug}"
    else:
        raw = open(os.path.join(REC, f"holdout_submissions_{slug}.txt")).read().splitlines()
        lines = [ln for ln in raw if ln.strip() and not ln.startswith("#")]
        src = f"holdout_submissions.txt (recorded copy, docs/dec4/demo/recorded/): the lines for {slug}"
    if not lines:
        print("    (submission log not found)")
    print(f"    {src}, all stages, every share, reruns:")
    for ln in lines:
        ts, exp, h, *rest = ln.split(" ", 3) + [""]
        if not exp.endswith(slug):
            continue
        f = dict(x.split("=", 1) for x in rest[0].split(" (", 1)[0].split() if "=" in x)
        dep = f.get("dep", "none")
        after = "no dependency" if dep == "none" else f"after {len(dep.split(':'))} jobs"
        note = " (" + rest[0].split(" (", 1)[1] if " (" in rest[0] else ""
        job = f"array={f['array']}" if "array" in f else f"report={f.get('report', '-')}"
        print(f"    {ts[:19]}  {exp:22s} {h}  {job:13s} {after}{note}")


# ---------------------------------------------------------------- shots 4 and 5: one episode
def _example():
    we = load(f"results/m3/worked_examples_{DEMO_MODEL}.json")
    return we, we["domains"][DEMO_DOMAIN]


def _records(we, ex, side: str, live: bool) -> list[dict]:
    """Step records of one side of the worked example: the cluster's step log over ssh (--live), else its
    recorded copy in docs/dec4/demo/recorded/."""
    d, run = (we["ref_dir"], ex["ref_run"]) if side == "ref" else (we["cell_dir"], ex["cell_run"])
    text = ssh(f"cat {d}/steps/{run}.jsonl") if live else open(os.path.join(REC, f"{run}.jsonl")).read()
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def shot4(a) -> None:
    we, ex = _example()
    run, d = ex["ref_run"], we["ref_dir"]
    head(f"Shot 4 · every step is recorded: {we['ref_label']} episode {run}, task {ex['task']}")
    steps = _records(we, ex, "ref", a.live)
    src = "read now over ssh" if a.live else "recorded copy: docs/dec4/demo/recorded/"
    print(f"  {d.split('/runs/', 1)[-1]}/steps/{run}.jsonl  ({len(steps)} step records; {src})")
    for s in steps[:3]:
        print(f"\n  turn {s['turn']} step {s['step']}  label={s['failure_class']}  prompt_sha256={s['prompt_sha256'][:16]}…")
        print(f"    raw output   {short(s['raw_text'])}")
        print(f"    parsed call  {short(s['decoded_calls'])}")
        print(f"    executed     {short(s['execution_results'])}")
        print(f"    tokens {s['prompt_tokens']} in / {s['completion_tokens']} out · ttft {s['ttft_ms']:.0f} ms · "
              f"decode {s['decode_ms']:.0f} ms · {s['variant']}/{s['backend']}")


def _steps(we, ex, side: str, live: bool) -> list[dict]:
    """Every step of one side of the worked example (the cluster's run)."""
    return [{"turn": r["turn"], "step": r["step"], "label": r["failure_class"], "output": r["raw_text"],
             "calls": r["decoded_calls"], "results": r["execution_results"]}
            for r in _records(we, ex, side, live)]


def _fn(calls) -> list[str]:
    return [str(c).split("(", 1)[0] for c in (calls or [])]


def shot5(a) -> None:
    we, ex = _example()
    head(f"Shot 5 · same task and seed: {we['ref_label']} vs {we['cell_label']} ({DEMO_MODEL}, {ex['task']})")
    ref, cell = ex["ref"], ex["cell"]
    print(f"  verdict  {we['ref_label']}: {'pass' if ref['valid'] else 'fail'} ({ref['n_steps']} steps)   "
          f"{we['cell_label']}: {'pass' if cell['valid'] else 'fail ' + cell['error_type']} ({cell['n_steps']} steps)")
    rs, cs = _steps(we, ex, "ref", a.live), _steps(we, ex, "cell", a.live)
    first = None
    for i in range(max(len(rs), len(cs))):
        r = rs[i] if i < len(rs) else None
        c = cs[i] if i < len(cs) else None
        same = r is not None and c is not None and r["label"] == c["label"] and _fn(r["calls"]) == _fn(c["calls"])
        if not same and first is None:
            first = i
        lt = lambda x: f"{x['label']:24s} {short(x.get('calls'), 34):36s}" if x else f"{'(no step)':61s}"
        t = r or c
        print(f"{'  ' if same else '>>'} t{t['turn']}s{t['step']}  {lt(r)} | {lt(c)}")
    if first is not None:
        r = rs[first] if first < len(rs) else None
        c = cs[first] if first < len(cs) else None
        print(f"\n  first step where the label or the called function differs: #{first}")
        print(f"    {we['ref_label']:10s} {short(r['output'], 150) if r else '(no step)'}")
        print(f"    {we['cell_label']:10s} {short(c['output'], 150) if c else '(no step)'}")
    src = "read now over ssh" if a.live else "recorded copies in docs/dec4/demo/recorded/"
    print(f"\n  (cluster runs on CUDA, {src}; development runs, seeds 1-4; the example is chosen by the"
          "\n  worked-example tool, not by hand)")


# ---------------------------------------------------------------- shot 6: failure classes
def shot6(a) -> None:
    """The classes and rules as written in the codebook (parsed from docs/codebook_v0.md, not typed here), the
    labels of the worked example's two cluster runs, and where the agreement study stands (no kappa is shown)."""
    head("Shot 6 · one failure class per step: codebook v0 (docs/codebook_v0.md), rules in testbed/classifier.py")
    rows = []
    for ln in open(R("docs/codebook_v0.md")):
        m = re.match(r"\|\s*(\d+)\s*\|\s*`(\w+)`\s*\|\s*(yes|no)\s*\|\s*(.+?)\s*\|", ln)
        if m:
            rows.append(m.groups())
    print(f"  {'#':>2s}  {'class':28s} {'failure':8s} decision rule (first match wins)")
    for n, c, f, rule_ in rows:
        print(f"  {n:>2s}  {c:28s} {f:8s} {short(re.sub(r'`', '', rule_), 76)}")
    added = re.findall(r"^### `(\w+)`: (.+)\n\*\*Status: in v0 \(decision (\w+), ([^)]*)\)",
                       open(R("docs/codebook_v0.md")).read(), re.M)
    for c, what, dec, status in added:
        print(f"  {'+':>2s}  {c:28s} {'yes':8s} {short(what, 50)} (proposed, decision {dec}: "
              f"{status.split('; ')[-1]})")
    we, ex = _example()
    print("\n  labels of the worked example's steps (cluster runs, shot 5):")
    for side, lab in (("ref", we["ref_label"]), ("cell", we["cell_label"])):
        steps = _records(we, ex, side, a.live)
        counts = {}
        for s in steps:
            counts[s["failure_class"]] = counts.get(s["failure_class"], 0) + 1
        print(f"    {lab:10s} " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print("\n  agreement between two people (kappa): codebook v1 and the 300-step labelling study are in progress"
          "\n  (Vritika, Ekant); a kappa is shown only once two people have labelled the steps.")


# ---------------------------------------------------------------- shot 7: damage map
def shot7(a) -> None:
    dm = load("results/m3/damage_map_v1.json")["models"]
    head("Shot 7 · damage map v1 (development data): any-failure step rate, 4-bit / BF16, 95% CI")
    cells = ["Q4_0-pure", "Q4_K_M", "IQ4_XS"]
    print(f"  {'model':14s}" + "".join(f"{c:>24s}" for c in cells))
    for m in MODELS:
        row = []
        for c in cells:
            x = dm[m]["cells"].get(c, {}).get("any_failure")
            row.append(f"{x['ratio']:.2f} [{x['ratio_ci95'][0]:.2f}, {x['ratio_ci95'][1]:.2f}]" if x else "-")
        print(f"  {m:14s}" + "".join(f"{v:>24s}" for v in row))
    print("\n  figure: docs/figs/damage_map_v1.png")
    if a.open:
        subprocess.run(["open", R("docs/figs/damage_map_v1.png")])


# ---------------------------------------------------------------- shot 8: repairs as real files
def shot8(a) -> None:
    head("Shot 8 · formats and repairs on the real runtime: mean KL divergence from BF16 (CUDA, WikiText-2)")
    cols = ["Q8_0", "Q4_K_M", "IQ4_XS", "Q4_0-pure", "R2b-LS5.5", "R3-QAD-KL-Q4_0-pure", "R3-QAD-KLCE-Q4_0-pure"]
    names = ["Q8_0", "Q4_K_M", "IQ4_XS", "Q4_0", "R2b", "R3 KL", "R3 KL+CE"]
    print(f"  {'model':22s}" + "".join(f"{n:>10s}" for n in names))
    for m in MODELS:
        p = f"results/m3/kl_cuda_{KL_FILES[m]}.json"
        if not os.path.exists(R(p)):
            continue
        v = load(p)["variants"]
        print(f"  {KL_FILES[m]:22s}" + "".join(f"{v[c]['kld_mean']:>10.3f}" if c in v else f"{'-':>10s}" for c in cols))
    print("\n  R2b (layer-selective added bits):")
    for f in sorted(x for x in os.listdir(R("results/m3")) if x.startswith("r2b_check_")):
        d = load("results/m3", f)
        print(f"    {f[10:-5]:22s} {d['bpw_file']:.3f} bits/weight (target {d['target']}, within 0.1: {d['within_0.1']})")
    print("  R3 (QAD) exports, Q4_0 codes checked against the trained fake-quant weights:")
    for f in sorted(x for x in os.listdir(R("results/m3")) if x.startswith("r3_export_")):
        d = load("results/m3", f)
        print(f"    {f[10:-5]:34s} codes match: {d['count_match']}")


# ---------------------------------------------------------------- shot 9: registered tests
def shot9(a) -> None:
    h1, rq2, rq3 = (load(f"results/m3/{n}_holdout.json") for n in ("h1", "rq2", "rq3"))
    head("Shot 9 · registered tests on the confirmatory holdout")
    print(f"  label: {h1['label']}")
    print("  H1 families (supported / tests, Holm within family):")
    for name, f in h1["families"].items():
        print(f"    {name:8s} {f['n_supported']:>2d} / {f['m']}")
    print(f"\n  RQ2 contrasts on stage C3 ({rq2['label']}):")
    for c in rq2["contrasts"]:
        print(f"    {c['id']:>2d}  {c['treatment']:10s} vs {c['comparison']:12s} {c['outcome']:8s} {c['kind']:12s} "
              f"p_holm={c['p_holm']:.4f}  {c['verdict']}")
    print("\n  RQ3 (do repairs fix the underlying failures, or only the score?):")
    for t in rq3["tests"]:
        print(f"    {t['repair']:10s} D={t['D']:+.2f} [{t['D_ci95'][0]:+.2f}, {t['D_ci95'][1]:+.2f}]  "
              f"p_holm={t['p_holm']:.4f}  {t['verdict']}")


# ---------------------------------------------------------------- shot 9b: C4 cost-run pipeline (295B basis)
def shot9b(a) -> None:
    """The pilot ran Q4_0 and R1 as separate blocks, so every per-block list in the summary (wall time, warm-up,
    idle power) is a configuration-vs-configuration pair. Those comparisons are confirmatory RQ4 claims, not filed
    yet: print only counts, coverage, pooled or Q4_0-only timing, and the estimate."""
    import yaml
    cfg = yaml.safe_load(open(R("configs/experiment/c4_pilot_qwen3_0p6b.yaml")))
    exp, c4 = cfg["experiment"], cfg["c4"]
    p, e = load("results/m3/c4_pilot_summary.json"), load("results/m3/c4_cpu_estimate.json")
    ids = lambda f: {(c, t) for c, v in load(f)["categories"].items() for t in v}
    head("Shot 9b · C4 cost-run pipeline (the 295B cost work): a pilot runs end to end; what the full runs take")
    pilot = ids(exp["task_ids_file"])
    confs = {b["variant"] for b in exp["baselines"]} | {r["repair"] for r in exp["repairs"]}
    backends = sorted({b["backend"] for b in exp["baselines"] + exp["repairs"]})
    print(f"  pilot {exp['name']} ({exp['model']}): {len(confs)} configurations x {len(backends)} backends "
          f"({', '.join(backends)}), {c4['reps']} repetition, not confirmatory")
    print(f"  tasks: {len(pilot)} development tasks "
          f"({' / '.join(str(len(v)) for v in load(exp['task_ids_file'])['categories'].values())} per category); "
          f"also in the holdout: {len(pilot & ids('results/m3/holdout_tasks_bfcl.json'))}, "
          f"in the cost set: {len(pilot & ids('results/m3/c4_cost_set.json'))}")
    b = p["blocks"]
    print(f"\n  blocks (one configuration on one backend: servers, warm-up, episodes, idle window, memory peaks):")
    print(f"    {b['ended']} ended, {b['complete']} complete, {b['shared_node']} on a node shared with another job; "
          f"{len(b['warmup_ms'])} warm-up requests timed")
    idle = b["idle_power_w"]
    print(f"    GPU idle power, {c4['idle_s']} s window after the episodes: recorded in {len(idle)} CUDA blocks, "
          f"pooled mean {sum(idle) / len(idle):.1f} W")
    print("\n  wall time per episode, configurations pooled:")
    for k, v in p["episode_wall_s"].items():
        print(f"    {k:18s} {v['episodes']:>3d} episodes   median {v['median']:6.1f} s   mean {v['mean']:6.1f} s   "
              f"total {v['total_h']:.2f} h")
    print(f"    CPU / CUDA, median episode: {p['cpu_over_cuda_median_episode_wall']:.1f}x")
    cov = p["coverage"]
    print("\n  metric coverage (share of step records that have the field):")
    for k in ("decode_ms", "latency_ms", "completion_tokens_gt0", "energy_j_cuda"):
        print(f"    {k:24s} {cov[k]:.2f}")
    r2c = cov["extra_tokens_r2c"]
    print(f"    {'extra_tokens_r2c':24s} {'no R2c block in the pilot' if r2c is None else f'{r2c:.2f}'}")
    mem = cov["resident_memory"]
    print(f"    resident memory peak recorded in {sum(bool(x) for x in mem.values())} of {len(mem)} blocks")
    s = e["speed"]
    t4 = re.search(r"(\d+)_threads", next(k for k in e["inputs"] if "threads" in k)).group(1)
    print(f"\n  CPU speed from the pilot's Q4_0 steps only ({s['pilot_q4_0_steps']} steps), {c4['cpu_threads']} threads "
          f"(whole node) against the {t4}-thread C2 holdout runs:")
    print(f"    prompt processing {s['prefill_tok_s_4t']:.0f} -> {s['prefill_tok_s_28t']:.0f} tok/s, "
          f"decoding {s['decode_tok_s_4t']:.1f} -> {s['decode_tok_s_28t']:.1f} tok/s")
    print(f"    time-weighted speed-up {s['time_speedup']:.2f}x; prompt processing is {s['prefill_share_28t']:.0%} of "
          f"CPU time; fixed cost per block {s['block_overhead_s']:.0f} s")
    A, est = e["assumptions"], e["estimate"]
    print(f"\n  full CPU arm ({e['what'].split('(')[1].split(')')[0]}): {A['tasks']} cost-set tasks x {A['reps']} "
          f"repetitions per configuration, {A['nodes']} whole nodes")
    print(f"    {'node-hours':16s} {'low':>6s} {'high':>6s}")
    for m in est["low"]["node_hours"]:
        print(f"    {m:16s} {est['low']['node_hours'][m]:6.0f} {est['high']['node_hours'][m]:6.0f}")
    print(f"    (low: Q8_0, which has no CPU measurement, costed as {est['low']['q8_0_cost_as']}; high: as "
          f"{est['high']['q8_0_cost_as']}.\n     LFM2.5-1.2B has no CPU run: seconds per prompt token "
          f"{A['lfm2p5_1p2b'].split('k ', 1)[-1]})")
    for k, what in (("split_1p7b", "Qwen3-1.7B split over two nodes"), ("unsplit", "one job per model")):
        lo, hi = est["low"]["wall_hours"][k], est["high"]["wall_hours"][k]
        print(f"    wall time, {what:32s} {lo:.0f}-{hi:.0f} h  ({lo / 24:.1f}-{hi / 24:.1f} days)")
    print("\n  not shown: any repair-vs-Q4_0 cost. That is a confirmatory RQ4 claim; it is filed on OSF first and"
          "\n  measured only on the cost set.")


SHOTS = {"2": shot2, "3": shot3, "4": shot4, "5": shot5, "6": shot6, "7": shot7, "8": shot8, "9": shot9, "9b": shot9b}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shot", choices=list(SHOTS) + ["all"])
    ap.add_argument("--live", action="store_true", help="read from the cluster over ssh (shots 3-6), not the "
                                                          "recorded copies; other shots ignore it")
    ap.add_argument("--open", action="store_true", help="open the figure (shot 7)")
    a = ap.parse_args()
    for k in (SHOTS if a.shot == "all" else [a.shot]):
        SHOTS[k](a)


if __name__ == "__main__":
    main()
