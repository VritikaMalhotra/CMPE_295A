#!/usr/bin/env python3
"""Dec 4 demo: print what each shot of docs/dec4/demo_storyboard.md puts on screen.

Every number comes from a committed JSON file or is read live from a run directory on the cluster; nothing is
typed in. Run from the repository root:

    python docs/dec4/demo/demo.py 2          # one shot
    python docs/dec4/demo/demo.py all        # shots 2-9 in order (offline parts only, no ssh)
    python docs/dec4/demo/demo.py 4 --live   # shot 4 reads the step log over `ssh hpc` (needs the VPN)

Shots 1, 6 and 10 are frames or depend on the codebook study; see the storyboard.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
R = lambda *p: os.path.join(ROOT, *p)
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
    if a.live:
        out = ssh("tail -n 12 /scratch/cmpe295-bertin/runs/holdout_submissions.txt 2>/dev/null || "
                  "echo '(submission log not found)'")   # no squeue: it would show unrelated jobs on screen
        print(textwrap.indent(out, "    "))


# ---------------------------------------------------------------- shots 4 and 5: one episode
def _example():
    we = load(f"results/m3/worked_examples_{DEMO_MODEL}.json")
    return we, we["domains"][DEMO_DOMAIN]


def shot4(a) -> None:
    we, ex = _example()
    run, d = ex["ref_run"], we["ref_dir"]
    head(f"Shot 4 · every step is recorded: {we['ref_label']} episode {run}, task {ex['task']}")
    if a.live:
        out = ssh(f"cat {d}/steps/{run}.jsonl")
        steps = [json.loads(ln) for ln in out.splitlines() if ln.strip()]
        print(f"  {d}/steps/{run}.jsonl  ({len(steps)} step records)")
        for s in steps[:3]:
            print(f"\n  turn {s['turn']} step {s['step']}  label={s['failure_class']}  prompt_sha256={s['prompt_sha256'][:16]}…")
            print(f"    raw output   {short(s['raw_text'])}")
            print(f"    parsed call  {short(s['decoded_calls'])}")
            print(f"    executed     {short(s['execution_results'])}")
            print(f"    tokens {s['prompt_tokens']} in / {s['completion_tokens']} out · ttft {s['ttft_ms']:.0f} ms · "
                  f"decode {s['decode_ms']:.0f} ms · {s['variant']}/{s['backend']}")
    else:
        print("  (offline: from the worked-example file; add --live to read the step log on the cluster)")
        for s in ex["ref"]["steps"][:3]:
            print(f"  turn {s['turn']} step {s['step']}  label={s['label']}")
            print(f"    raw output   {short(s['output'])}")
            print(f"    parsed call  {short(s.get('calls'))}")


def _steps(we, ex, side: str, live: bool) -> list[dict]:
    """Steps of one side of the worked example. The JSON keeps only the first steps; --live reads the full log."""
    if not live:
        return ex[side]["steps"]
    d, run = (we["ref_dir"], ex["ref_run"]) if side == "ref" else (we["cell_dir"], ex["cell_run"])
    rows = [json.loads(ln) for ln in ssh(f"cat {d}/steps/{run}.jsonl").splitlines() if ln.strip()]
    return [{"turn": r["turn"], "step": r["step"], "label": r["failure_class"], "output": r["raw_text"],
             "calls": r["decoded_calls"], "results": r["execution_results"]} for r in rows]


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
    if first is None and len(rs) < max(ref["n_steps"], cell["n_steps"]):
        print(f"\n  the file keeps the first {len(rs)} steps; the runs part later. Run with --live for the full logs.")
    elif first is not None:
        r = rs[first] if first < len(rs) else None
        c = cs[first] if first < len(cs) else None
        print(f"\n  first step where the label or the called function differs: #{first}")
        print(f"    {we['ref_label']:10s} {short(r['output'], 150) if r else '(no step)'}")
        print(f"    {we['cell_label']:10s} {short(c['output'], 150) if c else '(no step)'}")
    print("\n  (development runs, seeds 1-4; the example is chosen by the worked-example tool, not by hand)")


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


SHOTS = {"2": shot2, "3": shot3, "4": shot4, "5": shot5, "7": shot7, "8": shot8, "9": shot9}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shot", choices=list(SHOTS) + ["all"])
    ap.add_argument("--live", action="store_true", help="read from the cluster over ssh (shots 3, 4, 5)")
    ap.add_argument("--open", action="store_true", help="open the figure (shot 7)")
    a = ap.parse_args()
    for k in (SHOTS if a.shot == "all" else [a.shot]):
        SHOTS[k](a)


if __name__ == "__main__":
    main()
