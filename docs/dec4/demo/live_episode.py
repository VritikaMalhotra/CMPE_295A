#!/usr/bin/env python3
"""Shot 4 (live): run the worked example's episode on this laptop, through the study's own code path.

The episode is the one shot 5 shows from the cluster: Qwen3-0.6B, the task and seed that the worked-example tool
picked (results/m3/worked_examples_qwen3-0.6b.json). The registry rebuilds the run specs from the study's
experiment files, so task, seed and decoding settings are those of the cluster runs (it gives the same run ids).
What runs: llama-server (`LlamaServer`), the prompt format and parser (`Backend`), bfcl-eval's tool executor and
checker (`run_episode`), the step logger and the C6 classifier (`StepLogger`). Each step prints as soon as it is
logged. After each episode the steps are compared with the cluster's recorded run of the same spec
(docs/dec4/demo/recorded/<run_id>.jsonl): prompt token ids and output, step by step.

This is a demonstration, not study data: a development task (in neither the holdout nor the cost set), this
machine's llama.cpp build and GPU instead of the pinned build on CUDA, output under runs/ (not tracked by git).
Sampled decoding on another GPU need not repeat the cluster's tokens, so the steps can differ from shot 5's.

    .venv/bin/python docs/dec4/demo/live_episode.py                 # BF16, then Q4_0 (about 25 s on an M4 Pro)
    .venv/bin/python docs/dec4/demo/live_episode.py --only q4_0
    .venv/bin/python docs/dec4/demo/live_episode.py --save docs/dec4/demo/live_rehearsal.jsonl
    python3 docs/dec4/demo/live_episode.py --replay docs/dec4/demo/live_rehearsal.jsonl   # offline fallback

Live mode needs the repository's Python environment (scripts/setup_env.sh: Python 3.12, bfcl-eval), llama-server
on PATH or --llama, and the two GGUF files from the cluster's models directory in --models (default
$TESTBED_MODELS, else ~/models/gguf/cmpe295); their SHA-256 is checked against the cluster's .sha256 files.
Replay needs only python3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
WORKED = "results/m3/worked_examples_qwen3-0.6b.json"
RECORDED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recorded")
DOMAIN = "bfcl_multi_turn_base"
# side of the worked example -> (study experiment that ran it, label on screen)
SIDES = {"ref": ("ref_qwen3_0p6b", "BF16"), "cell": ("h1_qwen3_0p6b_q4_0", "Q4_0")}
W = 116                                   # widest line printed (fits a 1920-px terminal at 16 pt)
# decision rule of each failure class, from docs/codebook_v0.md (first matching rule wins)
WHY = {
    "truncated": "generation hit the token budget",
    "malformed": "a tool-call block that is not one {\"name\", \"arguments\"} object",
    "forced_quit": "the 21st step of a turn (bfcl's 20-step limit)",
    "unknown_tool": "a call names a tool that is not in the task's tool list",
    "invalid_args": "a call breaks the tool's schema (missing required, unknown argument, wrong type)",
    "exec_error": "the tool executor raised an error",
    "tool_error_payload": "the tool returned an error object without raising",
    "missing_call": "the turn needs a call; the model answered in text without one",
    "missing_call_direct_answer": "the turn needs a call; the model answered the request itself in text instead",
}
# classes proposed by decisions 3a/3b, not yet confirmed by the advisor (docs/codebook_v0.md): said so on screen
PROPOSED = {"missing_call_direct_answer": ("3a", "missing_call"), "tool_error_payload": ("3b", "ok_call")}


def short(s, n: int) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def rule(title: str = "") -> None:
    print("\n" + ("── " + title + " " if title else "") + "─" * max(0, W - len(title) - 4))


def key(r: dict) -> tuple[int, int]:
    return int(r["turn"]), int(r["step"])


# ---------------------------------------------------------------- printing (shared by live and replay)
def print_header(h: dict) -> None:
    where = h["device"].replace("this laptop (", "").rstrip(")")         # replay: not "this laptop"
    rule(f"Shot 4 · live on {h['device']}" if h["mode"] == "live" else
         f"Shot 4 · REPLAY of the rehearsal run of {h['recorded_at']} ({where}, {h['gpu']})")
    print(f"  task {h['task']} ({h['benchmark']}), seed {h['seed']}, chosen by the worked-example tool")
    print(f"  decoding: {h['decoding']}")
    print(f"  run specs rebuilt by the registry from {' and '.join(h['experiments'])}: same run ids as the cluster's")
    print(f"  here: llama.cpp {h['llama_build']}, all layers on the GPU ({h['gpu']}). Cluster: pinned build, CUDA.")
    print("  Development task, in neither the holdout nor the cost set: a demonstration, not study data.")


def print_config(c: dict) -> None:
    rule(f"{c['label']}  ·  {c['model_file']}")
    print(f"  model file SHA-256 {c['sha256'][:16]}…  same as the cluster's file: {'yes' if c['sha_ok'] else 'NO'}"
          f"   ·   server up in {c['load_s']:.1f} s")


def print_step(r: dict) -> None:
    secs = (r.get("latency_ms") or 0) / 1000
    print(f"  turn {r['turn']} step {r['step']}  {r['failure_class']:<26s} "
          f"prompt {r['prompt_tokens']:>5,} tok · {r['completion_tokens']:>3} out · {secs:4.1f} s")
    print(f"      model  {short(r['raw_text'].strip() or '(empty)', W - 13)}")
    for call, res in zip(r["decoded_calls"], r["execution_results"]):
        print(f"      tool   {short(call, 44):44s} -> {short(res, W - 64)}")
    c = r["failure_class"]
    if c in PROPOSED:
        print(f"      why    {WHY[c]}")
        print(f"             proposed class (decision {PROPOSED[c][0]}, advisor to confirm); "
              f"without it the step is {PROPOSED[c][1]}")
    elif c in WHY:
        print(f"      why    {WHY[c]} (codebook v0)")


def recorded(run_id: str) -> list[dict]:
    p = os.path.join(RECORDED, f"{run_id}.jsonl")
    return [json.loads(ln) for ln in open(p) if ln.strip()] if os.path.exists(p) else []


def print_episode(e: dict, steps: list[dict]) -> None:
    verdict = "PASS" if e["valid"] else f"FAIL ({e['error_type']})"
    print(f"  bfcl checker: {verdict}  ·  {e['n_turns']} turns, {e['n_steps']} steps, {e['wall_s']:.1f} s")
    cl = {key(r): r for r in recorded(e["run_id"])}
    if not cl:
        return
    n_same, first = 0, None
    for r in steps:
        c = cl.get(key(r))
        if c and c["prompt_tokens_sha256"] == r["prompt_tokens_sha256"] and c["raw_text"] == r["raw_text"]:
            n_same += 1
        else:
            first = key(r)
            break
    if first is None and len(steps) == len(cl):
        print(f"  cluster's recorded run of this spec (CUDA): all {n_same} steps identical (prompt tokens and output)")
        return
    same = {0: "no step is identical", 1: "the first step is identical"}.get(n_same, f"the first {n_same} steps are "
                                                                                     "identical")
    print(f"  cluster's recorded run of this spec (CUDA): {same} (prompt tokens and output);")
    print(f"  the runs part at turn {first[0]} step {first[1]}" if first else "  the runs part after the last step here")


def _fn(calls) -> str:
    return ",".join(str(c).split("(", 1)[0] for c in (calls or [])) or "-"


def print_summary(steps: dict, episodes: dict, cluster: dict) -> None:
    labels = [k for k in ("BF16", "Q4_0") if k in steps]
    if len(labels) == 2:
        a, b = ({key(r): r for r in steps[k]} for k in labels)
        rule("Same task, same seed, this run: BF16 | Q4_0 by turn and step (>> where they differ)")
        cell = lambda s: f"{s['failure_class']:<26s} {short(_fn(s['decoded_calls']), 18):18s}" if s \
            else f"{'(no step)':45s}"
        differ = []
        for k in sorted(set(a) | set(b)):
            x, y = a.get(k), b.get(k)
            same = x is not None and y is not None and x["failure_class"] == y["failure_class"] \
                and _fn(x["decoded_calls"]) == _fn(y["decoded_calls"])
            if not same and x is not None and y is not None:
                differ.append(k)
            print(f"  {'  ' if same else '>>'} t{k[0]}s{k[1]}  {cell(x)} | {cell(y)}")
        for k in differ[:3]:
            print(f"\n  turn {k[0]} step {k[1]}:")
            for lab, s in zip(labels, (a[k], b[k])):
                print(f"    {lab:5s} {short(s['raw_text'], W - 10)}")
    print("\n  verdicts, this run:            " + "   ".join(
        f"{k}: {'pass' if episodes[k]['valid'] else 'fail, ' + episodes[k]['error_type']}" for k in labels))
    print("  verdicts, cluster (shot 5):    " + "   ".join(
        f"{k}: {'pass' if v['valid'] else 'fail, ' + v['error_type']}" for k, v in cluster.items()))


def replay(path: str) -> None:
    steps: dict = {}
    episodes: dict = {}
    cluster: dict = {}
    for line in open(path):
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec.pop("kind")
        if kind == "header":
            print_header(rec)
            cluster = rec["cluster_verdicts"]
        elif kind == "config":
            print_config(rec)
        elif kind == "step":
            steps.setdefault(rec["label"], []).append(rec)
            print_step(rec)
        elif kind == "episode":
            episodes[rec["label"]] = rec
            print_episode(rec, steps.get(rec["label"], []))
    print_summary(steps, episodes, cluster)


# ---------------------------------------------------------------- live
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _device() -> tuple[str, str]:
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True).stdout.strip()
        return f"this laptop ({chip})", "Metal"
    return platform.node(), "GPU"


def live(a) -> None:
    sys.path.insert(0, ROOT)
    import yaml
    from testbed import prompt_formats, registry
    from testbed.adapter import load_bfcl_multi_turn
    from testbed.backends import Backend, LlamaServer, ServerConfig
    from testbed.logger import StepLogger
    from testbed.runner import run_episode

    we = json.load(open(os.path.join(ROOT, WORKED)))
    ex = we["domains"][DOMAIN]
    task = load_bfcl_multi_turn(DOMAIN.removeprefix("bfcl_"), ids=[ex["task"]])[0]
    specs, files = {}, {}
    for side, (exp_name, label) in SIDES.items():
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment", f"{exp_name}.yaml")))
        exp = {k: v for k, v in cfg["experiment"].items() if k != "extra_benchmarks"}
        want = ex["ref_run"] if side == "ref" else ex["cell_run"]
        spec = next(s for s in registry.expand_all(exp, {DOMAIN: [ex["task"]]}) if s.run_id == want)
        if a.only and spec.variant != a.only:
            continue
        specs[label] = spec
        files[label] = cfg["models"][exp["model"]]["files"][spec.variant]
    s0 = next(iter(specs.values()))
    out = subprocess.run([a.llama, "--version"], capture_output=True, text=True)
    build = next((ln.split("version: ", 1)[1].strip() for ln in (out.stdout + out.stderr).splitlines()
                  if ln.startswith("version: ")), "unknown")
    device, gpu = _device()
    header = {"mode": "live", "device": device, "gpu": gpu, "llama_build": build, "task": ex["task"],
              "benchmark": DOMAIN, "seed": s0.seed,
              "decoding": ", ".join(f"{k} {v}" for k, v in s0.decoding.items()),
              "experiments": [SIDES[k][0] for k in SIDES], "recorded_at": time.strftime("%Y-%m-%d %H:%M"),
              "cluster_verdicts": {SIDES[k][1]: {"valid": ex[k]["valid"], "error_type": ex[k].get("error_type", "")}
                                   for k in SIDES}}
    out_dir = os.path.join(ROOT, "runs", "demo_live", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    save = open(a.save, "w") if a.save else None

    def emit(kind: str, rec: dict) -> None:
        if save:
            save.write(json.dumps({"kind": kind, **rec}, ensure_ascii=False) + "\n")
            save.flush()

    print_header(header)
    emit("header", {**header, "mode": "replay"})
    steps: dict = {}
    episodes: dict = {}
    for label, spec in specs.items():
        path = os.path.join(a.models, files[label])
        digest = _sha256(path)
        side = open(path + ".sha256").read().split()[0] if os.path.exists(path + ".sha256") else ""
        scfg = ServerConfig(binary=a.llama, model_path=path, backend=spec.backend,   # "cuda" -> -ngl 99: all on GPU
                            ctx=int(spec.server.get("ctx", 40960)))
        t0 = time.time()
        with LlamaServer(scfg, log_path=os.path.join(out_dir, f"{label}.server.log")) as srv:
            conf = {"label": label, "model_file": files[label], "sha256": digest, "sha_ok": digest == side,
                    "load_s": time.time() - t0}
            print_config(conf)
            emit("config", conf)
            be = Backend(srv, spec.decoding, thinking=spec.thinking, fmt=prompt_formats.for_model(spec.model))
            logger = StepLogger(out_dir, spec.run_id)

            def log_step(row, _label=label, _logger=logger) -> None:
                _logger(row)                                    # C5 + C6: classify, write the JSONL line
                r = row.to_dict()
                r["backend"] = gpu.lower()                      # the spec says cuda; it ran on this GPU
                steps.setdefault(_label, []).append(r)
                print_step(r)
                emit("step", {"label": _label, **r})

            ep = run_episode(spec, task, be, None, log_step)    # constraint "none": no grammar (R1 not shown)
            logger.finish(ep)
        e = {"label": label, **ep.to_dict(), "backend": gpu.lower()}
        episodes[label] = e
        print_episode(e, steps.get(label, []))
        emit("episode", e)
    print_summary(steps, episodes, header["cluster_verdicts"])
    print(f"\n  step logs of this run: runs/demo_live/{os.path.basename(out_dir)}/steps/")
    if save:
        save.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", metavar="JSONL", help="print a saved run instead of running (no model, no server)")
    ap.add_argument("--save", metavar="JSONL", help="also save what is printed, for --replay")
    ap.add_argument("--only", choices=["bf16", "q4_0"], help="run one configuration")
    ap.add_argument("--models", default=os.environ.get("TESTBED_MODELS",
                                                       os.path.expanduser("~/models/gguf/cmpe295")))
    ap.add_argument("--llama", default=os.environ.get("LLAMA_DEMO_BIN", "llama-server"))
    a = ap.parse_args()
    if a.replay:
        replay(a.replay)
        return
    try:
        live(a)
    except (ImportError, FileNotFoundError, RuntimeError, TimeoutError) as e:
        # on screen during the demo: one readable line and the fallback, not a traceback
        print(f"\n  live run unavailable: {type(e).__name__}: {short(e, 90)}", file=sys.stderr)
        print("  setup: RUNBOOK 'Live-run setup' (.venv/bin/python, llama-server, model files); fallback now:\n"
              "  python3 docs/dec4/demo/live_episode.py --replay docs/dec4/demo/live_rehearsal.jsonl", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
