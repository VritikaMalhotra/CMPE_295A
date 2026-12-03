#!/usr/bin/env python3
"""Live operations and their replays for the demo GUI (docs/dec4/demo/gui/server.py).

Each operation is a generator of events (dicts with a "kind"); the server streams them to the browser as
server-sent events. The live operations go through the study's own code path, as docs/dec4/demo/live_episode.py
does: the registry rebuilds each run spec from the experiment file that defines it on the cluster, llama-server
serves the model (`LlamaServer`), `Backend` formats the prompt and parses the calls, `run_episode` executes the
calls with bfcl-eval's executor and checks the episode, `StepLogger` classifies and writes each step.

    quantize   llama-quantize --pure BF16 -> Q4_0 on this laptop; SHA-256 against the cluster's Q4_0 file
    break      BF16 (ref_qwen3_0p6b), then Q4_0 (h1_qwen3_0p6b_q4_0): the worked example's two runs
    repair     Q4_0, then Q4_0 + R1 (damage_0p6b, repair r1, constraint free): the same Q4_0 file and seed,
               with the tool-call grammar. Timing and token counts are not sent for this operation: a
               repair-vs-Q4_0 cost is a confirmatory RQ4 claim, filed on OSF first and measured on the cost set.
    confidence the break run again, also asking llama-server for the top-5 probabilities of every generated token
               (n_probs): where the two models' outputs part, and how sure each was. A separate operation so the
               timed break run is unchanged; the steps must equal the break rehearsal's (fingerprint on screen).

The rehearsal files beside this demo are replayed when the live run is unavailable (or on request), with the
mode on every event so the screen can say REPLAY. Save new rehearsals with:

    .venv/bin/python docs/dec4/demo/gui/runs.py --save quantize docs/dec4/demo/quantize_rehearsal.jsonl
    .venv/bin/python docs/dec4/demo/gui/runs.py --save repair docs/dec4/demo/repair_rehearsal.jsonl
    .venv/bin/python docs/dec4/demo/gui/runs.py --save confidence docs/dec4/demo/confidence_rehearsal.jsonl

This is a demonstration, not study data: a development task, this machine's llama.cpp build and GPU, output under
runs/demo_gui/ (not tracked by git).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import threading
import time
from typing import Callable, Iterator, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(DEMO, "..", "..", ".."))
sys.path.insert(0, DEMO)
import live_episode as le  # noqa: E402  (helpers shared with the terminal driver: recorded(), _sha256, _device)

WORKED = "results/m3/worked_examples_qwen3-0.6b.json"
DOMAIN = "bfcl_multi_turn_base"
TASK_FILE = os.path.join(DEMO, "recorded", "task_multi_turn_base_122.json")
REHEARSAL = {"break": os.path.join(DEMO, "live_rehearsal.jsonl"),
             "repair": os.path.join(DEMO, "repair_rehearsal.jsonl"),
             "quantize": os.path.join(DEMO, "quantize_rehearsal.jsonl"),
             "confidence": os.path.join(DEMO, "confidence_rehearsal.jsonl")}
MODELS = os.environ.get("TESTBED_MODELS", os.path.expanduser("~/models/gguf/cmpe295"))
LLAMA = os.environ.get("LLAMA_DEMO_BIN", "llama-server")
QUANTIZE = os.environ.get("LLAMA_QUANTIZE_BIN", "llama-quantize")
OUT = os.path.join(ROOT, "runs", "demo_gui")
# top-k token probabilities per generated token (llama-server's n_probs): the "confidence" operation only, so the
# timed break run stays as it was (asking for them adds about 4% to decode time on this laptop)
N_PROBS = 5
BF16_FILE, Q4_FILE = "Qwen3-0.6B-BF16.gguf", "Qwen3-0.6B-Q4_0-pure.gguf"

# configuration key -> label on screen, the study experiment that defines it, colour slot on screen
CONFIGS = {
    "bf16": {"label": "BF16", "experiment": "ref_qwen3_0p6b"},
    "q4_0": {"label": "Q4_0", "experiment": "h1_qwen3_0p6b_q4_0"},
    "r1": {"label": "Q4_0 + R1", "experiment": "damage_0p6b"},
}
OPERATIONS = {"break": ["bf16", "q4_0"], "repair": ["q4_0", "r1"], "confidence": ["bf16", "q4_0"]}
# replay files written by live_episode.py label configurations "BF16" / "Q4_0"
LABEL_TO_KEY = {"BF16": "bf16", "Q4_0": "q4_0", "Q4_0 + R1": "r1"}
COST_FIELDS = ("prompt_tokens", "completion_tokens", "ttft_ms", "decode_ms", "latency_ms", "probe_ms",
               "probe_prompt_tokens", "load_s", "wall_s", "energy_j", "peak_gpu_mib", "span")


class Cancelled(Exception):
    """The browser went away: stop the run (the server context manager then stops llama-server)."""


# ---------------------------------------------------------------- what can run here
def capabilities() -> dict:
    """Whether live runs are possible on this machine, and why not when they are not."""
    reasons = []
    try:
        import bfcl_eval  # noqa: F401
        sys.path.insert(0, ROOT)
        import testbed  # noqa: F401
    except ImportError as e:
        reasons.append(f"testbed environment missing ({e.name}): start the server with .venv/bin/python")
    build = llama_build()
    if build is None:
        reasons.append(f"{LLAMA} not found (brew install llama.cpp, or set LLAMA_DEMO_BIN)")
    if not _which(QUANTIZE):
        reasons.append(f"{QUANTIZE} not found")
    files = {}
    for f in (BF16_FILE, Q4_FILE):
        p = os.path.join(MODELS, f)
        files[f] = {"present": os.path.exists(p), "sidecar": os.path.exists(p + ".sha256")}
        if not files[f]["present"]:
            reasons.append(f"model file {f} not in $TESTBED_MODELS or ~/models/gguf/cmpe295")
    device, gpu = le._device()
    rehearsal = {}
    for op, path in REHEARSAL.items():
        if os.path.exists(path):
            first = json.loads(open(path).readline())
            rehearsal[op] = {"recorded_at": first.get("recorded_at"), "llama_build": first.get("llama_build"),
                             "device": first.get("device", "").replace("this laptop (", "").rstrip(")")}
    return {"live": not reasons, "reasons": reasons, "llama_build": build, "device": device.replace(
        "this laptop (", "").rstrip(")"), "gpu": gpu, "models": files, "rehearsal": rehearsal}


def _which(binary: str) -> Optional[str]:
    from shutil import which
    return which(binary)


def llama_build() -> Optional[str]:
    if not _which(LLAMA):
        return None
    out = subprocess.run([LLAMA, "--version"], capture_output=True, text=True)
    return next((ln.split("version: ", 1)[1].strip() for ln in (out.stdout + out.stderr).splitlines()
                 if ln.startswith("version: ")), "unknown")


# ---------------------------------------------------------------- the task (user turns, expected calls)
def task_info() -> dict:
    """The worked example's task as the screen shows it: user message per turn, the expected calls (bfcl's
    ground truth), the tool class. Read from the recorded excerpt, so replay works without the testbed."""
    return json.load(open(TASK_FILE))


def write_task_excerpt() -> None:
    """Write the recorded excerpt from bfcl-eval's data (run once, from the testbed environment)."""
    import importlib.metadata
    sys.path.insert(0, ROOT)
    from testbed.adapter import load_bfcl_multi_turn
    we = json.load(open(os.path.join(ROOT, WORKED)))
    task_id = we["domains"][DOMAIN]["task"]
    t = load_bfcl_multi_turn(DOMAIN.removeprefix("bfcl_"), ids=[task_id])[0]
    out = {"source": f"bfcl-eval {importlib.metadata.version('bfcl-eval')}: BFCL_v4_{t.category}.json and "
                     f"possible_answer/BFCL_v4_{t.category}.json (Apache-2.0)",
           "task": t.id, "benchmark": t.benchmark, "involved_classes": t.involved_classes,
           "tools": sorted(d["name"] for d in t.tools),
           "turns": [{"user": " ".join(m["content"] for m in turn if m["role"] == "user"),
                      "expected": t.ground_truth[i]} for i, turn in enumerate(t.turns)]}
    with open(TASK_FILE, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")


# ---------------------------------------------------------------- comparison with the cluster's recorded runs
def cluster_runs() -> dict:
    """configuration key -> (run id, recorded step log by (turn, step), cluster verdict) where one is recorded."""
    we = json.load(open(os.path.join(ROOT, WORKED)))
    ex = we["domains"][DOMAIN]
    out = {}
    for key, side in (("bf16", "ref"), ("q4_0", "cell")):
        run = ex["ref_run"] if side == "ref" else ex["cell_run"]
        out[key] = {"run_id": run, "steps": {le.key(r): r for r in le.recorded(run)},
                    "verdict": {"valid": ex[side]["valid"], "error_type": ex[side].get("error_type", "")}}
    return out


def with_cluster(ev: dict, cl: dict, state: dict) -> dict:
    """Attach the cluster's step at the same (turn, step) and whether this run is still identical to it (prompt
    token ids and output). After the first difference every later prompt differs too: those are 'after'."""
    c = cl.get(ev["config"])
    if not c or not c["steps"]:
        return ev
    rec = c["steps"].get(le.key(ev))
    parted = state.setdefault(ev["config"], False)
    same = (not parted and rec is not None and rec["prompt_tokens_sha256"] == ev["prompt_tokens_sha256"]
            and rec["raw_text"] == ev["raw_text"])
    if not same:
        state[ev["config"]] = True
    ev["cluster"] = {"status": "same" if same else ("after" if parted else "differs"),
                     "failure_class": rec["failure_class"] if rec else None,
                     "raw_text": rec["raw_text"] if rec else None,
                     "decoded_calls": rec["decoded_calls"] if rec else None}
    return ev


def strip_cost(ev: dict) -> dict:
    for k in COST_FIELDS:
        ev.pop(k, None)
    return ev


def _recorded(op: str, run_dir: str, emit: Callable[[dict], None]) -> Callable[[dict], None]:
    """Keep every event of a live run in its run directory too (events.jsonl, beside the step logs): the run history
    (gui/history.py) reads these files. Repair runs are written without timing or token counts, as on screen."""
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "events.jsonl")

    def rec(ev: dict) -> None:
        line = strip_cost(dict(ev)) if op == "repair" and ev["kind"] in ("step", "config", "episode") else ev
        with open(path, "a") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        emit(ev)
    return rec


# ---------------------------------------------------------------- live: one episode per configuration
def _specs(keys: list[str]):
    sys.path.insert(0, ROOT)
    import yaml
    from testbed import registry
    we = json.load(open(os.path.join(ROOT, WORKED)))
    ex = we["domains"][DOMAIN]
    specs, files = {}, {}
    for key in keys:
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment", f"{CONFIGS[key]['experiment']}.yaml")))
        exp = {k: v for k, v in cfg["experiment"].items() if k != "extra_benchmarks"}
        cands = registry.expand_all(exp, {DOMAIN: [ex["task"]]})
        if key == "bf16":
            spec = next(s for s in cands if s.run_id == ex["ref_run"])
        elif key == "q4_0":
            spec = next(s for s in cands if s.run_id == ex["cell_run"])
        else:   # R1 at the worked example's seed: the same Q4_0 file, with the tool-call grammar
            spec = next(s for s in cands if s.repair == "r1" and s.variant == "q4_0" and s.seed == specs["q4_0"].seed)
        specs[key] = spec
        files[key] = cfg["models"][exp["model"]]["files"][spec.variant]
    if "r1" in specs and "q4_0" in specs:     # say exactly what differs between the two (on screen)
        a, b = dataclasses.asdict(specs["q4_0"]), dataclasses.asdict(specs["r1"])
        diff = sorted(k for k in a if a[k] != b[k] and k not in ("experiment",))
        if diff != ["constraint", "repair"]:
            raise RuntimeError(f"R1 spec differs from the Q4_0 spec in more than the grammar: {diff}")
    return specs, files, ex


def live_episodes(op: str, emit: Callable[[dict], None], cancel: threading.Event) -> None:
    sys.path.insert(0, ROOT)
    from testbed import backends, prompt_formats
    from testbed.adapter import load_bfcl_multi_turn
    from testbed.backends import Backend, LlamaServer, ServerConfig
    from testbed.grammar import grammars_for
    from testbed.logger import StepLogger
    from testbed.runner import run_episode

    keys = OPERATIONS[op]
    specs, files, ex = _specs(keys)
    task = load_bfcl_multi_turn(DOMAIN.removeprefix("bfcl_"), ids=[ex["task"]])[0]
    device, gpu = le._device()
    s0 = next(iter(specs.values()))
    out_dir = os.path.join(OUT, op, time.strftime("%Y%m%d-%H%M%S"))
    emit = _recorded(op, out_dir, emit)
    emit({"kind": "header", "op": op, "device": device.replace("this laptop (", "").rstrip(")"), "gpu": gpu,
          "llama_build": llama_build(), "task": ex["task"], "benchmark": DOMAIN, "seed": s0.seed,
          "decoding": s0.decoding, "recorded_at": time.strftime("%Y-%m-%d %H:%M"),
          "configs": [{"config": k, "label": CONFIGS[k]["label"], "experiment": CONFIGS[k]["experiment"],
                       "run_id": specs[k].run_id, "variant": specs[k].variant, "repair": specs[k].repair,
                       "constraint": specs[k].constraint, "model_file": files[k],
                       "ctx": int(specs[k].server.get("ctx", 40960))} for k in keys]})
    for key in keys:
        spec = specs[key]
        path = os.path.join(MODELS, files[key])
        emit({"kind": "phase", "config": key, "phase": "loading", "model_file": files[key]})
        digest = le._sha256(path)
        side = open(path + ".sha256").read().split()[0] if os.path.exists(path + ".sha256") else ""
        fmt = prompt_formats.for_model(spec.model)
        gfn = grammars_for(fmt.syntax, think_prefix=fmt.raw_prefix == "<think>")[spec.constraint]
        t0 = time.time()
        scfg = ServerConfig(binary=LLAMA, model_path=path, backend=spec.backend, ctx=int(spec.server.get("ctx", 40960)))
        with LlamaServer(scfg, log_path=os.path.join(out_dir, f"{key}.server.log")) as srv:
            emit({"kind": "config", "config": key, "label": CONFIGS[key]["label"], "model_file": files[key],
                  "sha256": digest, "sha_ok": digest == side, "load_s": time.time() - t0,
                  "grammar": spec.constraint != "none"})
            be = Backend(srv, spec.decoding, thinking=spec.thinking, fmt=fmt)
            probs = _ask_probs(be, backends) if op == "confidence" else None
            generate = be.generate
            # wall-clock span of each step, seconds from the episode's start (the trace view): the generate call
            # (prompt build, tokenize, then llama-server's prefill and decode), then the tool calls bfcl's executor
            # runs before the step is logged
            clock = {"t0": 0.0, "start": 0.0, "end": 0.0}

            def gen(*args, _k=key, **kw):
                if cancel.is_set():
                    raise Cancelled()
                emit({"kind": "phase", "config": _k, "phase": "generating"})
                clock["start"] = time.time() - clock["t0"]
                try:
                    return generate(*args, **kw)
                finally:
                    clock["end"] = time.time() - clock["t0"]

            be.generate = gen
            logger = StepLogger(out_dir, spec.run_id)

            def log_step(row, _k=key, _logger=logger) -> None:
                logged = time.time() - clock["t0"]
                _logger(row)                                     # classify (C6) and write the JSONL line (C5)
                r = row.to_dict()
                r["backend"] = gpu.lower()                       # the spec says cuda; it ran on this GPU
                r["span"] = {"start": round(clock["start"], 4), "end": round(clock["end"], 4), "logged": round(logged, 4)}
                if probs is not None:
                    r["probs"] = probs.pop("last", None)
                emit({"kind": "step", "config": _k, **r})

            clock["t0"] = time.time()
            ep = run_episode(spec, task, be, gfn, log_step)
            logger.finish(ep)
        emit({"kind": "episode", "config": key, **ep.to_dict(), "backend": gpu.lower()})
    emit({"kind": "done", "out_dir": os.path.relpath(out_dir, ROOT)})


def _ask_probs(be, backends) -> dict:
    """Ask llama-server for the top-N_PROBS token probabilities of every generated token (n_probs on /completion) and
    keep them for the step. The study's Backend is not changed: this wraps its request body and the module's
    response parser in this process only. The probabilities are the model's own, before temperature, top-k and
    top-p; requesting them does not change which token is sampled (checked: same steps as the rehearsal)."""
    holder: dict = {}
    request = be._request

    def req(*a, **kw):
        out = request(*a, **kw)
        out[4]["n_probs"] = N_PROBS
        return out
    be._request = req
    parse = backends.parse_completion
    if not getattr(parse, "_demo_probs", False):
        def parse_and_keep(j, *a, **kw):
            cp = j.get("completion_probabilities") or []
            holder["last"] = [[t.get("token", ""), round(float(t.get("logprob", 0.0)), 4),
                               [[x.get("token", ""), round(float(x.get("logprob", 0.0)), 4)] for x in t.get("top_logprobs", [])]]
                              for t in cp]
            return parse(j, *a, **kw)
        parse_and_keep._demo_probs = True
        parse_and_keep._holder = holder
        backends.parse_completion = parse_and_keep
    return backends.parse_completion._holder


# ---------------------------------------------------------------- live: quantize on this laptop
def live_quantize(emit: Callable[[dict], None], cancel: threading.Event) -> None:
    src = os.path.join(MODELS, BF16_FILE)
    cluster_sha = open(os.path.join(MODELS, Q4_FILE + ".sha256")).read().split()[0]
    cluster_src_sha = open(src + ".sha256").read().split()[0]
    out_dir = os.path.join(OUT, "quantize")
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, Q4_FILE)
    if os.path.exists(dst):
        os.remove(dst)
    emit = _recorded("quantize", os.path.join(out_dir, time.strftime("%Y%m%d-%H%M%S")), emit)
    emit({"kind": "header", "op": "quantize", "device": le._device()[0].replace("this laptop (", "").rstrip(")"),
          "llama_build": llama_build(), "recorded_at": time.strftime("%Y-%m-%d %H:%M"),
          "command": f"llama-quantize --pure {BF16_FILE} {Q4_FILE} Q4_0"})
    emit({"kind": "phase", "phase": "hashing", "file": BF16_FILE})
    t0 = time.time()
    src_sha = le._sha256(src)
    emit({"kind": "input", "file": BF16_FILE, "bytes": os.path.getsize(src), "sha256": src_sha,
          "hash_s": time.time() - t0, "cluster_sha256": cluster_src_sha, "match": src_sha == cluster_src_sha})
    t0 = time.time()
    p = subprocess.Popen([QUANTIZE, "--pure", src, dst, "Q4_0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    pat = re.compile(r"^\[\s*(\d+)/\s*(\d+)\]\s+(\S+).*?type =\s*(\w+)(?:, converting to (\w+))?")
    try:
        for line in p.stdout:
            if cancel.is_set():
                raise Cancelled()
            m = pat.match(line)
            if m:
                i, n = int(m.group(1)), int(m.group(2))
                emit({"kind": "progress", "i": i, "n": n, "tensor": m.group(3), "from": m.group(4),
                      "to": m.group(5) or m.group(4)})
        if p.wait() != 0:
            raise RuntimeError(f"llama-quantize exited with {p.returncode}")
    finally:
        if p.poll() is None:
            p.kill()
    seconds = time.time() - t0
    emit({"kind": "phase", "phase": "hashing", "file": Q4_FILE})
    digest = le._sha256(dst)
    emit({"kind": "output", "file": Q4_FILE, "bytes": os.path.getsize(dst), "sha256": digest, "seconds": seconds,
          "path": os.path.relpath(dst, ROOT)})
    emit({"kind": "compare", "cluster_file": f"/scratch/cmpe295-bertin/models/{Q4_FILE}", "cluster_sha256": cluster_sha,
          "match": digest == cluster_sha})
    emit({"kind": "done"})


# ---------------------------------------------------------------- one fresh process per live operation
EV = "@@EV "


def live_in_child(op: str, emit: Callable[[dict], None], cancel: threading.Event) -> None:
    """Run a live operation in a new Python process, as live_episode.py and the cluster's jobs do. bfcl's tool
    executor keeps each task's tool instances in module globals keyed by the run id, so a second run of the same
    spec in one process would start from the first run's final state (logged out, order counter moved on).
    Closing the page sends the child SIGTERM, which it turns into KeyboardInterrupt: its `with LlamaServer` block
    then stops llama-server. (Not SIGINT: a server started in the background inherits SIGINT as ignored.)"""
    import signal
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--emit", op], stdout=subprocess.PIPE,
                         text=True, bufsize=1, cwd=ROOT)

    def watch() -> None:
        while p.poll() is None:
            if cancel.wait(0.3):
                p.send_signal(signal.SIGTERM)
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
                return

    threading.Thread(target=watch, daemon=True).start()
    errored = False
    for line in p.stdout:
        if line.startswith(EV):
            ev = json.loads(line[len(EV):])
            errored |= ev["kind"] == "error"
            emit(ev)
    p.wait()
    if cancel.is_set():
        raise Cancelled()
    if p.returncode != 0 and not errored:
        raise RuntimeError(f"the live run's process exited with code {p.returncode}")


def _emit_main(op: str) -> None:
    """Child side of live_in_child: events go to stdout, one per line, after a marker (other output is ignored)."""
    import signal

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)

    def out(ev: dict) -> None:
        sys.stdout.write(EV + json.dumps(ev, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    try:
        live_quantize(out, threading.Event()) if op == "quantize" else live_episodes(op, out, threading.Event())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        out({"kind": "error", "message": f"{type(e).__name__}: {e}"[:300]})
        sys.exit(1)


# ---------------------------------------------------------------- the stream the server sends
def decorator(op: str, mode: str, cl: Optional[dict] = None) -> Callable[[dict], dict]:
    """What the screen gets on top of a run's own events: the mode, the task, the cluster's step at the same point,
    and no timing or token counts for a repair run. Used for the stream and for runs read back from the history."""
    import history
    cl = cl if cl is not None else (cluster_runs() if op != "quantize" else {})
    state: dict = {}
    steps: dict = {}

    def dec(ev: dict) -> dict:
        ev["mode"] = mode
        if ev["kind"] == "header":
            ev["task_info"] = task_info() if op != "quantize" else None
            ev["cluster_verdicts"] = {k: v["verdict"] for k, v in cl.items()}
        if ev["kind"] == "step":
            steps.setdefault(ev["config"], []).append({k: ev.get(k) for k in ("turn", "step", "prompt_tokens_sha256", "raw_text")})
            ev = with_cluster(ev, cl, state)
        if ev["kind"] == "episode":
            # the episode's fingerprint, and (token probabilities) the same run's fingerprint without them
            ev["fingerprint"] = history.fingerprint(steps.get(ev["config"], []))
            if op == "confidence":
                ev["reference_fingerprint"] = history.rehearsal_fingerprint("break", ev["config"])
        if ev["kind"] == "episode" and ev["config"] in cl:
            ev["cluster_verdict"] = cl[ev["config"]]["verdict"]
        if op == "repair" and ev["kind"] in ("step", "config", "episode"):
            ev = strip_cost(ev)
        return ev
    return dec


def stream(op: str, mode: str, cancel: threading.Event) -> Iterator[dict]:
    """Events for one operation, live or replayed, with the comparison to the cluster attached. Runs the live
    operation in a worker thread so the server can notice a closed browser between events."""
    import queue
    q: "queue.Queue" = queue.Queue()
    dec = decorator(op, mode)

    def emit(ev: dict) -> None:
        q.put(dec(ev))

    def work() -> None:
        try:
            if mode == "live":
                live_in_child(op, emit, cancel)
            else:
                replay(op, emit, cancel)
        except Cancelled:
            pass
        except Exception as e:     # on screen: one readable line, and the replay offered
            q.put({"kind": "error", "mode": mode, "message": f"{type(e).__name__}: {e}"[:300]})
        finally:
            q.put(None)

    t = threading.Thread(target=work, daemon=True)
    t.start()
    while True:
        ev = q.get()
        if ev is None:
            break
        yield ev
    t.join(timeout=30)


# ---------------------------------------------------------------- replay
def normalize(op: str, ev: dict) -> dict:
    """Files from live_episode.py (the terminal demo's rehearsal) carry labels instead of configuration keys and
    their own header; bring them to this module's events."""
    if "label" in ev and "config" not in ev:
        ev["config"] = LABEL_TO_KEY[ev.pop("label")]
    if ev["kind"] == "header" and "configs" not in ev and op != "quantize":
        ev = {"kind": "header", "op": op, "device": ev["device"].replace("this laptop (", "").rstrip(")"),
              "gpu": ev["gpu"], "llama_build": ev["llama_build"], "task": ev["task"], "benchmark": ev["benchmark"],
              "seed": ev["seed"], "decoding": ev["decoding"], "recorded_at": ev["recorded_at"],
              "configs": [{"config": k, "label": CONFIGS[k]["label"], "experiment": CONFIGS[k]["experiment"]}
                          for k in OPERATIONS[op]]}
    return ev


def replay(op: str, emit: Callable[[dict], None], cancel: threading.Event) -> None:
    """Replay a saved run with its own pacing (the recorded seconds per step for 'break'; a fixed pace where
    timing is not shown). Old files from live_episode.py carry labels instead of configuration keys."""
    path = REHEARSAL[op]
    if not os.path.exists(path):
        raise FileNotFoundError(f"no rehearsal file {os.path.relpath(path, ROOT)}")
    last_t = None
    for line in open(path):
        if cancel.is_set():
            raise Cancelled()
        if not line.strip():
            continue
        ev = normalize(op, json.loads(line))
        if ev["kind"] == "done":            # emitted once, below
            continue
        kind = ev["kind"]
        if op == "quantize":
            t = ev.pop("t", None)
            if t is not None and last_t is not None:
                time.sleep(min(2.0, max(0.0, t - last_t)))
            last_t = t
            emit(ev)
            continue
        if kind == "config":
            emit({"kind": "phase", "config": ev["config"], "phase": "loading", "model_file": ev.get("model_file")})
            time.sleep(min(2.0, ev.get("load_s", 1.0)))
        if kind == "step":
            emit({"kind": "phase", "config": ev["config"], "phase": "generating"})
            time.sleep(min(3.0, ev["latency_ms"] / 1000) if ev.get("latency_ms") else 0.9)
        emit(ev)
    emit({"kind": "done"})


# ---------------------------------------------------------------- save a rehearsal
def save(op: str, path: str) -> None:
    cancel = threading.Event()
    t0 = time.time()
    with open(path, "w") as f:
        def emit(ev: dict) -> None:
            if op == "quantize":
                ev["t"] = round(time.time() - t0, 3)
            if op == "repair" and ev["kind"] in ("step", "config", "episode"):
                ev = strip_cost(ev)          # no repair-vs-Q4_0 cost in any file either
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            f.flush()
            print(ev["kind"], ev.get("config", ""), ev.get("turn", ""), ev.get("step", ""), ev.get("failure_class", ""),
                  ev.get("valid", ""), ev.get("error_type", ""), ev.get("match", ""))
        live_quantize(emit, cancel) if op == "quantize" else live_episodes(op, emit, cancel)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", nargs=2, metavar=("OP", "JSONL"), help="run OP live and save it for replay")
    ap.add_argument("--write-task", action="store_true", help="write the recorded task excerpt from bfcl-eval")
    ap.add_argument("--emit", choices=["quantize", "break", "repair", "confidence"], help=argparse.SUPPRESS)  # child
    a = ap.parse_args()
    if a.emit:
        _emit_main(a.emit)
        return
    if a.write_task:
        write_task_excerpt()
    if a.save:
        save(*a.save)


if __name__ == "__main__":
    main()
