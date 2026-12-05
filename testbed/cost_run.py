"""C4 cost runs (H4 / RQ4; docs/m3_c4_plan.md §3): every configuration of one model on one backend, run as blocks
on an exclusively allocated node, in interleaved repetitions.

    python -m testbed.cost_run +experiment=c4_cuda_qwen3_0p6b dry_run=true         # blocks and orders, run nothing
    python -m testbed.cost_run +experiment=c4_cuda_qwen3_0p6b                       # write the exclusive Slurm job
    python -m testbed.cost_run +experiment=c4_cuda_qwen3_0p6b local=true            # run (inside that job)
    python -m testbed.cost_run +experiment=c4_cuda_qwen3_0p6b c4.collect=true       # tables for analysis/rq4_tests.py
    python -m testbed.cost_run +experiment=c4_pilot_qwen3_0p6b local=true backend=cpu limit=2   # smoke test: first 2
                                                     # tasks only; their own directory (the spec list's hash differs)

Block (plan §3.3): start the server (R2c: both copies), one short warm-up request per server (discarded), the
configuration's 20 cost-set episodes in the task list's order, a 30 s idle window (GPU power, CUDA only), the
servers' memory peaks, stop. Repetition r = 1..R runs every configuration once, in the order that
random.Random(order_seed + r) gives the sorted configuration labels (plan §3.4).

Layout under <out_root>/<experiment>/<experiment hash>/:
    specs.jsonl, manifests/, server_logs/, block_logs/<job>.jsonl (every block start and end, append-only; one file
    per job, since jobs on two nodes may share the directory and appends over the shared file system can interleave)
    rep_<r>/order.json                       the repetition's block order
    rep_<r>/episodes/, rep_<r>/steps/        as testbed.run, one folder per repetition (same spec, same run_id)
    rep_<r>/blocks/<block key>.json          block record, written when the block ends; a block is done iff it exists
A block cut by walltime runs again on resume (fresh servers and warm-up), skipping its finished episodes; its record
counts the starts. Uses testbed.run's planning and the same server, backend and runner code; run_local is unchanged.
"""
from __future__ import annotations

import glob
import json
import os
import platform
import random
import signal
import sys
import time
import traceback
from contextlib import ExitStack
from typing import Optional

import hydra
from omegaconf import DictConfig, OmegaConf

from . import prompt_formats
from . import registry as reg
from .backends import Backend, LlamaServer, RoutingBackend, ServerConfig
from .grammar import grammars_for
from .logger import MAX_INFRA_ATTEMPTS, StepLogger, record_retry, retry_count
from .profiler import GpuMeter, ServerMeter, idle_power
from .run import REPO, _NullMeter, _abs, _cpu_info, _plan, _try_lock, load_task_ids_file
from .runner import run_episode
from .spec import canonical_json, sha256_text

COST_SET = "results/m3/c4_cost_set.json"
COST_SET_SHA256 = "86ed33390a241961262ebfa3e2a3197d6732b7b0a5d48d51ca663c4ddf8e8c8e"   # sha256_of_ids, drawn 2026-11-30
HOLDOUT = "results/m3/holdout_tasks_bfcl.json"

# (variant, repair, constraint) -> the configuration names of the RQ2/RQ4 analyses (analysis/rq2_tests.py, rq4_tests.py)
LABELS = {
    ("bf16", "none", "none"): "BF16",
    ("q4_0", "none", "none"): "Q4_0",
    ("q4_k_m", "none", "none"): "Q4_K_M",
    ("iq4_xs", "none", "none"): "IQ4_XS",
    ("q4_0", "r1", "free"): "R1",
    ("q5_0", "r2", "none"): "Q5_0",
    ("q6_k", "r2", "none"): "Q6_K",
    ("q8_0", "r2", "none"): "Q8_0",
    ("r2b", "r2", "none"): "R2b",
    ("r2c_tool", "r2", "none"): "R2c",
    ("r3_qad_kl", "r3", "none"): "QAD-KL",
    ("r3_qad_klce", "r3", "none"): "QAD-KL+CE",
    ("r3_ctrl", "r3", "none"): "train-longer",
}


def label(spec) -> str:
    try:
        return LABELS[(spec.variant, spec.repair, spec.constraint)]
    except KeyError:
        raise ValueError(f"no C4 label for {spec.variant}/{spec.repair}/{spec.constraint}") from None


def block_key(spec) -> str:
    """One block = one configuration over the whole task list. RunSpec.config_key also hashes the benchmark, which
    would split a configuration into one group per BFCL category, so the block key leaves it out."""
    c = spec.content()
    for k in ("task_id", "seed", "benchmark"):
        c.pop(k)
    return sha256_text(canonical_json(c))[:12]


def groups(specs) -> dict[str, list]:
    """block key -> its specs, in the experiment's order (the task list's order)."""
    g: dict[str, list] = {}
    for s in specs:
        g.setdefault(block_key(s), []).append(s)
    return g


def block_order(g: dict[str, list], rep: int, seed: int) -> list[str]:
    """The configurations' order in repetition ``rep``: sorted by (label, backend), then shuffled with
    random.Random(seed + rep), so the order depends only on the configuration list and the repetition."""
    keys = sorted(g, key=lambda k: (label(g[k][0]), g[k][0].backend))
    random.Random(seed + rep).shuffle(keys)
    return keys


def check_task_list(exp: dict, c4: dict) -> None:
    """Confirmatory C4 runs only on the registered cost set; the pilot never on it, nor on any holdout task."""
    path = exp.get("task_ids_file") or ""
    if c4.get("confirmatory"):
        if os.path.normpath(path) != os.path.normpath(COST_SET):
            sys.exit(f"confirmatory C4 runs use {COST_SET}, not {path!r}")
        got = json.load(open(_abs(path)))["sha256_of_ids"]
        if got != COST_SET_SHA256:
            sys.exit(f"{COST_SET}: sha256_of_ids {got} is not the registered cost set {COST_SET_SHA256}")
        return
    if os.path.normpath(path) == os.path.normpath(COST_SET):
        sys.exit("a non-confirmatory C4 run (the pilot) must not use the cost set")
    if path:
        holdout = {t for v in load_task_ids_file(_abs(HOLDOUT)).values() for t in v}
        mine = {t for v in load_task_ids_file(_abs(path)).values() for t in v}
        if mine & holdout:
            sys.exit(f"{path}: {len(mine & holdout)} task(s) are in the confirmatory holdout")


def _server_cfg(cfg, s0, variant: str, model_files: dict, binaries: dict) -> ServerConfig:
    return ServerConfig(binary=binaries[s0.backend], model_path=model_files[variant], backend=s0.backend,
                        ctx=int(s0.server.get("ctx", 40960)),
                        threads=cfg.cpu_threads if s0.backend == "cpu" else None)


def warm_up(backends: list, tools: list[dict], grammar: Optional[str], n_predict: int) -> list[float]:
    """One short request per server, discarded (plan §3.3), with the block's grammar so R1's setup path is warm."""
    out = []
    for be in backends:
        w = Backend(be.server, {**be.decoding, "n_predict": int(n_predict)}, thinking=be.thinking, fmt=be.fmt)
        t0 = time.time()
        w.generate([{"role": "user", "content": "Hello"}], tools, constraint=grammar, seed=0)
        out.append(round((time.time() - t0) * 1000, 1))
    return out


def run_block(cfg, c4: dict, group: list, rep: int, index: int, rep_dir: str, root: str, tasks: dict,
              model_files: dict, binaries: dict) -> dict:
    s0 = group[0]
    key = block_key(s0)
    fmt = prompt_formats.for_model(s0.model)
    gfn = grammars_for(fmt.syntax, think_prefix=fmt.raw_prefix == "<think>")[s0.constraint]
    route = s0.server.get("route")
    variants = [s0.variant] + ([route["high"]] if route else [])
    rec = {"rep": rep, "index": index, "block_key": key, "label": label(s0), "model": s0.model,
           "backend": s0.backend, "variants": variants, "node": platform.node(),
           "job": os.environ.get("SLURM_JOB_ID"), "restart": int(os.environ.get("SLURM_RESTART_COUNT") or 0),
           "cpu_threads": cfg.cpu_threads if s0.backend == "cpu" else None, "cpu_model": _cpu_info(cfg)["model"],
           "file_bytes": sum(os.path.getsize(model_files[v]) for v in variants),
           "start": time.time(), "episodes_run": 0, "episodes_failed": 0, "node_jobs_start": node_jobs()}
    _log_block(root, {**rec, "event": "start"})
    logs = os.path.join(root, "server_logs")
    os.makedirs(logs, exist_ok=True)
    with ExitStack() as st:
        servers = [st.enter_context(LlamaServer(_server_cfg(cfg, s0, v, model_files, binaries),
                                                log_path=os.path.join(logs, f"rep{rep:02d}_{key}{'' if i == 0 else '.high'}.log")))
                   for i, v in enumerate(variants)]
        bes = [Backend(srv, s0.decoding, thinking=s0.thinking, fmt=fmt) for srv in servers]
        be = (RoutingBackend(bes[0], bes[1], s0.variant, route["high"], route.get("policy", "tool_call"))
              if route else bes[0])
        meter = st.enter_context(ServerMeter([srv.proc.pid for srv in servers], gpu=s0.backend == "cuda"))
        first = tasks[(s0.benchmark, s0.task_id)]
        rec["warmup_ms"] = warm_up(bes, first.tools, gfn(first.tools) if gfn else None,
                                   int(c4.get("warmup_tokens", 16)))
        for s in group:
            if os.path.exists(os.path.join(rep_dir, "episodes", f"{s.run_id}.json")):
                continue
            if retry_count(rep_dir, s.run_id) >= MAX_INFRA_ATTEMPTS:
                continue
            log = StepLogger(rep_dir, s.run_id)
            try:
                with GpuMeter() if s.backend == "cuda" else _NullMeter() as m:
                    ep = run_episode(s, tasks[(s.benchmark, s.task_id)], be, gfn, log)
                ep.energy_j, ep.peak_gpu_mib = m.energy_j, m.peak_mib
                ep.infra_retries = retry_count(rep_dir, s.run_id)
                log.finish(ep)
                rec["episodes_run"] += 1
                print(f"  rep {rep} {rec['label']} {s.task_id}: steps={ep.n_steps} {ep.wall_s:.1f}s", flush=True)
            except KeyboardInterrupt:
                log.abort()
                raise
            except Exception as e:
                log.abort()
                record_retry(rep_dir, s.run_id, e)
                rec["episodes_failed"] += 1
                print(f"  rep {rep} {rec['label']} {s.task_id} FAILED (retried on resume)\n"
                      + traceback.format_exc(limit=3), flush=True)
        idle_s = float(c4.get("idle_s", 30))
        rec["idle"] = idle_power(idle_s) if (s0.backend == "cuda" and idle_s > 0) else None
        rec["memory"] = meter.peaks()                       # before the servers stop (ExitStack unwinds after)
        if route:
            rec["r2c_counts"] = dict(be.counts)
    rec["end"] = time.time()
    rec["node_jobs_end"] = node_jobs()
    rec["starts"] = sum(1 for x in read_block_logs(root)                             # 1 unless cut and resumed
                        if x.get("event") == "start" and x["rep"] == rep and x["block_key"] == key)
    return rec


def node_jobs(run=None) -> Optional[list[str]]:
    """Other Slurm jobs on this node ("jobid|user|cpus|gres"), recorded at each block's start and end. Every partition
    of the CoE cluster oversubscribes (OverSubscribe=FORCE:4) and the GPU partitions cap a job at 56 of an A100 node's
    64 CPUs, so an exclusive node cannot be requested; this record shows whether a block shared its node.
    None outside Slurm or when squeue fails."""
    import subprocess
    job, node = os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME") or platform.node().split(".")[0]
    if not job:
        return None
    run = run or (lambda argv: subprocess.run(argv, capture_output=True, text=True, timeout=30).stdout)
    try:
        out = run(["squeue", "-h", "-w", node, "-o", "%A|%u|%C|%b"])
    except Exception:
        return None
    mine = {job, os.environ.get("SLURM_ARRAY_JOB_ID", "")}
    return [l.strip() for l in out.splitlines() if l.strip() and l.split("|")[0] not in mine]


def _write_specs(root: str, specs: list) -> None:
    p = os.path.join(root, "specs.jsonl")
    with open(p + ".part", "w") as f:
        for s in specs:
            f.write(json.dumps({"run_id": s.run_id, "config_key": s.config_key, **s.content()}) + "\n")
    os.replace(p + ".part", p)


def read_block_logs(root: str) -> list[dict]:
    """Every job's block log (and the single blocks.jsonl of runs before 2026-11-30 evening)."""
    paths = sorted(glob.glob(os.path.join(root, "block_logs", "*.jsonl"))) + [os.path.join(root, "blocks.jsonl")]
    return [x for p in paths for x in _read_jsonl(p)]


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:                          # a line cut by a kill mid-write
                pass
    return out


def _log_block(root: str, row: dict) -> None:
    d = os.path.join(root, "block_logs")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{os.environ.get('SLURM_JOB_ID') or platform.node() + '-' + str(os.getpid())}.jsonl"),
              "a") as f:
        f.write(json.dumps(row) + "\n")


def run_blocks(cfg, c4: dict, root: str, specs: list, tasks: dict, model_files: dict, binaries: dict,
               reps: list[int]) -> int:
    """Run every pending block of the given repetitions; returns the number of blocks finished in this call."""
    g = groups(specs)
    n = 0
    for rep in reps:
        rep_dir = os.path.join(root, f"rep_{rep:02d}")
        os.makedirs(os.path.join(rep_dir, "blocks"), exist_ok=True)
        order = block_order(g, rep, int(c4.get("order_seed", 295)))
        op = os.path.join(rep_dir, "order.json")
        if not os.path.exists(op):
            reg.atomic_json(op, {"rep": rep, "seed": int(c4.get("order_seed", 295)) + rep,
                                 "order": [{"block_key": k, "label": label(g[k][0]), "backend": g[k][0].backend}
                                           for k in order]})
        for i, key in enumerate(order):
            done = os.path.join(rep_dir, "blocks", f"{key}.json")
            if os.path.exists(done):
                continue
            lock = _try_lock(os.path.join(root, "locks", f"rep{rep:02d}_{key}.lock"))
            if lock is None:
                print(f"[rep {rep} {key}] held by another process; skipping", flush=True)
                continue
            try:
                print(f"[rep {rep} block {i + 1}/{len(order)}] {label(g[key][0])}/{g[key][0].backend}", flush=True)
                try:
                    rec = run_block(cfg, c4, g[key], rep, i, rep_dir, root, tasks, model_files, binaries)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as e:                  # a server that will not start: leave the block pending
                    _log_block(root, {"event": "error", "rep": rep, "index": i, "block_key": key,
                                      "error": f"{type(e).__name__}: {str(e)[:300]}", "time": time.time()})
                    print(f"  block failed: {e}; it stays pending", flush=True)
                    continue
                finished = all(os.path.exists(os.path.join(rep_dir, "episodes", f"{s.run_id}.json"))
                               or retry_count(rep_dir, s.run_id) >= MAX_INFRA_ATTEMPTS for s in g[key])
                _log_block(root, {**rec, "event": "end", "complete": finished})
                if finished:
                    reg.atomic_json(done, rec)
                    n += 1
            finally:
                lock.close()
    return n


# ---------------------------------------------------------------- tables for analysis/rq4_tests.py
def collect(root: str, specs: list) -> tuple[list[dict], list[dict]]:
    """Step rows (rq4_tests.STEP_COLUMNS plus detail) and memory rows (one per model, configuration and backend)."""
    by_id = {s.run_id: s for s in specs}
    steps, mem = [], {}
    for rep_dir in sorted(glob.glob(os.path.join(root, "rep_*"))):
        rep = int(os.path.basename(rep_dir).split("_")[1])
        blocks = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(rep_dir, "blocks", "*.json"))}
        for bk, b in blocks.items():
            m = b.get("memory") or {}
            resident = m.get("gpu_bytes_total") if b["backend"] == "cuda" else m.get("rss_hwm_bytes_total")
            k = (b["model"], b["label"], b["backend"])
            row = mem.setdefault(k, {"model": k[0], "config": k[1], "backend": k[2], "file_bytes": b["file_bytes"],
                                     "resident_peak_bytes": None, "host_rss_peak_bytes": None, "blocks": 0})
            row["blocks"] += 1
            if resident is not None:
                row["resident_peak_bytes"] = max(row["resident_peak_bytes"] or 0, resident)
            if m.get("rss_hwm_bytes_total") is not None:
                row["host_rss_peak_bytes"] = max(row["host_rss_peak_bytes"] or 0, m["rss_hwm_bytes_total"])
        for ep_path in sorted(glob.glob(os.path.join(rep_dir, "episodes", "*.json"))):
            ep = json.load(open(ep_path))
            s = by_id.get(ep["run_id"])
            if s is None:
                continue
            b = blocks.get(block_key(s), {})
            high = (s.server.get("route") or {}).get("high")
            e_step = (ep["energy_j"] / ep["n_steps"]) if (ep.get("energy_j") is not None and ep["n_steps"]) else None
            for row in _read_jsonl(os.path.join(rep_dir, "steps", f"{s.run_id}.jsonl")):
                extra = None
                if high:                                    # R2c: probe prefill + the high copy's re-prefill
                    extra = int(row.get("probe_prompt_tokens") or 0) + (
                        int(row["prompt_tokens"]) if row.get("served_by") == high else 0)
                steps.append({"model": s.model, "config": label(s), "backend": s.backend, "task_id": s.task_id,
                              "rep": rep, "decode_ms": row["decode_ms"], "completion_tokens": row["completion_tokens"],
                              "latency_ms": row["latency_ms"], "prompt_tokens": row["prompt_tokens"],
                              "server_prompt_ms": row.get("ttft_ms"), "served_by": row.get("served_by", ""),
                              "extra_tokens": extra, "energy_j": e_step, "block": b.get("index"),
                              "run_id": s.run_id, "turn": row["turn"], "step": row["step"],
                              "episode_wall_s": ep["wall_s"], "benchmark": s.benchmark})
    return steps, sorted(mem.values(), key=lambda r: (r["model"], r["backend"], r["config"]))


def pilot_summary(steps: list[dict], mem: list[dict], blocks: list[dict]) -> dict:
    """What the pilot is for (plan §7): episode wall time per backend and model, the CPU/CUDA speedup, block
    overheads, and whether every metric is recorded. No configuration-vs-configuration ratio is reported."""
    import pandas as pd
    out: dict = {"what": "C4 pilot check: timing for the CPU-scope decision and metric coverage; no repair "
                         "comparison is reported"}
    if not steps:
        return {**out, "steps": 0}
    df = pd.DataFrame(steps)
    ep = df.groupby(["model", "backend", "run_id", "rep"])["episode_wall_s"].first().reset_index()
    out["episode_wall_s"] = {f"{m}/{be}": {"episodes": int(len(x)), "median": float(x.median()),
                                           "mean": float(x.mean()), "total_h": float(x.sum() / 3600)}
                             for (m, be), x in ep.groupby(["model", "backend"])["episode_wall_s"]}
    med = ep.groupby("backend")["episode_wall_s"].median()
    if {"cpu", "cuda"} <= set(med.index):
        out["cpu_over_cuda_median_episode_wall"] = float(med["cpu"] / med["cuda"])
    def cov(col, sub=df):
        return float(sub[col].notna().mean()) if len(sub) else None
    out["coverage"] = {
        "decode_ms": cov("decode_ms"), "latency_ms": cov("latency_ms"),
        "completion_tokens_gt0": float((df["completion_tokens"] > 0).mean()),
        "energy_j_cuda": cov("energy_j", df[df.backend == "cuda"]),
        "extra_tokens_r2c": cov("extra_tokens", df[df.config == "R2c"]),
        "resident_memory": {f"{r['model']}/{r['config']}/{r['backend']}": r["resident_peak_bytes"] is not None
                            for r in mem},
    }
    ends = [b for b in blocks if b.get("event") == "end"]
    out["blocks"] = {"ended": len(ends), "complete": sum(1 for b in ends if b.get("complete")),
                     "warmup_ms": [w for b in ends for w in (b.get("warmup_ms") or [])],
                     "idle_power_w": [b["idle"]["mean_w"] for b in ends if b.get("idle")],
                     "wall_s": [round(b["end"] - b["start"], 1) for b in ends],
                     "shared_node": sum(1 for b in ends if (b.get("node_jobs_start") or b.get("node_jobs_end")))}
    return out


# ---------------------------------------------------------------- Slurm
def write_slurm(cfg, c4: dict, root: str, exp_name: str, backend: str) -> list[str]:
    """One job per experiment, or one per entry of ``c4.rep_groups`` (e.g. Qwen3-1.7B on CPU: repetitions 1-5 and
    6-10 on two identical nodes). Every repetition still runs all configurations, interleaved, on one node."""
    groups_ = c4.get("rep_groups") or [None]
    return [_write_one_slurm(cfg, c4, root, exp_name, backend, g) for g in groups_]


def _write_one_slurm(cfg, c4: dict, root: str, exp_name: str, backend: str, reps: Optional[list]) -> str:
    sb = cfg.slurm
    cuda = backend == "cuda"
    n = int(c4.get("cpu_threads", 28))
    threads = ("" if cuda else
               f"export TESTBED_CPU_THREADS={n}   # fixed on every node: llama.cpp's greedy output depends on the thread count\n"
               "CORES=$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)\n"
               f'[ "$CORES" -ge {n} ] || {{ echo "$(hostname) has $CORES physical cores, the C4 CPU arm needs {n}"; exit 1; }}')
    extra = f"backend={backend}" if cfg.backend else ""
    tag = ""
    if reps:
        extra += f" 'c4.only_reps=[{','.join(str(int(r)) for r in reps)}]'"
        tag = f"_reps{min(reps)}-{max(reps)}"
    if cuda:   # all GPUs of the node (no other GPU job fits), the partition's CPU cap, one GPU used
        alloc = [f"#SBATCH --gres={c4.get('gres_gpu', 'gpu:a100:4')}", f"#SBATCH -c {int(c4.get('cpus_cuda', 56))}"]
        visible = ('export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}   '
                   '# one GPU; the node\'s others stay allocated and idle')
    else:
        alloc, visible = ["#SBATCH --exclusive"], ""
    out = os.path.join(root, f"c4_{backend}{tag}.sbatch")
    logdir = os.path.join(root, "slurm_logs")
    os.makedirs(logdir, exist_ok=True)
    with open(out, "w") as f:
        f.write(open(os.path.join(REPO, "slurm", "c4.sbatch.tmpl")).read().format(
            job=f"c4-{exp_name}{tag}"[:40], partition=sb.partition_gpu if cuda else sb.get("partition_cpu_long", "cpuqs"),
            alloc_lines="\n".join(alloc), visible_line=visible,
            exclude_line=f"#SBATCH --exclude={c4['exclude']}" if (cuda and c4.get("exclude")) else "",
            time=c4.get(f"time_{backend}", sb.time), logdir=logdir, repo=REPO,
            account_line=f"#SBATCH -A {sb.account}" if sb.account else "",
            out_root=_abs(cfg.paths.out_root), threads_line=threads, experiment=exp_name, extra=extra,
            max_requeue=sb.get("max_requeue", 5)))
    print(f"wrote {out}")
    if cfg.submit:
        import subprocess
        jid = subprocess.run(["sbatch", "--parsable", out], capture_output=True, text=True, check=True).stdout.strip()
        print(f"submitted {jid}")
    return out


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    if "experiment" not in cfg or "c4" not in cfg:
        sys.exit("choose a C4 experiment: +experiment=c4_cuda_qwen3_0p6b")
    c4 = OmegaConf.to_container(cfg.c4, resolve=True)
    exp, model, _, _, specs, model_files, binaries = _plan(cfg)
    check_task_list(exp, c4)
    if cfg.limit:                                       # smoke test: the first N tasks of the list, own directory
        if c4.get("confirmatory"):
            sys.exit("limit= is for smoke tests of a non-confirmatory experiment")
        keep = list(dict.fromkeys((s.benchmark, s.task_id) for s in specs))[: int(cfg.limit)]
        specs = [s for s in specs if (s.benchmark, s.task_id) in set(keep)]
    root = os.path.join(_abs(cfg.paths.out_root), exp["name"], reg.experiment_hash(specs))
    os.makedirs(root, exist_ok=True)
    _write_specs(root, specs)
    if cfg.backend:
        specs = [s for s in specs if s.backend == cfg.backend]
    g = groups(specs)
    reps = list(c4.get("only_reps") or range(1, int(c4["reps"]) + 1))
    done = {r: len(glob.glob(os.path.join(root, f"rep_{r:02d}", "blocks", "*.json"))) for r in reps}
    print(f"C4 {exp['name']}: {len(g)} configurations x {len(specs) // max(len(g), 1)} tasks, repetitions {reps}"
          f" ({'confirmatory' if c4.get('confirmatory') else 'not confirmatory'})\n  dir: {root}")
    for k in block_order(g, reps[0], int(c4.get("order_seed", 295))):
        print(f"  {k}  {label(g[k][0]):<13} {g[k][0].variant:<12} {g[k][0].backend}")
    print("  blocks done per repetition:", done)

    if c4.get("collect"):
        steps, mem = collect(root, specs)
        import pandas as pd
        pd.DataFrame(steps).to_parquet(os.path.join(root, "c4_steps.parquet"), index=False)
        reg.atomic_json(os.path.join(root, "c4_memory.json"), mem)
        summ = pilot_summary(steps, mem, read_block_logs(root))
        reg.atomic_json(os.path.join(root, "c4_summary.json"), summ)
        print(f"wrote c4_steps.parquet ({len(steps)} steps), c4_memory.json, c4_summary.json in {root}")
        return
    if cfg.dry_run:
        return
    backends = sorted({s.backend for s in specs})
    if len(backends) != 1:
        sys.exit(f"one backend per C4 job (plan §3.4): add backend=cuda or backend=cpu (have {backends})")
    if not cfg.local:
        write_slurm(cfg, c4, root, exp["name"], backends[0])
        return
    if c4.get("confirmatory") and not c4.get("registered"):
        sys.exit("confirmatory C4 runs wait for the OSF update with the RQ4 claims (plan §1, §7); "
                 "set c4.registered to the filing date in the experiment file once it is filed")
    missing = [p for p in [model_files[v] for v in {s.variant for s in specs}]
               + [model_files[s.server['route']['high']] for s in specs if s.server.get("route")]
               + [binaries[b] for b in backends] if not os.path.exists(p)]
    if missing:
        sys.exit("missing files:\n  " + "\n  ".join(sorted(set(missing))))
    files = {v: model_files[v] for v in {s.variant for s in specs} | {s.server["route"]["high"] for s in specs
                                                                      if s.server.get("route")}}
    manifest = reg.build_manifest(specs, files, {b: binaries[b] for b in backends}, dict(model.get("sha256") or {}),
                                  hash_files=not cfg.skip_hash)
    manifest["c4"] = c4
    manifest["cpu"] = _cpu_info(cfg)                     # threads flag, logical CPUs, CPU model
    reg.atomic_json(os.path.join(root, "manifests", f"{backends[0]}-{platform.node()}-"
                                 f"{os.environ.get('SLURM_JOB_ID', os.getpid())}.json"), manifest)
    from .adapter import load_bfcl_multi_turn
    tasks = {}
    for bench in sorted({s.benchmark for s in specs}):
        ids = sorted({s.task_id for s in specs if s.benchmark == bench})
        tasks.update({(t.benchmark, t.id): t for t in load_bfcl_multi_turn(bench.removeprefix("bfcl_"), ids=ids)})
    t0 = time.time()
    n = total = run_blocks(cfg, c4, root, specs, tasks, model_files, binaries, reps)
    while n:          # blocks cut by a failed episode run again after the others, while that still makes progress
        pending = sum(1 for r in reps for k in groups(specs)
                      if not os.path.exists(os.path.join(root, f"rep_{r:02d}", "blocks", f"{k}.json")))
        if not pending:
            break
        n = run_blocks(cfg, c4, root, specs, tasks, model_files, binaries, reps)
        total += n
    print(f"finished {total} blocks in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
