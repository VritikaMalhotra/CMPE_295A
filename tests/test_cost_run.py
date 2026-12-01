"""C4 driver (testbed.cost_run) and profiler additions: block keys and order, task-list guards, the C4 experiment
files, and the whole chain driver -> collect -> analysis/rq4_tests.analyse on fake servers (no llama.cpp, no GPU)."""
import json
import os
import sys
import types

import pytest
from omegaconf import OmegaConf

from testbed import cost_run, registry as reg
from testbed.profiler import ServerMeter, idle_power, read_vm_hwm
from testbed.spec import EpisodeResult, GenerateResult, StepRow

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from analysis import rq4_tests  # noqa: E402

TOOL = {"name": "ls", "description": "List files.",
        "parameters": {"type": "dict", "properties": {"a": {"type": "boolean", "description": "all"}}, "required": []}}
GREEDY = {"temperature": 0.0, "top_k": 1}
BINS = {"cuda": "llama-server-cuda", "cpu": "llama-server-cpu"}


def _exp(model, entries, name="c4_test"):
    return {"name": name, "model": model, "benchmark": "bfcl_multi_turn_base", "thinking": False,
            "max_steps_per_turn": 20, "baselines": [e for e in entries if "repair" not in e], "baseline_seeds": [0],
            "repairs": [e for e in entries if "repair" in e], "repair_seeds": [0],
            "decoding": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "n_predict": 4096,
                         "cache_prompt": False},
            "server": {"ctx": 40960}, "extra_benchmarks": [{"name": "bfcl_multi_turn_miss_func"}]}


TASKS = {"bfcl_multi_turn_base": ["multi_turn_base_1", "multi_turn_base_4", "multi_turn_base_7"],
         "bfcl_multi_turn_miss_func": ["multi_turn_miss_func_2", "multi_turn_miss_func_5"]}
ENTRIES = [{"variant": "q4_0", "backend": "cuda", "decoding": GREEDY, "seeds": [0]},
           {"variant": "q4_0", "backend": "cpu", "decoding": GREEDY, "seeds": [0]},
           {"repair": "r1", "variant": "q4_0", "backend": "cuda", "constraint": "free", "decoding": GREEDY, "seeds": [0]},
           {"repair": "r2", "variant": "r2c_tool", "backend": "cuda", "constraint": "none", "decoding": GREEDY,
            "seeds": [0], "server": {"route": {"policy": "tool_call", "high": "q8_0"}}}]
for _v in ("r3_qad_kl", "r3_qad_klce"):
    for _b in ("cuda", "cpu"):
        ENTRIES.append({"repair": "r3", "variant": _v, "backend": _b, "constraint": "none", "decoding": GREEDY,
                        "seeds": [0]})


def _specs(model="qwen3-0.6b"):
    return reg.expand_all(_exp(model, ENTRIES), TASKS)


# ---------------------------------------------------------------- planning
def test_one_block_per_configuration_across_benchmarks():
    specs = _specs()
    g = cost_run.groups(specs)
    assert len(g) == len(ENTRIES)                                   # not one per BFCL category
    assert all(len(v) == 5 for v in g.values())                     # every task of the list
    assert len({s.config_key for s in specs}) == 2 * len(ENTRIES)   # config_key does split by benchmark


def test_block_order_is_a_seeded_permutation():
    g = cost_run.groups(_specs())
    o1, o1b, o2 = cost_run.block_order(g, 1, 295), cost_run.block_order(g, 1, 295), cost_run.block_order(g, 2, 295)
    assert o1 == o1b and sorted(o1) == sorted(g) and o1 != o2


def test_labels_cover_the_c4_files_and_the_rq4_claims():
    seen = set()
    for fn in sorted(os.listdir(os.path.join(REPO, "configs", "experiment"))):
        if not fn.startswith("c4_"):
            continue
        c = OmegaConf.to_container(OmegaConf.load(os.path.join(REPO, "configs", "experiment", fn)), resolve=True)
        e = c["experiment"]
        for b in e["baselines"] + e["repairs"]:
            seen.add(cost_run.LABELS[(b["variant"], b.get("repair", "none"), b.get("constraint", "none"))])
    for _, treat, base, _, _ in rq4_tests.CLAIMS:
        assert treat in seen and base in seen
    assert {"Q8_0", "R2c", "R1"} <= seen                            # the memory predictions


def test_c4_files_match_their_generator_and_scope():
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_c4_configs.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    def n_configs(fn):
        e = OmegaConf.load(os.path.join(REPO, "configs", "experiment", fn)).experiment
        return len(e.baselines) + len(e.repairs)
    exp_dir = os.path.join(REPO, "configs", "experiment")
    assert sum(n_configs(f) for f in os.listdir(exp_dir) if f.startswith("c4_cuda_")) == 51   # plan §2
    assert sum(n_configs(f) for f in os.listdir(exp_dir) if f.startswith("c4_cpu_")) == 21    # option C, plan §5


def test_task_list_guards(monkeypatch):
    monkeypatch.chdir(REPO)
    cost_run.check_task_list({"task_ids_file": cost_run.COST_SET}, {"confirmatory": True})
    cost_run.check_task_list({"task_ids_file": "results/m3/c4_pilot_tasks_dev.json"}, {"confirmatory": False})
    with pytest.raises(SystemExit):                                  # the pilot never on the cost set
        cost_run.check_task_list({"task_ids_file": cost_run.COST_SET}, {"confirmatory": False})
    with pytest.raises(SystemExit):                                  # nor on holdout tasks
        cost_run.check_task_list({"task_ids_file": cost_run.HOLDOUT}, {"confirmatory": False})
    with pytest.raises(SystemExit):                                  # confirmatory runs only on the cost set
        cost_run.check_task_list({"task_ids_file": "results/m3/c4_pilot_tasks_dev.json"}, {"confirmatory": True})


# ---------------------------------------------------------------- profiler additions
def test_vm_hwm(tmp_path):
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "status").write_text("Name:\tllama-server\nVmPeak:\t 900 kB\nVmHWM:\t  2048 kB\nVmRSS:\t 1000 kB\n")
    assert read_vm_hwm(42, str(tmp_path)) == 2048 * 1024
    assert read_vm_hwm(43, str(tmp_path)) is None


def _nvml(procs, energy=(1000, 31000)):
    m = types.ModuleType("pynvml")
    e = iter(energy)
    m.nvmlInit = lambda: None
    m.nvmlShutdown = lambda: None
    m.nvmlDeviceGetHandleByIndex = lambda i: ("h", i)
    m.nvmlDeviceGetHandleByUUID = lambda u: ("h", u)
    m.nvmlDeviceGetComputeRunningProcesses = lambda h: [types.SimpleNamespace(pid=p, usedGpuMemory=u) for p, u in procs]
    m.nvmlDeviceGetTotalEnergyConsumption = lambda h: next(e)
    return m


def test_server_meter_sums_both_r2c_servers(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pynvml", _nvml([(11, 3 << 30), (12, 5 << 30), (99, 1 << 30)]))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for pid, kb in ((11, 100), (12, 200)):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "status").write_text(f"VmHWM:\t{kb} kB\n")
    with ServerMeter([11, 12], gpu=True, period_s=0.01, proc_root=str(tmp_path)) as m:
        p = m.peaks()
    assert p["gpu_bytes_total"] == 8 << 30                          # another process (99) is not counted
    assert p["rss_hwm_bytes_total"] == 300 * 1024


def test_server_meter_unknown_gpu_memory_gives_no_total(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pynvml", _nvml([(11, None)]))  # driver cannot attribute memory
    with ServerMeter([11], gpu=True, period_s=0.01, proc_root=str(tmp_path)) as m:
        p = m.peaks()
    assert p["gpu_bytes_total"] is None and p["rss_hwm_bytes_total"] is None


def test_idle_power(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", _nvml([], energy=(1000, 31000)))
    r = idle_power(0.05)
    assert r["energy_j"] == 30.0 and r["mean_w"] > 0
    monkeypatch.setitem(sys.modules, "pynvml", None)
    assert idle_power(0.01) is None


# ---------------------------------------------------------------- driver -> collect -> rq4_tests, on fakes
FACTOR = {"q4_0": 1.0, "r2c_tool": 1.0, "r3_qad_kl": 1.01, "r3_qad_klce": 0.99, "q8_0": 1.6}   # decode ms per token, relative


class FakeServer:
    def __init__(self, cfg, log_path=None, startup_timeout_s=300):
        self.cfg = cfg
        self.proc = types.SimpleNamespace(pid=os.getpid())
        self.base = "http://fake"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeBackend:
    def __init__(self, server, decoding, thinking=False, fmt=None, timeout_s=900):
        from testbed import prompt_formats
        self.server, self.decoding, self.thinking = server, dict(decoding), thinking
        self.fmt = fmt or prompt_formats.QWEN3
        self.variant = os.path.basename(server.cfg.model_path)[:-5]
        self.n = 0

    def probe(self, messages, tools, constraint=None, seed=0):
        self.n += 1
        return ("<tool_call>" if self.n % 2 else "I"), 40, 1.0

    def generate(self, messages, tools, constraint=None, seed=0):
        tok = 20 + (2 if constraint else 0)
        ms_tok = 10.0 * FACTOR[self.variant] * (1.03 if self.server.cfg.backend == "cpu" else 1.0)
        ms_tok *= 1 + 0.002 * (len(messages) % 3)                    # a little spread between tasks
        return GenerateResult(text="", raw_text="ok", tool_calls=[], tool_call_blocks=0, prompt_tokens=300,
                              completion_tokens=tok, ttft_ms=5.0, decode_ms=ms_tok * tok,
                              latency_ms=ms_tok * tok + 20 + (6 if constraint else 0), stop_reason="eos",
                              grammar_used=bool(constraint))


def fake_run_episode(spec, task, be, gfn, log):
    grammar = gfn(task.tools) if gfn else None
    k = int(task.id.rsplit("_", 1)[1])
    for step in range(3):
        g = be.generate([{}] * (k + step), task.tools, constraint=grammar, seed=spec.seed)
        log(StepRow(run_id=spec.run_id, config_key=spec.config_key, task_id=spec.task_id, seed=spec.seed, turn=0,
                    step=step, variant=spec.variant, backend=spec.backend, repair=spec.repair,
                    constraint=spec.constraint, prompt_tokens=g.prompt_tokens, completion_tokens=g.completion_tokens,
                    ttft_ms=g.ttft_ms, decode_ms=g.decode_ms, latency_ms=g.latency_ms, stop_reason="eos",
                    raw_text="ok", n_tool_call_blocks=0, decoded_calls=[], execution_results=[], known_tools=True,
                    schema_errors=[], turn_has_ground_truth=True, is_last_step_of_turn=step == 2, forced_quit=False,
                    benchmark=spec.benchmark, served_by=g.served_by, probe_prompt_tokens=g.probe_prompt_tokens,
                    probe_ms=g.probe_ms))
    return EpisodeResult(run_id=spec.run_id, config_key=spec.config_key, task_id=spec.task_id, seed=spec.seed,
                         variant=spec.variant, backend=spec.backend, repair=spec.repair, constraint=spec.constraint,
                         valid=True, error_type="", n_turns=1, n_steps=3, forced_quit=False, wall_s=1.5)


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(cost_run, "LlamaServer", FakeServer)
    monkeypatch.setattr(cost_run, "Backend", FakeBackend)
    monkeypatch.setattr(cost_run, "run_episode", fake_run_episode)
    monkeypatch.setitem(sys.modules, "pynvml", None)                 # no GPU: energy and GPU memory stay None


def _tasks():
    from testbed.adapter import Task
    return {(b, t): Task(id=t, benchmark=b, turns=[], initial_config={}, involved_classes=[], tools=[TOOL],
                         ground_truth=[]) for b, ids in TASKS.items() for t in ids}


def _files(tmp_path):
    d = tmp_path / "models"
    d.mkdir(exist_ok=True)
    out = {}
    for v, size in (("q4_0", 400), ("q8_0", 760), ("r2c_tool", 400), ("r3_qad_kl", 400), ("r3_qad_klce", 400)):
        p = d / f"{v}.gguf"
        p.write_bytes(b"x" * size)
        out[v] = str(p)
    return out


def test_driver_to_rq4_analysis(fakes, tmp_path):
    cfg = OmegaConf.create({"cpu_threads": None})
    c4 = {"order_seed": 295, "idle_s": 0, "warmup_tokens": 4}
    steps, mem = [], []
    for model in rq4_tests.CORE_MODELS:
        specs = _specs(model)
        root = str(tmp_path / model)
        os.makedirs(root)
        n = cost_run.run_blocks(cfg, c4, root, specs, _tasks(), _files(tmp_path), BINS, [1, 2])
        assert n == 2 * len(ENTRIES)
        assert cost_run.run_blocks(cfg, c4, root, specs, _tasks(), _files(tmp_path), BINS, [1, 2]) == 0   # resumable
        order = json.load(open(os.path.join(root, "rep_01", "order.json")))["order"]
        assert len(order) == len(ENTRIES)
        st, me = cost_run.collect(root, specs)
        steps += st
        mem += me
    import pandas as pd
    df = pd.DataFrame(steps)
    assert set(rq4_tests.STEP_COLUMNS) <= set(df.columns)
    assert set(df.rep) == {1, 2} and set(df.config) == {"Q4_0", "R1", "R2c", "QAD-KL", "QAD-KL+CE"}
    r2c = df[df.config == "R2c"]
    assert (r2c.extra_tokens >= 40).all() and set(r2c.served_by) == {"q8_0", "r2c_tool"}
    assert df[df.config != "R2c"].extra_tokens.isna().all()
    m = {(r["model"], r["config"], r["backend"]): r for r in mem}
    assert m[("qwen3-0.6b", "R2c", "cuda")]["file_bytes"] == 400 + 760       # both copies count
    res = rq4_tests.analyse(df, pd.DataFrame(mem))
    claims = {c["id"]: c for c in res["claims"]}
    assert set(claims) == {1, 2, 3, 4, 5} and all(c["testable"] for c in claims.values())   # no label dropped
    assert all(c["verdict"] in ("no overhead shown", "no overhead not shown") for c in claims.values())
    assert claims[1]["ratio"] == pytest.approx(1.0, abs=0.01)
    assert claims[2]["ratio"] == pytest.approx(1.01, abs=0.01)
    r1tok = {x["backend"]: x for x in res["reported"]["r1_extra_tokens_proxy"]}
    assert r1tok["cuda"]["ratio"] == pytest.approx(22 / 20, abs=1e-6)


def test_cut_block_runs_again_with_fresh_servers(fakes, tmp_path, monkeypatch):
    cfg = OmegaConf.create({"cpu_threads": None})
    c4 = {"order_seed": 295, "idle_s": 0}
    specs = _specs()
    root = str(tmp_path / "run")
    os.makedirs(root)
    calls = {"n": 0}

    def flaky(spec, task, be, gfn, log):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("server crashed")
        return fake_run_episode(spec, task, be, gfn, log)

    monkeypatch.setattr(cost_run, "run_episode", flaky)
    first = cost_run.run_blocks(cfg, c4, root, specs, _tasks(), _files(tmp_path), BINS, [1])
    assert first == len(ENTRIES) - 1                                 # the block with the failed episode stays open
    assert cost_run.run_blocks(cfg, c4, root, specs, _tasks(), _files(tmp_path), BINS, [1]) == 1
    recs = [json.load(open(os.path.join(root, "rep_01", "blocks", f))) for f in os.listdir(os.path.join(root, "rep_01", "blocks"))]
    assert sorted(r["starts"] for r in recs)[-1] == 2 and sum(r["episodes_failed"] for r in recs) == 0


def test_confirmatory_runs_wait_for_the_osf_update(tmp_path):
    """c4_cuda_*/c4_cpu_* ship with c4.registered: null, so local=true stops before any server starts."""
    import subprocess
    env = {**os.environ, "TESTBED_OUT": str(tmp_path)}
    r = subprocess.run([sys.executable, "-m", "testbed.cost_run", "+experiment=c4_cuda_qwen3_0p6b", "local=true"],
                       cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "wait for the OSF update" in r.stderr
    assert not any((tmp_path / "c4_cuda_qwen3_0p6b").glob("*/rep_*"))


def test_node_jobs_lists_other_jobs_only(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "500")
    monkeypatch.setenv("SLURMD_NODENAME", "cs003")
    seen = {}
    def fake(argv):
        seen["argv"] = argv
        return "500|me|56|gres/gpu:a100:4\n612|someone|4|gres/gpu:a100:1\n"
    assert cost_run.node_jobs(fake) == ["612|someone|4|gres/gpu:a100:1"]
    assert seen["argv"][:4] == ["squeue", "-h", "-w", "cs003"]
    monkeypatch.delenv("SLURM_JOB_ID")
    assert cost_run.node_jobs(fake) is None


def test_slurm_file_takes_every_gpu_and_uses_one(tmp_path, monkeypatch):
    cfg = OmegaConf.create({"backend": None, "submit": False, "paths": {"out_root": str(tmp_path)},
                            "slurm": {"partition_gpu": "gpuqs", "partition_cpu_long": "cpuqs", "time": "1:00:00",
                                      "account": "coe", "max_requeue": 5}})
    c4 = {"gres_gpu": "gpu:a100:4", "cpus_cuda": 56, "exclude": "cs002"}
    cu = open(cost_run.write_slurm(cfg, c4, str(tmp_path), "c4_x", "cuda")[0]).read()
    assert "--gres=gpu:a100:4" in cu and "#SBATCH -c 56" in cu and "#SBATCH --exclusive" not in cu
    assert "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}" in cu and "--exclude=cs002" in cu
    cp = open(cost_run.write_slurm(cfg, c4, str(tmp_path), "c4_x", "cpu")[0]).read()
    sb = "\n".join(l for l in cp.splitlines() if l.startswith("#SBATCH"))
    assert "--exclusive" in sb and "gres" not in sb and "--exclude" not in sb and "TESTBED_CPU_THREADS=28" in cp


def test_rep_groups_write_one_job_per_group(tmp_path):
    cfg = OmegaConf.create({"backend": None, "submit": False, "paths": {"out_root": str(tmp_path)},
                            "slurm": {"partition_gpu": "gpuqs", "partition_cpu_long": "cpuqs", "time": "1:00:00",
                                      "account": "coe", "max_requeue": 5}})
    c4 = {"rep_groups": [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], "cpu_threads": 28}
    paths = cost_run.write_slurm(cfg, c4, str(tmp_path), "c4_cpu_qwen3_1p7b", "cpu")
    assert [os.path.basename(p) for p in paths] == ["c4_cpu_reps1-5.sbatch", "c4_cpu_reps6-10.sbatch"]
    a, b = (open(p).read() for p in paths)
    assert "'c4.only_reps=[1,2,3,4,5]'" in a and "'c4.only_reps=[6,7,8,9,10]'" in b
    assert "-J c4-c4_cpu_qwen3_1p7b_reps1-5" in a
    split = OmegaConf.load(os.path.join(REPO, "configs", "experiment", "c4_cpu_qwen3_1p7b.yaml")).c4.rep_groups
    assert [list(g) for g in split] == [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
    assert OmegaConf.load(os.path.join(REPO, "configs", "experiment", "c4_cpu_qwen3_0p6b.yaml")).c4.rep_groups is None


def test_two_jobs_share_a_directory(fakes, tmp_path, monkeypatch):
    """Repetition groups on two nodes: each job logs to its own file; a cut line does not break the reader."""
    cfg = OmegaConf.create({"cpu_threads": None})
    c4 = {"order_seed": 295, "idle_s": 0}
    specs, root = _specs(), str(tmp_path / "run")
    os.makedirs(root)
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    assert cost_run.run_blocks(cfg, c4, root, specs, _tasks(), _files(tmp_path), BINS, [1]) == len(ENTRIES)
    monkeypatch.setenv("SLURM_JOB_ID", "102")
    assert cost_run.run_blocks(cfg, c4, root, specs, _tasks(), _files(tmp_path), BINS, [2]) == len(ENTRIES)
    logs = sorted(os.listdir(os.path.join(root, "block_logs")))
    assert logs == ["101.jsonl", "102.jsonl"]
    with open(os.path.join(root, "block_logs", "101.jsonl"), "a") as f:
        f.write('{"event": "start", "rep": 1, "bl')            # killed mid-write
    rows = cost_run.read_block_logs(root)
    assert sum(1 for r in rows if r["event"] == "end") == 2 * len(ENTRIES)
    steps, _ = cost_run.collect(root, specs)
    import pandas as pd
    assert set(pd.DataFrame(steps).rep) == {1, 2}
