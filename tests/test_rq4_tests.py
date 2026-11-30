"""analysis/rq4_tests.py on synthetic C4 data with planted overheads (no real C4 run exists yet)."""
import numpy as np
import pandas as pd
import pytest

from analysis import rq4_tests as rq4

MODELS = rq4.CORE_MODELS


def synth(factors: dict, n_tasks=20, n_reps=10, n_steps=4, noise=0.02, seed=1) -> pd.DataFrame:
    """Steps for Q4_0 and each treatment; a treatment's decode latency is Q4_0's times its planted factor."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in MODELS:
        for t in range(n_tasks):
            base = rng.lognormal(np.log(12.0), 0.3)           # ms per token for this task on Q4_0
            for cfg, f in {"Q4_0": 1.0, **factors}.items():
                for backend in ("cuda", "cpu"):
                    for r in range(n_reps):
                        for s in range(n_steps):
                            toks = 40
                            ms = base * f * (4 if backend == "cpu" else 1) * rng.lognormal(0, noise) * toks
                            rows.append({"model": m, "config": cfg, "backend": backend, "task_id": f"t{t}", "rep": r,
                                         "decode_ms": ms, "completion_tokens": toks,
                                         "latency_ms": ms + 80 * f, "ttft_ms": 75.0})
    return pd.DataFrame(rows)


def claims(res):
    return {(r["id"]): r for r in res["claims"]}


def test_no_overhead_is_shown_when_there_is_none():
    res = rq4.analyse(synth({"R1": 1.0, "QAD-KL": 1.0, "QAD-KL+CE": 1.0}))
    c = claims(res)
    for cid in (1, 2, 3, 4, 5):
        assert c[cid]["testable"]
        assert c[cid]["verdict"] == "no overhead shown", c[cid]
        assert abs(c[cid]["ratio"] - 1) < 0.02
        assert c[cid]["p_holm"] >= c[cid]["p"]


def test_a_ten_percent_overhead_is_not_called_no_overhead():
    res = rq4.analyse(synth({"R1": 1.10, "QAD-KL": 1.0, "QAD-KL+CE": 1.0}))
    c = claims(res)
    assert c[1]["verdict"] == "no overhead not shown"
    assert 1.07 < c[1]["ratio"] < 1.13
    assert c[1]["ci90"][0] > 1.05
    assert c[2]["verdict"] == "no overhead shown"


def test_one_sided_claim1_accepts_a_faster_treatment_that_two_sided_rejects():
    data = synth({"R1": 0.90, "QAD-KL": 1.0, "QAD-KL+CE": 1.0})
    two = claims(rq4.analyse(data))[1]
    one = claims(rq4.analyse(data, one_sided_claim1=True))[1]
    assert two["verdict"] == "no overhead not shown"      # 10% faster is outside the ±5% band
    assert one["verdict"] == "no overhead shown"          # but within "at most +5%"
    assert one["p_lower"] is None and one["one_sided"]


def test_missing_configuration_is_untestable_not_an_error():
    data = synth({"R1": 1.0})
    c = claims(rq4.analyse(data))
    assert c[1]["testable"] and not c[2]["testable"]


def test_reported_ttft_and_memory_ratios():
    data = synth({"R1": 1.0, "QAD-KL": 1.0, "QAD-KL+CE": 1.0})
    r1 = data.config == "R1"
    data.loc[r1, "latency_ms"] += 40.0     # grammar setup: in the wall time, not in the server's prompt time
    mem = pd.DataFrame([{"model": "qwen3-0.6b", "config": "Q4_0", "backend": "cuda", "file_bytes": 100,
                         "resident_peak_bytes": 120},
                        {"model": "qwen3-0.6b", "config": "Q8_0", "backend": "cuda", "file_bytes": 190,
                         "resident_peak_bytes": 220}])
    res = rq4.analyse(data, mem)
    r1 = {r["backend"]: r for r in res["reported"]["r1_ttft"]}
    assert 1.45 < r1["cuda"]["ratio"] < 1.55      # (80 + 40) / 80: counted from latency_ms - decode_ms
    q8 = [r for r in res["reported"]["memory"] if r["config"] == "Q8_0"][0]
    assert q8["file_bytes_ratio"] == pytest.approx(1.9) and q8["predicted"] == 1.9


def test_pareto_front():
    pts = [{"name": "a", "c": 1.0, "g": 0.1}, {"name": "b", "c": 1.2, "g": 0.3},
           {"name": "c", "c": 1.3, "g": 0.2}, {"name": "d", "c": 0.9, "g": 0.1}]
    assert sorted(rq4.pareto_front(pts, "c", "g")) == ["b", "d"]


def test_load_steps_rejects_missing_columns(tmp_path):
    p = tmp_path / "steps.jsonl"
    pd.DataFrame([{"model": "qwen3-0.6b", "config": "Q4_0"}]).to_json(p, orient="records", lines=True)
    with pytest.raises(ValueError):
        rq4.load_steps([str(p)])


def test_ttft_comes_from_latency_minus_decode_not_the_logged_ttft():
    data = synth({"R1": 1.0})
    data["ttft_ms"] = 1.0                       # the logged field is ignored
    out = rq4.prepare(data)
    assert (out["ttft_ms"] - (out["latency_ms"] - out["decode_ms"])).abs().max() < 1e-9
