#!/usr/bin/env python
"""Registered H4 tests, family RQ4 (pre-registration https://osf.io/xwq5y, §6; plan docs/m3_c4_plan.md §3-§4).
Written before any C4 run, as the plan requires ("analysis code first"), and checked on synthetic data
(tests/test_rq4_tests.py). The claim list and the choices marked PROPOSED are fixed with the team and the advisor
before the Dec 9 OSF update; until then this module is a draft.

Family RQ4, "no overhead" claims, Q4_0 base, three core models as strata, Holm within the family:
    1 R1 vs Q4_0          decode ms/token   CUDA   (two-sided ±5% as registered; one-sided "≤ +5%" as an option)
    2 QAD-KL vs Q4_0      decode ms/token   CUDA
    3 QAD-KL+CE vs Q4_0   decode ms/token   CUDA
    4 QAD-KL vs Q4_0      decode ms/token   CPU    (depends on the CPU scope, plan §5)
    5 QAD-KL+CE vs Q4_0   decode ms/token   CPU
Reported without tests: R1's TTFT overhead per backend, memory ratios against the predictions (Q8_0 1.9x, R2c 2.9x,
R1 1.0x), R2c's extra tokens, R3 TTFT, energy per step, the Pareto frontier of failure reduction (RQ2) against
each cost, and R1's extra tokens as a proxy (plan §6.3 option (a)): the ratio of R1's completion tokens per step to
Q4_0's, by backend. llama-server does not count grammar-forced tokens, so this is labelled a proxy.

Statistic (PROPOSED). For one (model, configuration, backend, task): the per-episode value is the median over its
steps of decode_ms / completion_tokens; the per-task value is the median over the repetitions. A claim pairs the
treatment's and Q4_0's per-task values by (model, task) and works on d = log(treatment / Q4_0). The reported ratio is
exp(mean d), the geometric mean of the per-task ratios; its CI is a bootstrap that resamples tasks within each model
(10,000 resamples). TOST: H0a mean d <= log(1 - m) and H0b mean d >= log(1 + m), each a one-sided sign-flip
permutation test on the shifted d (as RQ2 contrast 7); p_TOST = max of the two; equivalence is shown if the Holm
p_TOST < 0.05. One-sided option: only H0b.

Input (PROPOSED schema, written by the C4 driver): one row per agent step with the columns in STEP_COLUMNS
(latency_ms is the request wall time; TTFT = latency_ms - decode_ms, plan §3.6); a memory
table with one row per (model, config, backend): file_bytes, resident_peak_bytes.

    python analysis/rq4_tests.py --steps <c4 steps .parquet/.jsonl> [...] --memory <memory .json> \\
        --rq2 results/m3/rq2_holdout.json --json results/m3/rq4_c4.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from analysis.h1_tests import ALPHA, N_BOOT, holm  # noqa: E402

CORE_MODELS = ("qwen3-0.6b", "qwen3-1.7b", "lfm2.5-1.2b-instruct")
MARGIN = 0.05
CLAIMS = [  # (id, treatment, base, metric, backend)
    (1, "R1", "Q4_0", "decode_ms_per_token", "cuda"),
    (2, "QAD-KL", "Q4_0", "decode_ms_per_token", "cuda"),
    (3, "QAD-KL+CE", "Q4_0", "decode_ms_per_token", "cuda"),
    (4, "QAD-KL", "Q4_0", "decode_ms_per_token", "cpu"),
    (5, "QAD-KL+CE", "Q4_0", "decode_ms_per_token", "cpu"),
]
PREDICTED_MEMORY = {"Q8_0": 1.9, "R2c": 2.9, "R1": 1.0}
STEP_COLUMNS = ["model", "config", "backend", "task_id", "rep", "decode_ms", "completion_tokens", "latency_ms"]
OPTIONAL_COLUMNS = ["extra_tokens", "energy_j"]


# ---------------------------------------------------------------- statistics
def perm_one_sided(d: np.ndarray, alternative: str, n_perm: int, rng: np.random.Generator) -> float:
    """One-sided sign-flip permutation p for mean(d): 'greater' (H1: mean > 0) or 'less'."""
    d = np.asarray(d, float)
    obs = d.mean()
    signs = rng.integers(0, 2, size=(n_perm, len(d)), dtype=np.int8) * 2 - 1
    null = (signs @ d) / len(d)
    hits = np.sum(null >= obs - 1e-12) if alternative == "greater" else np.sum(null <= obs + 1e-12)
    return float((1 + int(hits)) / (n_perm + 1))


def tost_log_ratio(d: np.ndarray, margin: float, rng: np.random.Generator, one_sided: bool = False,
                   n_perm: int = 10_000) -> dict:
    """Equivalence of exp(mean d) to 1 within [1 - margin, 1 + margin] (two-sided), or below 1 + margin only."""
    d = np.asarray(d, float)
    lo_m, hi_m = math.log(1 - margin), math.log(1 + margin)
    p_upper = perm_one_sided(d - hi_m, "less", n_perm, rng)          # H0b: mean d >= log(1 + m)
    p_lower = None if one_sided else perm_one_sided(d - lo_m, "greater", n_perm, rng)
    p = p_upper if one_sided else max(p_lower, p_upper)
    return {"ratio": float(math.exp(d.mean())), "p_lower": p_lower, "p_upper": p_upper, "p": p, "n": int(len(d)),
            "margin": margin, "one_sided": one_sided}


def stratified_ci(d: np.ndarray, strata: np.ndarray, rng: np.random.Generator, level: float = 0.90) -> list[float]:
    """CI of exp(mean d) from a bootstrap that resamples clusters within each stratum (model)."""
    d, strata = np.asarray(d, float), np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    idx = np.concatenate([g[rng.integers(0, len(g), size=(N_BOOT, len(g)))] for g in groups], axis=1)
    a = (1 - level) / 2
    return [float(math.exp(x)) for x in np.quantile(d[idx].mean(1), [a, 1 - a])]


def pareto_front(points: list[dict], cost: str, gain: str) -> list[str]:
    """Names of the points not dominated by another (lower or equal cost and higher or equal gain, one strictly)."""
    front = []
    for p in points:
        dominated = any(q is not p and q[cost] <= p[cost] and q[gain] >= p[gain]
                        and (q[cost] < p[cost] or q[gain] > p[gain]) for q in points)
        if not dominated:
            front.append(p["name"])
    return front


# ---------------------------------------------------------------- data
def load_steps(paths: list[str]) -> pd.DataFrame:
    frames = [pd.read_parquet(p) if p.endswith(".parquet") else pd.read_json(p, lines=True) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    missing = [c for c in STEP_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"C4 step records lack columns {missing}")
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Drop steps that generated no tokens; add decode ms per token and TTFT as plan §3.6 defines it:
    request wall time minus decode time, so grammar setup counts. The server's own prompt time (the step log's
    ttft_ms) leaves grammar setup out, so it is not used."""
    df = df[df["completion_tokens"] > 0].copy()
    df["decode_ms_per_token"] = df["decode_ms"] / df["completion_tokens"]
    df["ttft_ms"] = df["latency_ms"] - df["decode_ms"]
    return df


def per_task(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Median over steps per episode (model, config, backend, task, rep), then median over repetitions."""
    ep = df.groupby(["model", "config", "backend", "task_id", "rep"])[metric].median().reset_index()
    return ep.groupby(["model", "config", "backend", "task_id"])[metric].median().reset_index()


def run_claim(tasks: pd.DataFrame, cid, treat, base, metric, backend, rng, one_sided=False) -> dict:
    t = tasks[(tasks.config == treat) & (tasks.backend == backend)]
    b = tasks[(tasks.config == base) & (tasks.backend == backend)]
    pairs = t.merge(b, on=["model", "task_id"], suffixes=("_t", "_b"))
    pairs = pairs[(pairs[f"{metric}_t"] > 0) & (pairs[f"{metric}_b"] > 0)]
    row = {"id": cid, "treatment": treat, "base": base, "metric": metric, "backend": backend,
           "clusters": int(len(pairs)), "clusters_by_model": pairs.groupby("model").size().to_dict()}
    if len(pairs) < 2:
        return {**row, "testable": False}
    d = np.log(pairs[f"{metric}_t"].to_numpy() / pairs[f"{metric}_b"].to_numpy())
    row.update(tost_log_ratio(d, MARGIN, rng, one_sided=one_sided))
    row["ci90"] = stratified_ci(d, pairs["model"].to_numpy(), rng, 0.90)
    row["per_model"] = {m: float(math.exp(g)) for m, g in
                        pd.Series(d).groupby(pairs["model"].to_numpy()).mean().items()}
    row["testable"] = True
    return row


def ratio_report(tasks: pd.DataFrame, treat, base, metric, backend, rng) -> dict | None:
    """A ratio with its stratified 95% CI, reported without a test."""
    t = tasks[(tasks.config == treat) & (tasks.backend == backend)]
    b = tasks[(tasks.config == base) & (tasks.backend == backend)]
    pairs = t.merge(b, on=["model", "task_id"], suffixes=("_t", "_b"))
    pairs = pairs[(pairs[f"{metric}_t"] > 0) & (pairs[f"{metric}_b"] > 0)]
    if len(pairs) < 2:
        return None
    d = np.log(pairs[f"{metric}_t"].to_numpy() / pairs[f"{metric}_b"].to_numpy())
    return {"treatment": treat, "base": base, "metric": metric, "backend": backend, "ratio": float(math.exp(d.mean())),
            "ci95": stratified_ci(d, pairs["model"].to_numpy(), rng, 0.95), "clusters": int(len(pairs))}


def memory_ratios(mem: pd.DataFrame, base: str = "Q4_0") -> list[dict]:
    out = []
    for (model, backend), g in mem.groupby(["model", "backend"]):
        b = g[g.config == base]
        if b.empty:
            continue
        for _, r in g.iterrows():
            row = {"model": model, "backend": backend, "config": r["config"]}
            for col in ("file_bytes", "resident_peak_bytes"):
                if col in r and pd.notna(r[col]) and b[col].iloc[0] > 0:
                    row[f"{col}_ratio"] = float(r[col] / b[col].iloc[0])
            row["predicted"] = PREDICTED_MEMORY.get(r["config"])
            out.append(row)
    return out


def analyse(steps: pd.DataFrame, mem: pd.DataFrame | None = None, rq2: dict | None = None, seed: int = 295,
            one_sided_claim1: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    steps = prepare(steps[steps.model.isin(CORE_MODELS)])
    lat = per_task(steps, "decode_ms_per_token")
    rows = [run_claim(lat, cid, t, b, m, be, rng, one_sided=(cid == 1 and one_sided_claim1))
            for cid, t, b, m, be in CLAIMS]
    tested = [r for r in rows if r.get("testable")]
    for r, a in zip(tested, holm([r["p"] for r in tested])):
        r["p_holm"] = a
        r["verdict"] = "no overhead shown" if a < ALPHA else "no overhead not shown"
    ttft = per_task(steps, "ttft_ms")
    report = {"r1_ttft": [x for be in ("cuda", "cpu") if (x := ratio_report(ttft, "R1", "Q4_0", "ttft_ms", be, rng))],
              "r3_ttft": [x for c in ("QAD-KL", "QAD-KL+CE") for be in ("cuda", "cpu")
                          if (x := ratio_report(ttft, c, "Q4_0", "ttft_ms", be, rng))]}
    if "extra_tokens" in steps.columns:
        e = steps[steps.config == "R2c"].groupby(["model", "backend"])["extra_tokens"].mean()
        report["r2c_extra_tokens_per_step"] = {f"{m}/{be}": float(v) for (m, be), v in e.items()}
    if "energy_j" in steps.columns and steps["energy_j"].notna().any():   # CUDA only; none on a CPU-only table
        en = per_task(steps, "energy_j")
        report["energy_per_step_vs_q4_0"] = [x for c in sorted(set(steps.config) - {"Q4_0"})
                                             if (x := ratio_report(en, c, "Q4_0", "energy_j", "cuda", rng))]
    if mem is not None:
        report["memory"] = memory_ratios(mem)
    if rq2 is not None:  # failure reduction vs Q4_0 (pooled any-failure ratio from RQ2) against decode latency
        pts = []
        lat_ratio = {r["treatment"]: r["ratio"] for r in rows if r.get("testable") and r["backend"] == "cuda"}
        for c in rq2["contrasts"]:
            if c["comparison"] == "Q4_0" and c["outcome"] == "any" and c["treatment"] in lat_ratio:
                pts.append({"name": c["treatment"], "latency_ratio": lat_ratio[c["treatment"]],
                            "failure_reduction": 1 - c["pooled"]["ratio"]})
        report["pareto_latency"] = {"points": pts, "front": pareto_front(pts, "latency_ratio", "failure_reduction")}
    tok = per_task(steps, "completion_tokens")       # last, so the other reports keep their random streams
    report["r1_extra_tokens_proxy"] = [
        {**x, "note": "proxy: R1 vs Q4_0 completion tokens per step, not grammar-forced tokens (plan §6.3a)"}
        for be in ("cuda", "cpu") if (x := ratio_report(tok, "R1", "Q4_0", "completion_tokens", be, rng))]
    return {"generated": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "label": "DRAFT: claim list and statistic proposed, not yet registered (OSF update planned Dec 9)",
            "models": list(CORE_MODELS), "margin": MARGIN, "rng_seed": seed, "claims": rows, "reported": report}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", required=True)
    ap.add_argument("--memory")
    ap.add_argument("--rq2")
    ap.add_argument("--one-sided-claim1", action="store_true")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    mem = pd.DataFrame(json.load(open(a.memory))) if a.memory else None
    rq2 = json.load(open(a.rq2)) if a.rq2 else None
    res = analyse(load_steps(a.steps), mem, rq2, one_sided_claim1=a.one_sided_claim1)
    json.dump(res, open(a.json, "w"), indent=1, default=str)
    for r in res["claims"]:
        print(r["id"], r["treatment"], r["backend"], r.get("ratio"), r.get("p_holm"), r.get("verdict"))


if __name__ == "__main__":
    main()
