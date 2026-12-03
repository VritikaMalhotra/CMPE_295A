"""Run history for the demo GUI: every live run this app has made on this laptop, read back from its run directory
(runs/demo_gui/<op>/<time>/events.jsonl, written by runs.py beside the step logs), with the records each run is
compared against: the cluster's recorded run of the same spec, and the rehearsal file.

Each configuration's episode gets a fingerprint: SHA-256 over its steps in order, each step's (turn, step, SHA-256 of
the prompt's token ids, raw model output). Two runs with the same fingerprint gave the model the same prompts and got
the same outputs at every step. Runs before this file existed (no events.jsonl) are not listed.

    /api/history            the table: runs newest first, the reference records, a summary per configuration
    /api/trace?id=OP/TIME   one run's events, as the stream sent them (id rehearsal/OP: the rehearsal file)
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from typing import Optional

import runs

ID = re.compile(r"^(quantize|break|repair|confidence)/(\d{8}-\d{6})$")
OPS = ("quantize", "break", "repair", "confidence")
# the rehearsal a live run is compared with: token probabilities are checked against the run without them
REFERENCE = {"break": "break", "repair": "repair", "confidence": "break"}


def fingerprint(steps: list[dict]) -> Optional[str]:
    if not steps:
        return None
    rows = [[int(s["turn"]), int(s["step"]), s.get("prompt_tokens_sha256"), s.get("raw_text")] for s in steps]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def rehearsal_fingerprint(op: str, config: str) -> Optional[str]:
    path = runs.REHEARSAL.get(op)
    if not path or not os.path.exists(path):
        return None
    steps = [e for e in _events(path, op) if e["kind"] == "step" and e.get("config") == config]
    return fingerprint(_by_step(steps))


def _events(path: str, op: str) -> list[dict]:
    return [runs.normalize(op, json.loads(line)) for line in open(path) if line.strip()]


def _by_step(steps: list[dict]) -> list[dict]:
    return sorted(steps, key=runs.le.key)


def _vs_cluster(steps: list[dict], c: Optional[dict]) -> Optional[dict]:
    """How far this episode is identical to the cluster's recorded run (prompt token ids and output, step by step)."""
    if not c or not c.get("steps"):
        return None
    same, parted = 0, None
    for s in steps:
        rec = c["steps"].get(runs.le.key(s))
        if rec is not None and rec["prompt_tokens_sha256"] == s.get("prompt_tokens_sha256") and rec["raw_text"] == s["raw_text"]:
            same += 1
        else:
            parted = [int(s["turn"]), int(s["step"])]
            break
    return {"same_steps": same, "parted_at": parted, "cluster_steps": len(c["steps"])}


def summarize(op: str, events: list[dict], cl: dict) -> dict:
    head = next((e for e in events if e["kind"] == "header"), {})
    row = {"op": op, "device": head.get("device"), "gpu": head.get("gpu"), "llama_build": head.get("llama_build"),
           "recorded_at": head.get("recorded_at"), "done": any(e["kind"] == "done" for e in events), "configs": []}
    if op == "quantize":
        out = next((e for e in events if e["kind"] == "output"), None)
        cmp_ = next((e for e in events if e["kind"] == "compare"), None)
        row["quantize"] = {"sha256": out["sha256"] if out else None, "seconds": out["seconds"] if out else None,
                           "bytes": out["bytes"] if out else None, "match": cmp_["match"] if cmp_ else None,
                           "tensors": sum(e["kind"] == "progress" for e in events)}
        return row
    order = [c["config"] for c in head.get("configs", [])] or runs.OPERATIONS[op]
    for k in order:
        steps = _by_step([e for e in events if e["kind"] == "step" and e.get("config") == k])
        ep = next((e for e in events if e["kind"] == "episode" and e.get("config") == k), None)
        cfg = next((e for e in events if e["kind"] == "config" and e.get("config") == k), {})
        row["configs"].append({
            "config": k, "label": runs.CONFIGS[k]["label"],
            "run_id": (ep or {}).get("run_id") or (steps[0]["run_id"] if steps else None),
            "sha256": cfg.get("sha256"), "complete": ep is not None,
            "valid": ep["valid"] if ep else None, "error_type": ep["error_type"] if ep else None,
            "n_steps": len(steps), "classes": [[int(s["turn"]), int(s["step"]), s["failure_class"]] for s in steps],
            "fingerprint": fingerprint(steps), "cluster": _vs_cluster(steps, cl.get(k)),
            "wall_s": ep.get("wall_s") if (ep and op == "break") else None})
    return row


def history() -> dict:
    try:
        cl = runs.cluster_runs()
    except Exception:            # the results file is missing: no comparison, the history still lists the runs
        cl = {}
    rows = []
    paths = glob.glob(os.path.join(runs.OUT, "*", "*", "events.jsonl"))
    for path in sorted(paths, key=lambda p: (p.split(os.sep)[-2], p.split(os.sep)[-3])):     # by start time
        op, ts = path.split(os.sep)[-3], path.split(os.sep)[-2]
        if op not in OPS or not ID.match(f"{op}/{ts}"):
            continue
        try:
            row = summarize(op, _events(path, op), cl if op != "quantize" else {})
        except Exception as e:   # a damaged file is listed as such, not dropped silently
            row = {"op": op, "configs": [], "done": False, "error": f"{type(e).__name__}: {e}"[:200]}
        row.update(id=f"{op}/{ts}", mode="live", started=f"{ts[:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}:{ts[13:15]}")
        rows.append(row)

    # reference records: the cluster's runs of these specs and the rehearsal files
    refs = []
    for k, c in cl.items():
        steps = _by_step(list(c["steps"].values()))
        refs.append({"id": f"cluster/{k}", "kind": "cluster", "op": "break", "config": k, "label": runs.CONFIGS[k]["label"],
                     "run_id": c["run_id"], "valid": c["verdict"]["valid"], "error_type": c["verdict"]["error_type"],
                     "n_steps": len(steps), "fingerprint": fingerprint(steps),
                     "classes": [[int(s["turn"]), int(s["step"]), s["failure_class"]] for s in steps]})
    rehearsal_fp = {}
    for op in ("break", "repair", "confidence"):
        path = runs.REHEARSAL[op]
        if not os.path.exists(path):
            continue
        r = summarize(op, _events(path, op), cl)
        for c in r["configs"]:
            rehearsal_fp[(op, c["config"])] = c["fingerprint"]
        r.update(id=f"rehearsal/{op}", kind="rehearsal", mode="replay", file=os.path.relpath(path, runs.ROOT))
        refs.append(r)

    # each live run against the previous complete run of the same operation and the rehearsal, configuration by
    # configuration: the regression check a tracker runs on every new run
    last: dict = {}
    for r in rows:
        if r["op"] == "quantize":
            q = r.get("quantize") or {}
            prev = last.get(("quantize", ""))
            q["vs_previous"] = None if not prev or not q.get("sha256") else ("same" if prev["sha"] == q["sha256"] else "differs")
            q["previous"] = prev["id"] if prev else None
            if q.get("sha256"):
                last[("quantize", "")] = {"sha": q["sha256"], "id": r["id"]}
            continue
        for c in r["configs"]:
            k = (r["op"], c["config"])
            prev = last.get(k)
            c["vs_previous"] = None if (not prev or not c["complete"]) else ("same" if prev["fp"] == c["fingerprint"] else "differs")
            c["previous"] = prev["id"] if prev else None
            fp = rehearsal_fp.get((REFERENCE[r["op"]], c["config"]))
            c["vs_rehearsal"] = None if (not fp or not c["complete"]) else ("same" if fp == c["fingerprint"] else "differs")
            if c["complete"]:
                last[k] = {"fp": c["fingerprint"], "id": r["id"]}

    summary = {}
    for r in rows:
        if r["op"] == "quantize":
            q = r.get("quantize") or {}
            if q.get("sha256"):
                s = summary.setdefault("quantize", {"op": "quantize", "label": "Q4_0 file", "runs": 0, "outputs": set(), "match": 0})
                s["runs"] += 1
                s["outputs"].add(q["sha256"])
                s["match"] += bool(q.get("match"))
            continue
        for c in r["configs"]:
            if not c["complete"]:
                continue
            s = summary.setdefault(f"{r['op']}/{c['config']}", {"op": r["op"], "config": c["config"], "label": c["label"],
                                                               "runs": 0, "outputs": set(), "pass": 0, "same_as_rehearsal": 0})
            s["runs"] += 1
            s["outputs"].add(c["fingerprint"])
            s["pass"] += bool(c["valid"])
            s["same_as_rehearsal"] += c.get("vs_rehearsal") == "same"
    for s in summary.values():
        s["distinct"] = len(s.pop("outputs"))
    return {"runs": rows[::-1], "references": refs, "summary": list(summary.values()),
            "dir": os.path.relpath(runs.OUT, runs.ROOT)}


def run_events(run: str) -> list[dict]:
    """One run's events as the stream sent them (mode, cluster step, no repair cost), for the trace view."""
    if run.startswith("rehearsal/") and run.split("/", 1)[1] in runs.REHEARSAL:
        op = run.split("/", 1)[1]
        path, mode = runs.REHEARSAL[op], "replay"
    else:
        m = ID.match(run)
        if not m:
            raise ValueError(f"no such run: {run!r}")
        op = m.group(1)
        path, mode = os.path.join(runs.OUT, op, m.group(2), "events.jsonl"), "live"
    if not os.path.exists(path):
        raise FileNotFoundError(f"no events for {run}")
    dec = runs.decorator(op, mode)
    evs = [dec(e) for e in _events(path, op)]
    if mode == "replay" and not any(e["kind"] == "done" for e in evs):
        evs.append({"kind": "done", "mode": mode})
    for e in evs:
        e.pop("t", None)
    return evs
