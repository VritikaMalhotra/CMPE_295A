#!/usr/bin/env python3
"""Draw the C4 cost set (docs/m3_c4_plan.md §3.1): 20 tasks from the registered BFCL holdout, seed 295, stratified
7 / 7 / 6 over multi_turn_base, miss_func and miss_param. Reads only the holdout task ids, never an outcome.

Writes results/m3/c4_cost_set.json in the holdout's format (benchmark -> task ids, plus the SHA-256 of the
newline-joined ids), so testbed.run.load_task_ids_file refuses an edited list the same way.

    python scripts/draw_c4_cost_set.py            # writes the file
    python scripts/draw_c4_cost_set.py --check    # redraws and compares with the committed file
    python scripts/draw_c4_cost_set.py --pilot [--check]   # the pilot's 20 tasks (plan §7) from the development
                                                           # sample instead: same seed and strata, never a holdout task
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from testbed.run import load_task_ids_file  # noqa: E402

HOLDOUT = "results/m3/holdout_tasks_bfcl.json"
OUT = "results/m3/c4_cost_set.json"
PILOT_OUT = "results/m3/c4_pilot_tasks_dev.json"
SEED = 295
COUNTS = {"bfcl_multi_turn_base": 7, "bfcl_multi_turn_miss_func": 7, "bfcl_multi_turn_miss_param": 6}


def _index(task_id: str) -> int:
    return int(re.search(r"(\d+)$", task_id).group(1))


def draw() -> dict:
    holdout = load_task_ids_file(os.path.join(REPO, HOLDOUT))      # SHA-256 checked
    rng = random.Random(SEED)
    cats = {}
    for bench, k in COUNTS.items():                                 # fixed order, one rng for all strata
        cats[bench] = sorted(rng.sample(holdout[bench], k), key=_index)
    ids = "\n".join(t for v in cats.values() for t in v)
    return {
        "what": "C4 cost set (H4/RQ4): 20 BFCL holdout tasks, seed 295, stratified 7/7/6, drawn without outcomes",
        "drawn_from": HOLDOUT,
        "drawn_from_sha256_of_ids": json.load(open(os.path.join(REPO, HOLDOUT)))["sha256_of_ids"],
        "seed": SEED,
        "method": "random.Random(295); per category in the order listed, sample k ids from the holdout's list "
                  "(file order), then sort by task index",
        "categories": cats,
        "n": sum(len(v) for v in cats.values()),
        "sha256_of_ids": hashlib.sha256(ids.encode()).hexdigest(),
    }


def draw_pilot() -> dict:
    """The pilot's tasks: the cost set's draw applied to the seed-295 development sample (testbed.adapter), which the
    holdout excludes by construction; checked again here."""
    from testbed.adapter import sample_task_ids
    holdout = {t for v in load_task_ids_file(os.path.join(REPO, HOLDOUT)).values() for t in v}
    rng = random.Random(SEED)
    cats = {}
    for bench, k in COUNTS.items():
        dev = sample_task_ids(bench.removeprefix("bfcl_"))
        cats[bench] = sorted(rng.sample(dev, k), key=_index)
    overlap = holdout & {t for v in cats.values() for t in v}
    if overlap:
        raise SystemExit(f"pilot tasks overlap the holdout: {sorted(overlap)}")
    ids = "\n".join(t for v in cats.values() for t in v)
    return {
        "what": "C4 pilot tasks (plan §7): 20 BFCL DEVELOPMENT tasks, seed 295, stratified 7/7/6; not the cost set, "
                "no holdout task; for timing and metric checks only",
        "drawn_from": "testbed.adapter.sample_task_ids (the seed-295 development sample, 100 per category)",
        "seed": SEED,
        "method": "random.Random(295); per category in the order listed, sample k ids from the development sample "
                  "(file order), then sort by task index",
        "categories": cats,
        "n": sum(len(v) for v in cats.values()),
        "sha256_of_ids": hashlib.sha256(ids.encode()).hexdigest(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    d = draw_pilot() if a.pilot else draw()
    out = PILOT_OUT if a.pilot else OUT
    path = os.path.join(REPO, out)
    if a.check:
        ok = json.load(open(path)) == d
        print(f"{out}: {'matches a fresh draw' if ok else 'DIFFERS from a fresh draw'}")
        return 0 if ok else 1
    json.dump(d, open(path, "w"), indent=1)
    open(path, "a").write("\n")
    print(f"wrote {out}: {d['n']} tasks, sha256_of_ids {d['sha256_of_ids'][:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
