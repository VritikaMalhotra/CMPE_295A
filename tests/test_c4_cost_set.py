"""The C4 cost set (results/m3/c4_cost_set.json) is the seed-295 draw from the holdout and loads like it."""
import json
import os
import subprocess
import sys

from testbed.run import load_task_ids_file

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COST = os.path.join(REPO, "results", "m3", "c4_cost_set.json")
HOLDOUT = os.path.join(REPO, "results", "m3", "holdout_tasks_bfcl.json")


def test_cost_set_loads_with_its_checksum():
    cats = load_task_ids_file(COST)
    assert {k: len(v) for k, v in cats.items()} == {
        "bfcl_multi_turn_base": 7, "bfcl_multi_turn_miss_func": 7, "bfcl_multi_turn_miss_param": 6}


def test_cost_set_is_a_subset_of_the_holdout():
    cost, hold = load_task_ids_file(COST), load_task_ids_file(HOLDOUT)
    for bench, ids in cost.items():
        assert set(ids) <= set(hold[bench])
        assert len(set(ids)) == len(ids)


def test_cost_set_matches_a_fresh_draw():
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "draw_c4_cost_set.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_edited_cost_set_is_refused(tmp_path):
    d = json.load(open(COST))
    d["categories"]["bfcl_multi_turn_base"][0] = "multi_turn_base_99999"
    p = tmp_path / "edited.json"
    p.write_text(json.dumps(d))
    try:
        load_task_ids_file(str(p))
    except ValueError:
        return
    raise AssertionError("an edited cost set was accepted")
