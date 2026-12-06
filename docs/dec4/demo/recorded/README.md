# Recorded copies for the Dec 4 demo

Read-only copies of cluster files, made on 2026-11-30, so that shots 3–6 of `docs/dec4/demo/demo.py` run without
the VPN. With `--live`, the same shots read the originals over `ssh hpc` instead; the output is the same apart from
the line naming the source.

| File | Copied from (`/scratch/cmpe295-bertin/runs/`) | What it is |
|---|---|---|
| `6d0869af52b4.jsonl` | `ref_qwen3_0p6b/cd314594fb/steps/` | step log of the worked example's BF16 episode (development run, task multi_turn_base_122, seed 1) |
| `1b0b9b605f4f.jsonl` | `h1_qwen3_0p6b_q4_0/c200505b35/steps/` | step log of the Q4_0 episode with the same task and seed |
| `holdout_submissions_qwen3_0p6b.txt` | `holdout_submissions.txt` | the 10 lines for Qwen3-0.6B of the 36 in the confirmatory submission log |
| `task_multi_turn_base_122.json` | (bfcl-eval 2026.3.23 package data, not the cluster) | the worked example's task as the GUI shows it: the user message and the expected call of each turn, the tool names; written by `docs/dec4/demo/gui/runs.py --write-task` |

Both step logs are development data: the task is in neither the registered holdout nor the C4 cost set. The
worked-example tool chose the episode (`results/m3/worked_examples_qwen3-0.6b.json`).
