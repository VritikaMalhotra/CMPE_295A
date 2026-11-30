# Proposal: tag v0.1 (M4 exit, end of CMPE 295A)

Workbook 2 Table 38, M4: "Grammar, uniform, layer-selective, and step-selective variants run on the inclusion set;
paired comparisons against the 4-bit baseline and the BF16 reference; repository v0.1, uv lockfile, Dockerfile,
and Singularity recipe tagged (end of 295A)". The advisor's target for the core scope is Dec 11 (Oct 30 note, A20).

| M4 exit item | State (2026-11-30) | Where |
|---|---|---|
| R1, R2a (uniform), R2b (layer-selective), R2c (step-selective) run on the inclusion set | done, confirmatory stage C3 (40,500 episodes) | `results/m3/rq2_holdout.json` |
| Paired comparisons against the 4-bit baseline and BF16 | done, RQ2 (10 contrasts) and RQ3 | `docs/m3_rq2_holdout.md`, `docs/m3_rq3_holdout.md` |
| uv lockfile | done; runtime versions equal the C1–C3 run environment | `uv.lock`, `docs/environment.md` |
| Dockerfile | done; image builds, tests pass inside it | `Dockerfile` |
| Singularity recipe | done (two stages); **image not built yet** | `apptainer/`, `slurm/build_apptainer.sbatch` |

## Steps to tag (team decision; nothing tagged yet)

1. Merge `m3-damage-runs` into `main` (Ekant's branch, 65 commits ahead of `main` on 2026-11-30), then
   `dec4-yashashav` (review as a pull request).
2. Build the Singularity image once and run `apptainer test` and the unit suite inside it.
3. Refresh `README.md`: it still describes the Colab pilot and lists `configs/`, `train/` and `slurm/` as "reserved".
4. Set `version = "0.1.0"` in `pyproject.toml`, run `uv lock`, commit.
5. Tag the merge commit on `main`: `git tag -a v0.1 -m "M4: R1 and R2 evaluated; lockfile, Dockerfile, Singularity recipe"`
   and push the tag.
