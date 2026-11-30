# Environment and pins (M4: lockfile and container recipe)

| Layer | Pinned by | Notes |
|---|---|---|
| Python | 3.12 (`pyproject.toml` `requires-python`) | |
| Testbed dependencies (+ `dev`, `train` extras) | `uv.lock` | Same versions as the environment that ran the confirmatory stages C1–C3 (numpy 1.26.4, pandas 2.3.3, pyarrow 19.0.1, scipy 1.17.1, hydra-core 1.3.2, ...) |
| bfcl-eval | `bfcl-eval==2026.3.23`, installed `--no-deps` | Its own dependency list pulls provider SDKs the checker never imports |
| τ²-bench-verified | commit `864350a` (editable checkout) | |
| bfcl-eval's and τ²'s dependencies (litellm, mcp, openai, ...) | `apptainer/run-env-constraints.txt` | Every package of the C1–C3 run environment, used with `-c` |
| llama.cpp | commit `d812350` (v0.6.0) | Built for sm 60/80/90 and a portable CPU build |
| Container, GPU (cluster) | `apptainer/base.def` (stage A, network) + `apptainer/testbed.def` (stage B, compiles llama.cpp offline) | `slurm/build_apptainer.sbatch`; not built yet |
| Container, CPU (laptop, CI, outside reruns) | `Dockerfile` | Same pins; portable CPU build of llama.cpp |

Local environment from the lock:

```bash
uv venv -p 3.12 .venv
uv export --frozen --extra dev --no-emit-project --no-hashes -o /tmp/req.txt
uv pip install -r /tmp/req.txt && uv pip install --no-deps -e . && uv pip install --no-deps "bfcl-eval==2026.3.23"
```

Checked 2026-11-30: a fresh environment built this way (plus τ² with the constraints file) passes the unit suite,
298 passed and 15 skipped, on macOS arm64. `scripts/setup_env.sh` (used by CI and the cluster) is unchanged and
still resolves from `pyproject.toml`; switching it to the lock is a separate step.

Docker image, checked 2026-11-30 on macOS arm64 (Docker 28.5): `docker build -t cmpe295a-testbed .` builds (3.4 GB);
inside it, `llama-server --version` reports commit d81235049, and `python -m pytest -q` gives 298 passed and 15
skipped, the same as the local lock-based environment.
