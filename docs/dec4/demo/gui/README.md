# Demo GUI (Dec 4)

A local web app for the advisor demo: the testbed's pipeline, three operations that run live on the presenting
laptop, and the result screens. It is the same material as the terminal demo (`docs/dec4/demo/demo.py`,
`live_episode.py`), which stays the fallback.

```bash
.venv/bin/python docs/dec4/demo/gui/server.py      # live runs + replays; opens http://127.0.0.1:8295/
python3 docs/dec4/demo/gui/server.py               # replays only (needs PyYAML, not the testbed environment)
```

The recording script for the three presenters: `docs/dec4/demo/RECORDING_SCRIPT.md`.

## Run it on your own laptop (replay)

Every screen works on any laptop with Python 3.9 or newer (`python3 --version`) and PyYAML; the page is
prebuilt, so Node is not needed. The live operations need the testbed environment, llama.cpp and the model files
(RUNBOOK, "Live-run setup"), which only the presenting Mac has; on another laptop each live screen replays its
rehearsal (`P`).

```bash
git clone --branch dec4-yashashav https://github.com/VritikaMalhotra/CMPE_295A.git
cd CMPE_295A                    # in an existing clone instead: git fetch origin && git switch dec4-yashashav
python3 -m venv ~/demo-gui-env && ~/demo-gui-env/bin/python -m pip install pyyaml
~/demo-gui-env/bin/python docs/dec4/demo/gui/server.py         # opens http://127.0.0.1:8295/
```

On Windows (PowerShell; not tried on Windows):

```powershell
py -m venv $env:USERPROFILE\demo-gui-env
& $env:USERPROFILE\demo-gui-env\Scripts\python -m pip install pyyaml
& $env:USERPROFILE\demo-gui-env\Scripts\python docs\dec4\demo\gui\server.py
```

On Debian or Ubuntu, `python3 -m venv` needs the `python3-venv` package. Checked on macOS from a fresh clone with
Python 3.9 and 3.13.

What to expect: the terminal says "live runs unavailable, replays only", which is right for a rehearsal laptop. On
a live screen press `P`: the run replays from the rehearsal file and the screen says REPLAY with its date. Run
history lists no runs (it shows the runs made on that laptop) and five reference records. Stop the server with
Ctrl-C.

Keys: `←` `→` (or a clicker's PageUp/PageDown) move between screens; on a live screen `R` runs live and `P` replays
the rehearsal. Click any step for its raw output, parsed call, tool result, classifier rule and the cluster's step
at the same position.

## Screens

| Screen | What it shows | Source |
|---|---|---|
| How a run flows | the pipeline map; each part opens its screen | `frames/pipeline.png`, as a page |
| Config and registry | the experiment file; **Expand and hash** recomputes the hash and finds it in the OSF pre-registration | `configs/experiment/hold_h1_qwen3_0p6b.yaml`, `testbed/registry.py`, `docs/preregistration_osf.md` |
| Runs on the cluster | walltime requeue (S10), training resume (S7), the Qwen3-0.6B submission log | `results/m2/`, `recorded/holdout_submissions_qwen3_0p6b.txt` |
| **Quantize** (live) | `llama-quantize --pure` BF16 → Q4_0 on this laptop; SHA-256 against the cluster's file | `gui/runs.py` |
| **BF16 vs Q4_0** (live) | the worked example's two run specs, step by step, against the cluster's recorded runs | `gui/runs.py`, `recorded/*.jsonl` |
| The cluster's runs | the same two episodes as the cluster logged them (shot 5) | `recorded/6d0869af52b4.jsonl`, `recorded/1b0b9b605f4f.jsonl` |
| Failure classes | codebook v0, proposed classes marked, worked-example counts; no κ yet | `docs/codebook_v0.md` |
| **Repair R1** (live) | the same Q4_0 file and seed with the tool-call grammar; H2 and H3 as registered, with the holdout results | `gui/runs.py`, `results/m3/rq2_holdout.json`, `rq3_holdout.json` |
| Damage map | 4-bit / BF16 failing-step ratio with 95% CI; episode success (development data) | `results/m3/damage_map_v1.json` |
| Formats and repairs | mean KL from BF16; R2b bit budgets; R3 export checks | `results/m3/kl_cuda_*.json`, `r2b_check_*.json`, `r3_export_*.json` |
| Registered tests | H1 families, RQ2 contrasts, RQ3 | `results/m3/h1_holdout.json`, `rq2_holdout.json`, `rq3_holdout.json` |
| Cost pipeline (295B) | the C4 pilot: counts, coverage, pooled timing, the CPU estimate; no repair-vs-Q4_0 cost | `results/m3/c4_pilot_summary.json`, `c4_cpu_estimate.json` |
| Trace and signals | one BF16 vs Q4_0 run as a step timeline (prompt build, prefill, decode, tool calls) and per-configuration latency, throughput, tokens, context | a live run's `events.jsonl`, or the rehearsal |
| **Token view** (live) | the break run again with llama-server's top-5 token probabilities: the first token where BF16 and Q4_0 part, and every generated token shaded by its probability | `gui/runs.py` (operation `confidence`) |
| Run history | every live run made here; episode fingerprints against the previous run, the rehearsal and the cluster's run | `gui/history.py`, `runs/demo_gui/*/*/events.jsonl` |

## Live operations

`gui/runs.py` runs them through the study's own code path (registry, `LlamaServer`, `Backend`, `run_episode`,
`StepLogger`), as `live_episode.py` does. One operation runs at a time; closing the page stops the run and its
llama-server. Output goes to `runs/demo_gui/` (not tracked).

- **quantize:** about 2 s on an M4 Pro. The output's SHA-256 equals the cluster's Q4_0 file
  (`90d6e31f…`, from the `.sha256` copied with the model).
- **break:** BF16 (`ref_qwen3_0p6b`), then Q4_0 (`h1_qwen3_0p6b_q4_0`), about 25 s. Same steps on every run on
  this laptop and llama.cpp build; identical to the cluster's run until the first sampled token differs.
- **confidence:** the break run again, with `n_probs: 5` added to each `/completion` request (in the child process
  only; `testbed/backends.py` is not changed) and the returned `completion_probabilities` kept per step. These are
  the model's probabilities before temperature and the top-k/top-p cut. Asking for them does not change which
  token is sampled: the screen checks each episode's fingerprint against the break rehearsal's (equal on this
  laptop). It is a separate operation because it adds about 4% to decode time, and the break screen shows timing.
- **repair:** Q4_0, then Q4_0 + R1 (`damage_0p6b`, repair `r1`, constraint `free`), about 20 s. The two specs
  differ only in `repair` and `constraint` (`runs.py` checks this). No timing or token counts are sent or saved for
  this operation: a repair-vs-Q4_0 cost is a confirmatory RQ4 claim, filed on OSF first.

Each live run also writes its events to `runs/demo_gui/<op>/<time>/events.jsonl`, beside the step logs; the
break run's step events carry a wall-clock span (`span`: start and end of the generate call, and when the step was
logged after its tool calls, in seconds from the episode's start). Repair runs are written without timing or tokens.

## Run history and fingerprints

`gui/history.py` reads those files back (`/api/history`, `/api/trace?id=<op>/<time>`). An episode's fingerprint is
SHA-256 over its steps in order, each step's `[turn, step, prompt_tokens_sha256, raw_text]` as compact JSON. Every
live run is compared, configuration by configuration, with the previous complete run of the same operation, with
the rehearsal file, and with the cluster's recorded run of the same spec (how many leading steps are identical).
Runs made before this was added have no `events.jsonl` and are not listed.

All three are development demonstrations, not study data. Each has a rehearsal beside the demo
(`live_rehearsal.jsonl`, `repair_rehearsal.jsonl`, `quantize_rehearsal.jsonl`, `confidence_rehearsal.jsonl`), replayed when the live run is
unavailable or on request; the screen then says REPLAY with the rehearsal's date and machine. Re-record with
`.venv/bin/python docs/dec4/demo/gui/runs.py --save <quantize|repair|confidence> <file>` (`live_episode.py --save` for break).

## Building the page

The page is a static build in `dist/` (React, TypeScript, Vite, Tailwind CSS, Radix primitives; fonts bundled, no
network at run time), so demo day needs only Python. After editing `web/src`:

```bash
cd docs/dec4/demo/gui/web && npm ci && npm run build      # writes ../dist
npm run dev                                               # hot reload on :5173, API proxied to a running server
```
