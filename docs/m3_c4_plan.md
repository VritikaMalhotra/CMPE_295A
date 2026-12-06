# C4 cost runs (H4 / RQ4): plan

Draft 2026-11-27, for the team and the advisor. Nothing has run. The registration requires the list of
"no overhead" claims (family RQ4) to be in this plan **before** the cost runs, so §4 must be agreed and committed,
and filed on OSF with any scope change, before the first C4 job.

## 1. What is registered

- **Stage C4** (prereg §3): every C1/C3 configuration on both backends, single-stream blocks on an exclusive node,
  at least 10 interleaved repetitions of a fixed 20-task cost set.
- **Costs** (§4): weight memory (file and resident), time to first token, decode tokens/s, extra tokens
  (re-prefill for R2c, grammar-forced tokens for R1), GPU energy per step (NVML, CUDA only), all on an
  exclusively allocated node. R2c also records which copy served each step, plus the probe's tokens and time.
- **H4**: R1 adds no weight memory and at most 5% to median per-step decode latency on CUDA. Any overhead falls on
  TTFT (grammar setup) and is larger on CPU. Q8_0 is about 1.9× Q4_0 weight memory. R2c is about 2.9× plus
  re-prefill tokens. R3 adds no inference cost.
- **Analysis** (§6): medians with bootstrap CIs; TOST with a ±5% margin for every "no overhead" claim (R1
  decode latency on CUDA; R3 latency vs Q4_0); Holm within family RQ4; a Pareto frontier of failure reduction
  (from H2) against each cost.

## 2. Grid and budget

51 configurations per backend: C1 has 6 models × 4 formats (24), and C3 has 3 core models × 9 repairs (27).
Each configuration × backend runs 20 tasks × 10 repetitions = 200 episodes, so the full design is
102 × 200 = 20,400 episodes.

Episode times measured on the holdout (mean wall seconds per episode; CPU used 4 cores, not an exclusive node):

| Model | CUDA, C1 (4 formats) | CUDA, C3 (9 repairs) | CPU, holdout C2 |
|---|---|---|---|
| Qwen3-0.6B | 2.8–3.5 | 2.8–4.5 | 410–610 |
| Qwen3-1.7B | 4.8–7.3 | 5.0–8.3 | 940–1,540 |
| LFM2.5-1.2B | 3.2–3.8 | 3.1–5.3 | not run |
| Qwen3-4B | 8.9–10.6 | – | not run |
| SmolLM3-3B | 12–23 (long tail) | – | not run |
| LFM2.5-2.6B | 30–46 | – | not run |

Estimates:

- **CUDA, full scope:** about 23 h of episodes, plus about 3 h for server loads (510 blocks). Run as one job
  per model, so every contrast stays on one node; 2 nodes at a time (QoS) makes about 13 h of wall time.
  **Feasible.**
- **CPU, full scope, at the measured 4-core speed:** C1 about 130 node-days and C3 about 46 node-days.
  An exclusive 32-core node will be faster, but by how much is unknown (prefill should scale with cores,
  decode much less). Even at 4× it is about 45 node-days. **Not feasible as registered** (§5).

## 3. Design choices to fix before the runs

1. **Cost set.** 20 tasks drawn from the BFCL holdout with seed 295, stratified 7 / 7 / 6 over
   `multi_turn_base`, `miss_func` and `miss_param`, without looking at any outcome. Stored as
   `results/m3/c4_cost_set.json` with its SHA-256; the runner refuses any other list (as for the holdout).
2. **Decoding.** Greedy (seed 0). Repetitions are then the same workload, so their spread is measurement noise,
   which is what the medians and TOST need. The other settings are as C1–C3 (context 40,960, at most 4,096 new
   tokens, prompt cache off, one slot).
3. **Block.** One configuration runs the 20 tasks once in a fixed order: start the server or servers, send one
   warm-up request (discarded), run the 20 episodes, record 30 s of idle power, then stop. R2c runs both
   resident copies.
4. **Interleaving.** One job per model and backend. In each repetition r = 1…10, the model's configurations run
   in a random order (seed 295 + r), logged with the repetition and block index.
5. **Exclusive nodes.** CUDA: `--exclusive` on an A100 node, using one GPU (the other three stay idle, so NVML
   energy is not shared). CPU: `--exclusive` on a `cpuqs` node, with `TESTBED_CPU_THREADS` set to the physical
   core count; the node name is logged and reused across repetitions if possible.
6. **Metric definitions.**

   | Metric | Definition |
   |---|---|
   | Decode latency | ms per generated token per step (`predicted_ms / completion_tokens`); "median per-step" = median over steps |
   | TTFT | `latency_ms − decode_ms`, request wall time minus decode, so it includes grammar setup. `prompt_ms` alone does not. |
   | Weight memory, file | GGUF bytes, from `results/m3/models_manifest.json`; R2c counts both files |
   | Weight memory, resident | Peak GPU memory of the llama-server processes (NVML per process). On CPU: peak RSS of the server (`VmHWM`) |
   | Energy | NVML counter delta per episode, divided by its steps; the block's idle power is reported, not subtracted |
   | Extra tokens, R2c | probe prompt tokens + Q8_0 re-prefill tokens per step (already logged) |
   | Extra tokens, R1 | see §6, item 3 |

7. **Analysis code first.** `analysis/rq4_tests.py` and its unit tests are written, run on pilot data and
   committed before any C4 run, as done for H1–H3.

## 4. Proposed family RQ4 ("no overhead" claims, TOST ±5%, Holm within the family)

Each claim compares a treatment's median with Q4_0's. TOST checks that the ratio stays within ±5%, using a
stratified bootstrap over tasks, with the 3 core models as strata.

| # | Claim | Metric | Backend |
|---|---|---|---|
| 1 | R1 adds ≤ 5% decode latency vs Q4_0 | ms per token | CUDA |
| 2 | QAD-KL adds no latency vs Q4_0 | ms per token | CUDA |
| 3 | QAD-KL+CE adds no latency vs Q4_0 | ms per token | CUDA |
| 4 | QAD-KL adds no latency vs Q4_0 | ms per token | CPU |
| 5 | QAD-KL+CE adds no latency vs Q4_0 | ms per token | CPU |

Claims 4–5 depend on the CPU scope (§5). Reported without tests:

- R1's TTFT overhead (CUDA and CPU), and whether it is larger on CPU.
- File and resident memory ratios against the predictions (Q8_0 1.9×, R2c 2.9×, R1 1.0×).
- R2c's extra tokens.
- R3 TTFT.
- The Pareto frontiers.

Open point: whether claim 1 is "within ±5%" (two-sided TOST, as registered) or "at most +5%" (one-sided, the
literal H4 wording). I'd recommend two-sided, since it's what the registration's analysis section says.

## 5. CPU scope: option C chosen (deviation, to be filed on OSF before the runs)

**Decision 2026-11-27 (Ekant): option C.** The CPU arm runs the 21 claim configurations below; CUDA keeps the
full registered scope (all 51). This narrows C4 and is a deviation: it goes into the Dec 9 OSF update with the
RQ4 claim list, before any C4 job. The Dec 8 pilot measures the real CPU speed. If option C still does not fit
in about 3 days on 3 nodes, the repetitions stay at 10 and the plan is revisited before filing, not after.

The registered CPU arm (all 51 configurations) cannot finish in any reasonable time. Options:

| Option | CPU configurations | Estimate (4 cores ÷ assumed 4× speedup) | What it keeps |
|---|---|---|---|
| A. As registered | 51 | about 45 node-days | everything |
| B. Core models only | 39 (3 models × 4 formats + 9 repairs) | about 16 node-days | all repairs on CPU |
| C. Claims-only (recommended) | 21 (3 core models × BF16, Q4_0, R1, Q8_0, R2c, QAD-KL, QAD-KL+CE) | about 9 node-days, about 3 days wall on 3 nodes | every H4 statement and both CPU claims |

Any reduction is a deviation and needs an OSF update before the runs. A 1-day pilot (below) replaces the
assumed 4× with a measurement before the scope is filed.

## 6. Code still to write

1. **C4 driver** (`testbed/cost_run.py`, `configs/experiment/c4_*.yaml`, a Slurm template with `--exclusive`):
   blocks, interleaving, warm-up, idle-power window, repetition and block logging, cost-set hash check.
   Reuses the existing server, backend, runner and `GpuMeter`.
2. **Profiler additions** (`testbed/profiler.py`): per-process GPU memory, CPU peak RSS, idle power.
3. **R1 grammar-forced tokens.** llama-server does not report them. Options:
   - (a) Report R1's change in completion tokens vs Q4_0 per step. Simple, but it's a proxy.
   - (b) Replay each R1 step offline with the grammar sampler and count the tokens the grammar fully
     determined. Exact, but more work.

   I recommend (a), disclosed as a proxy.
4. **Analysis** (`analysis/rq4_tests.py` and tests): medians, stratified bootstrap CIs, TOST, Holm, memory ratios,
   Pareto frontiers against the RQ2 holdout effects.

**Status 2026-11-30** (Yashashav, covering for Ekant; branch `dec4-yashashav`, PR #12, for Ekant's review):

1. **Driver:**
   - `testbed/cost_run.py`, plus `slurm/c4.sbatch.tmpl` (`--exclusive`, `--mem=0`, walltime requeue).
   - The experiment files `configs/experiment/c4_{cuda,cpu}_*.yaml` are written by `scripts/make_c4_configs.py` from
     the registered C1–C3 files: same model files, server settings and greedy decoding.
   - **Scope:** CUDA 51 configurations (6 files), CPU option C 21 (3 files).
   - **Blocks:** one block is one configuration over all 20 tasks. `RunSpec.config_key` also hashes the benchmark,
     so blocks use their own key.
   - **Guards:**
     - Confirmatory files stop before any server starts until `c4.registered` holds the OSF filing date.
     - They run only on the cost set, with its SHA-256 checked.
2. **Profiler** (`testbed/profiler.py`):
   - `ServerMeter`: GPU memory per server process (NVML; R2c's two servers summed), and peak RSS (`VmHWM`) read
     before the servers stop.
   - `idle_power`: the 30 s window.
3. **R1:** option (a), as `r1_extra_tokens_proxy` in `analysis/rq4_tests.py`, labelled a proxy. Decision 3 (§8) is
   still open.
4. **Analysis:** drafted (see `docs/m3_tracking.md`).
5. **Tests:** `tests/test_cost_run.py` runs driver → tables → `rq4_tests.analyse` on fake servers, and checks that
   all 5 claims are tested.

**Exclusive nodes (§3.5): not available on the CoE cluster.** Found 2026-11-30 (`scontrol show partition`):
- **Oversubscription:** every partition has `OverSubscribe=FORCE:4`.
- **CPU cap:** `gpuqs/gpuqm/gpuql` cap a job at 56 CPUs, and an A100 node has 64, so `sbatch --exclusive` on an A100
  node is refused ("Requested node configuration is not available").
- **CUDA instead:** the job takes all 4 GPUs of the node (`--gres=gpu:a100:4`), so no other GPU job fits. It also
  takes 56 CPUs and all memory, and uses one GPU, as planned.
- **CPU:** still asks for `--exclusive` on `cpuqs`.
- **Every block records any other job on its node** at its start and end (`node_jobs_*`), so the analysis can flag or
  drop shared blocks.
- **To file:** this goes in the OSF update as a deviation from "exclusively allocated node".

**Compute choice (2026-11-30).**
- **CUDA:** A100, as the registration names (`docs/preregistration_osf.md`, "CUDA (A100)"). `gpuqs` also has three
  1-GPU H100 nodes (g16, g18, g19), but moving C4 there would be a further deviation.
- **Partitions not used:** `condo` (the login banner's "Faculty queue") and `nsfq` (NSF-grant nodes run by the SJSU
  HPC NSF committee). Slurm accepts our jobs there, but they are not ours without permission.
- **CPU:** every `cpuqs` node is the same (c1–c20, 2 × 14 cores, hyperthreading), so the CPU arm runs on a whole
  c-node with **28 threads fixed**. The CPU smoke and pilot showed greedy output depends on the thread count: R1
  `multi_turn_base_88` took 4 steps on 8 threads and 12 on 28. The job stops on a node with fewer cores, and the
  manifest records the CPU model.

**CPU timing from the pilot and the split (2026-11-30, final).**
- **Pilot:** CPU job 177044 on c11 (28 threads) and CUDA job 177056 on cs001 both finished: 40 episodes each, every
  metric recorded (coverage 1.0), no other job on either node (`results/m3/c4_pilot_summary.json`). A CPU block takes
  about 57 minutes for 20 episodes; its warm-up about 30 s.
- **Measured speed:** on a whole c-node (28 threads), prompt processing ran 3.1× and decoding 3.8× the speed of the
  4-thread C2 runs. Time-weighted, 3.12× (C2's median rates applied to the pilot's 151 Q4_0 steps, against their
  measured time). Prompt processing is 93% of CPU time. The earlier 3.3× / 4.0× came from the first 8 episodes.
- **Option C estimate:** `scripts/estimate_c4_cpu.py` → `results/m3/c4_cpu_estimate.json`. It reads only Q4_0 from
  the pilot.
  - **Cost model:** CPU time is 93% prompt processing, so cost follows prompt tokens. From C2, 4-thread seconds per
    prompt token for BF16 and Q4_0. Each configuration's prompt tokens per episode come from its own C1/C3 CUDA
    holdout runs. Divide by 3.12, multiply by 200 episodes per configuration, and add 35 s per block.
  - **R2c:** each step's prompt is processed twice, once by the routing probe and once by the copy that answers
    (35–56% of steps go to Q8_0). So R2c costs more than BF16: about 1.3× BF16 per episode on Qwen3, and
    1.4–1.5× on LFM2.5-1.2B.
  - **Missing measurements:** Q8_0 has no CPU measurement, so it is costed as BF16 (high) or Q4_0 (low).
    LFM2.5-1.2B has no CPU run, so its per-token cost is interpolated by size between the two Qwen3 models.
  - **Result:** about **362–382 node-hours**. At the high end: Qwen3-0.6B 71, LFM2.5-1.2B 144, Qwen3-1.7B 167.
- **Account limit:** `cpuqs` QoS `cpu200` allows 200 CPUs per user, so 3 whole c-nodes (168 CPUs) at a time.
  - Any other `cpuqs` job on this account using more than 32 CPUs during the run leaves room for only 2 C4 nodes,
    which pushes the wall time to about 8 days or more. The slot monitor uses 2.
  - The partition's time limit is 5 days 1 hour. LFM2.5-1.2B (about 136–144 h) needs one requeue, which reruns the
    cut block.
- **Split (user decision 2026-11-30):** Qwen3-1.7B runs as two jobs, repetitions 1–5 and 6–10
  (`c4.rep_groups`), on identical c-nodes with 28 threads fixed. Each repetition still runs all 7 configurations
  interleaved on one node; each block records the node and CPU model.
- **Submission order:** 1.7B (1–5), 1.7B (6–10), LFM2.5-1.2B, then Qwen3-0.6B, which starts when a node frees.
- **Expected wall time:** about 147–154 h (6.1–6.4 days) once nodes are free, against 157–167 h unsplit.
  - **Critical path:** one 1.7B half followed by Qwen3-0.6B.
  - **LFM2.5-1.2B** is within about 7% of the critical path. Its estimate is interpolated, so it could become the
    critical path.
- **Against §5:** option C was estimated at about 3 days on 3 nodes. Measured, it is about 6 days, so §5's rule
  applies: the plan is revisited before filing. It still fits the Dec 10–20 CPU window in §7 if the three nodes
  start by about Dec 13. **Decision:** Ekant and the advisor (Dec 4).
- **To file:** a deviation from "one job per model and backend" (§3.4).

**Resident memory, from the CUDA smoke run (job 177023):**
- **What NVML counts:** per-process GPU memory is the whole server: weights, the KV cache at context 40,960, and
  compute buffers.
- **Qwen3-0.6B Q4_0:** 5.6 GB resident against a 0.43 GB file.
- **Consequence:** a resident Q8_0/Q4_0 ratio will be far below the predicted 1.9×, which is a statement about weights.
- **Proposed:** test the predictions on file bytes; report resident memory in absolute terms and as the difference
  from Q4_0 (the KV cache and buffers are the same within a model).
- **Decision:** for Ekant and the advisor, with the claims.

**Pilot:** `configs/experiment/c4_pilot_qwen3_0p6b.yaml`.
- **Tasks:** 20 *development* tasks in `results/m3/c4_pilot_tasks_dev.json`, drawn by
  `scripts/draw_c4_cost_set.py --pilot` (seed 295, 7/7/6, none in the holdout), not the cost set. Nothing
  confirmatory is measured before the filing.
- **Summary** (`c4.collect=true`): episode wall time per backend, the CPU/CUDA speedup and metric coverage. No
  repair-vs-Q4_0 ratio.
- **Disclosure:** ad hoc timing checks during the pilot printed per-configuration prompt and decode rates and
  episode wall times for R1 and Q4_0, on the development tasks. The rates were within 1% of each other on both
  backends, and the mean episode wall times within 6%. No cost-set data exist. The note is here because two choices are
  still open: whether claim 1 is two-sided or one-sided, and the ratio statistic. The ±5% margin is registered.

## 7. Timeline (after the Dec 3–4 deadlines)

| When | What |
|---|---|
| Dec 5–8 | Driver, profiler additions, analysis code, unit tests; draw the cost set |
| Dec 8 | Pilot: 1 repetition of Qwen3-0.6B Q4_0 and R1 on CUDA, and on an exclusive CPU node (measures the CPU speedup and checks every metric) |
| Dec 9 | Confirm option C against the pilot speed and fix the RQ4 claim list; commit this plan; file the OSF update (claims, plus any deviation) |
| Dec 10–11 | CUDA runs (about 13 h on 2 nodes) |
| Dec 10–20 | CPU runs (option C: about 3 days on 3 nodes; measured about 6 days, see the §6 status) |
| After the runs | `analysis/rq4_tests.py` on the C4 data, then the H4 results doc |

## 8. Decisions needed

1. ~~CPU scope~~: **C, decided 2026-11-27** (§5); filed on OSF Dec 9 with the claims.
2. The RQ4 claim list (§4), and whether claim 1 is two-sided.
3. R1 extra tokens: proxy (a) or exact replay (b).
4. Greedy decoding and the TTFT definition (§3); both are recommended as written.
