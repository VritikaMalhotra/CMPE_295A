# M3 tracking: run results and next phase

Living tracker for the damage-map phase (M3, due 2026-12-04). Counts come from `scripts/run_status.py` run on
the cluster against `/scratch/cmpe295-bertin/runs/` (`results/m3/run_status.json`), never typed in.
Development data only: the registered test runs after the pre-registration is filed.

Last refresh: **2026-11-18T22:27-08:00** (Ekant's account, read-only over the group folder).

## 1. BF16 references (M2): complete

| Model | Finished / 2,505 | Excluded | FR-E2 |
|---|---|---|---|
| Qwen3-0.6B | 2,502 | 3 | pass (Qwen3 total 7,506 / 7,506) |
| Qwen3-1.7B | 2,502 | 3 | pass |
| Qwen3-4B | 2,504 | 1 | pass |
| LFM2.5-1.2B | 2,495 | 10 | pass, 2,494 / 2,494 (rerun 2026-11-16) |
| LFM2.5-2.6B | 2,504 | 1 | pass, 2,504 / 2,504 (rerun 2026-11-16) |
| SmolLM3-3B | 2,458 (98.1%, under the 99% bar) | 47 | pass, 2,456 / 2,456 after decision 17 (2026-11-16) |

## 2. H1 4-bit damage cells

| Cell | Finished / 2,505 | Excluded | Pending | Status |
|---|---|---|---|---|
| Qwen3-0.6B Q4_0 | 2,501 | 4 | 0 | done (Nov 10) |
| Qwen3-0.6B Q4_K_M | 2,504 | 1 | 0 | done (Nov 10) |
| Qwen3-0.6B IQ4_XS | 2,498 | 7 | 0 | done (Nov 10) |
| Qwen3-1.7B Q4_0 | 2,382 | **123** | 0 | done (Nov 12); 4.9% excluded, see §4 |
| Qwen3-1.7B Q4_K_M | 2,496 | 9 | 0 | done (Nov 12) |
| Qwen3-1.7B IQ4_XS | 2,480 | 25 | 0 | done (Nov 12) |
| LFM2.5-1.2B Q4_0 | 2,498 | 7 | 0 | done (Nov 12) |
| LFM2.5-1.2B Q4_K_M | 2,119 | 0 | 386 (τ² retail) | **resubmitted 2026-11-16** |
| LFM2.5-1.2B IQ4_XS | 2,056 | 4 | 445 (τ² retail) | **resubmitted 2026-11-16** |
| Qwen3-4B × 3 formats | 0 | 0 | 7,515 | **submitted 2026-11-16** |
| SmolLM3-3B × 3 formats | 0 | 0 | 7,515 | **submitted 2026-11-16** |
| LFM2.5-2.6B × 3 formats | 0 | 0 | 7,515 | **submitted 2026-11-16** |

### 2026-11-16 resubmission (LFM2.5-1.2B Q4_K_M and IQ4_XS)

- **Why they stopped:** on 2026-11-12 between 21:19 and 23:15 the simulated user became unreachable
  (`ServiceUnavailableError`, `BrokenPipeError`). The runner stopped τ² scheduling as designed and left the
  episodes pending. The arrays ended on 2026-11-13 at 01:00 and nobody resubmitted them.
- **How:** fresh clone at the runs' commit `8d94524` (`/scratch/cmpe295-bertin/src/015945761/rerun-8d94524`),
  `scripts/tau2_submit.sh h1_lfm2p5_1p2b_q4_k_m h1_lfm2p5_1p2b_iq4_xs`. Planning matched the existing
  experiment hashes (`dac01ff9a0`, `52af219f58`), so only pending episodes run.
- **Jobs (Ekant's account):** simulator 120510 (A100, cs004); agents 120511 (Q4_K_M, 1 task) and 120513
  (IQ4_XS, 3 tasks); reports 120512, 120514; simulator stop 120515.
- **Next:** refresh `run_status.json` when the reports finish; check the exclusion counts.

### 2026-11-16 submission: the 9 remaining H1 cells

- **Configs:** `configs/experiment/h1_{qwen3_4b,smollm3_3b,lfm2p5_2p6b}_{q4_0,q4_k_m,iq4_xs}.yaml`, derived from each
  BF16 reference exactly as the existing H1 configs (only name, variant and model file differ).
- **How:** clone of `m3-damage-runs` at `7476c23` (`/scratch/cmpe295-bertin/src/015945761/m3-damage-runs`; runner
  code identical to `8d94524`), `scripts/tau2_attach.sh` onto simulator 120510, so all 11 arrays share one
  simulated user and stay within the 2-node QoS.
- **Jobs (Ekant's account), agents / report:**

| Cell | Run dir | Agents | Report |
|---|---|---|---|
| Qwen3-4B Q4_0 | `h1_qwen3_4b_q4_0/12141ac1a9` | 120547 | 120548 |
| Qwen3-4B Q4_K_M | `h1_qwen3_4b_q4_k_m/828a67648f` | 120549 | 120550 |
| Qwen3-4B IQ4_XS | `h1_qwen3_4b_iq4_xs/494b882fbb` | 120551 | 120552 |
| SmolLM3-3B Q4_0 | `h1_smollm3_3b_q4_0/6002a19027` | 120553 | 120554 |
| SmolLM3-3B Q4_K_M | `h1_smollm3_3b_q4_k_m/4d7c2962b3` | 120555 | 120556 |
| SmolLM3-3B IQ4_XS | `h1_smollm3_3b_iq4_xs/f27453f6dd` | 120557 | 120558 |
| LFM2.5-2.6B Q4_0 | `h1_lfm2p5_2p6b_q4_0/3aa6ba0c98` | 120559 | 120560 |
| LFM2.5-2.6B Q4_K_M | `h1_lfm2p5_2p6b_q4_k_m/01063262a7` | 120561 | 120562 |
| LFM2.5-2.6B IQ4_XS | `h1_lfm2p5_2p6b_iq4_xs/dbae64a12c` | 120563 | 120564 |

- **Simulator stop:** 120515 → 120566 → 121863 → **122012**, which waits for all 11 arrays.
- **2026-11-16 22:15 restart.** No agent task had started (cs003 and cs004 full; cs001 and cs002 excluded). The
  administrator reported cs001 fixed and cs002 usable without GPU 0. cs001 GPUs 0–2 passed a llama.cpp smoke test
  (jobs 121849–121851), so every pending array now excludes only cs002 (Slurm still hands out cs002's GPU 0).
  The first LFM2.5-1.2B tasks on cs001 then failed: the simulated-user SQLite caches in Yash's run directories were
  `rw-r-----` (written via his `gpusafe` wrappers, not `scripts/hpc_env.sh`, which sets `umask 0007`), so the cache
  layer crashed and the agent saw "Connection error". Fix: the 12 cache files replaced by group-writable copies
  (row counts checked; originals kept in `simuser_cache_orig_017856371/`); the 8 one-attempt retry records and
  2 partial step files from the failed tasks removed, so no episode was excluded. Resubmitted: Q4_K_M 121861
  (report 121862), IQ4_XS 122010 (report 122011); simulator stop now 122012 (waits for all 11 arrays).
- **2026-11-17 08:29: simulator crash.** After 13.5 h, 120510's llama-server segfaulted (exit -11). No retry records
  were written after the crash, so no episode was excluded. Recovery (08:40–08:55): every pending τ² array task held
  (tasks 6–11 of the 12-task arrays, 121861, 122010), a new simulator **130139** started at the same endpoint path,
  pending BFCL tasks set to `Nice=1000` so τ² uses the simulator first, held tasks released. SmolLM3 Q4_K_M task 6
  (idle, waiting for an endpoint) cancelled and resubmitted as 130146. Cells whose arrays had ended with τ² episodes
  pending were attached to 130139: Qwen3-4B Q4_0 (2 pending) 130161, Q4_K_M (1) 130163, IQ4_XS (36) 130165,
  SmolLM3 Q4_0 (622) 130167. Simulator stop now **130169** (scancels 130139 after all arrays).
- **Progress 2026-11-17 08:38:** Qwen3-4B Q4_0 2,503 / Q4_K_M 2,501 / IQ4_XS 2,464 finished; SmolLM3 Q4_0 1,860,
  Q4_K_M 485; SmolLM3 IQ4_XS and all LFM2.5-2.6B cells not started; LFM2.5-1.2B Q4_K_M 2,119 / IQ4_XS 2,111.
- **2026-11-17 18:42: second simulator crash.** 130139's llama-server segfaulted (exit -11) after 10 h, like 120510
  after 13.5 h. No retry records after the crash; no episode excluded. By 2026-11-18 12:12 every BFCL episode of all
  18 H1 cells was finished; 2,707 τ² episodes were pending in 11 cells (`results/m3/run_status.json`, 12:14).
  Resubmitted with `scripts/tau2_submit.sh` (all 11 experiments, existing run directories): simulator **149848**
  (cs001), arrays 149849–149869 (odd), reports 149850–149870 (even), stop 149871.
- **2026-11-18: simulated-user auto-restart** (commit 8a9b02e). `slurm/simuser.sbatch` restarts a crashed service on a
  new port and rewrites the endpoint; agents (`SimStack.reconnect`) wait for it, switch over and re-run the
  interrupted episode (at most 3 times; an outage is never an attempt). Rolled out by cancelling the 12:14 batch
  (simulator 149848 crashed after 2 min) and resubmitting all 11 cells: simulator 149942, arrays 149943–149963 (odd),
  reports 149944–149964 (even). In production: 149942 crashed at 12:22:10 and served again at 12:22:35; agents
  reconnected. Both quick crashes were on cs001 GPU 0, so the simulator moved to **150003 on cs003** (same endpoint;
  agents reconnected); simulator jobs now exclude cs001. By 12:45: 0 agents stopped τ² scheduling, 13 reconnects.
  Simulator stop **150067** (cancels 150003 after all 11 arrays). Leftovers after this batch (e.g. Qwen3-4B Q4_0,
  1 episode with 2 HTTP-500 attempts) need one more `tau2_submit.sh` pass.
- **2026-11-18 22:25: grid nearly complete.** The 12:14 batch finished all but **23 τ² episodes** in 6 cells (each with
  1–2 recorded HTTP-500 / decode attempts, decision 15). Simulator 150003 crashed 21 times in 9 h on cs003 and stopped
  at the 20-restart cap: the crashes follow load, not cs001. 87 agent reconnects, 4 stops (after the simulator gave
  up). All 34 exclusions in the batch were empty simulated-user replies (decision 16). Restart cap raised to 200
  (9034904). Final pass: simulator **153714**, arrays 153715–153725 (odd), stop 153727.
- **2026-11-19 00:05: final pass left 19 τ² episodes.** It finished 4 of the 23 (now pending: SmolLM3 Q4_0 10,
  Q4_K_M 3, IQ4_XS 3; LFM2.5-2.6B Q4_0 1, Q4_K_M 1; Qwen3-4B Q4_0 1; 16 of 19 are telecom). Simulator 153714
  segfaulted (-11) **16 times in 26 min** with only ~6 agents. Several crashes came within a minute of a restart
  with no request logged, so the same episodes appear to crash it every time: seeded agents replay the same
  conversation to the same simulator request. The agents gave up after 3 reconnects per episode (6 stops,
  36 reconnects). The log also shows 56 HTTP-500 peg-native parse failures (decision 15 attempts). 
- **2026-11-19 00:40: decision 18.** The crash reproduced with a single-slot simulator and no prompt cache (154012:
  3 crashes in 4 min, each right after a malformed user-tool call returned HTTP 500), so it is request-specific.
  Applied `scripts/exclude_sim_crash.py`: **11 episodes excluded as SimulatorCrash** (at least 3 outages each in the
  agent logs). The other **8** (SmolLM3 Q4_0 3, Q4_K_M 3, IQ4_XS 2; 3 of 4 attempts used, 0–2 outages) get one more
  ordinary attempt: simulator **154052**, agents 154053/154055/154057, stop 154059. Reports rerun for the 3 now
  complete cells (154066–154068). Advisor to confirm decision 18.
- **2026-11-19 00:22: H1 grid complete (18/18 cells, 0 pending).** The final ordinary attempt (154052, then 154087
  for one episode on 3 attempts) ran with no simulator crashes; all 8 episodes failed a 4th time with HTTP 500
  (decision 15) and are excluded under the registered rule. Final SmolLM3 exclusions: Q4_0 47, Q4_K_M 34,
  IQ4_XS 40. Reports rerun for every touched cell. Next: damage previews for damage map v1 (Dec 4).
- **2026-11-19 10:03: damage map v1 (preview).** `scripts/damage_previews.sh` (job 155749, 788f179) built the
  step-level damage table, which-tasks-fail (mean ± 1 SD over seeds) and worked examples for all six models
  (`docs/damage_previews/`), plus the cross-model map `docs/m3_damage_map_v1.md` / `docs/figs/damage_map_v1.png`.
  Any-failure amplification with 95% CI excluding 1, more failures: SmolLM3 Q4_0 1.33, Qwen3-0.6B IQ4_XS 1.25,
  Qwen3-1.7B Q4_0 1.22, LFM2.5-1.2B Q4_0 1.16, Qwen3-1.7B Q4_K_M 1.08, SmolLM3 IQ4_XS 1.05. Fewer: LFM2.5-1.2B
  Q4_K_M 0.86, LFM2.5-2.6B Q4_K_M 0.91. Qwen3-4B shows no step-rate damage in any format, but success still drops
  (8.6% BF16 to 6.5–7.9%). Q4_0-pure lowers success in every model. Development data, not confirmatory.
- **Risk:** gpt-oss llama-server crashes (13.5 h and 10 h on cs004; minutes on cs001 GPU 0). Now handled by the
  restart loop; if the simulator job itself ends (200 restarts or walltime), rerun the same `tau2_submit.sh` command. If it ends first, τ² episodes stay
  pending (resumable): resubmit with `scripts/tau2_submit.sh <experiments>` from the same clone.

## 3. Next phase: plan to M3 (2026-12-04)

| Item | Owner (WB2) | Target | Status |
|---|---|---|---|
| Finish LFM2.5-1.2B Q4_K_M / IQ4_XS | Ekant | 2026-11-18 | done |
| Run H1 cells for Qwen3-4B, SmolLM3-3B, LFM2.5-2.6B | Ekant | ~2026-11-20 | done: H1 grid 18/18, 0 pending (2026-11-19) |
| Damage previews, all six models | Ekant | – | done (job 155749) |
| R1 grammars per tool-call format | Ekant | – | built (B2) |
| R2 variants (R2b layer-selective) | Yashashav (resumed by Ekant) | 2026-11-22 | **done for all three core models** (2026-11-20): Qwen3-1.7B 5.52 bpw, LFM2.5-1.2B 5.57 bpw, both FR-E10 pass and KL-checked on both backends (`docs/m3_results.md`). Yashashav's 112007–112014 can be cancelled |
| R3 QAD training | Yashashav (trainer, pilot and runs by Ekant) | – | **done** (2026-11-21): 9 runs, 12 GGUF files exported code-exact and KL-checked on both backends (`docs/m3_results.md`, `results/m3/r3_*.json`) |
| Label 300 pilot steps, second labeler, kappa → codebook v1 | Vritika, Ekant | – | label kit ready |
| Damage map v1 | Vritika | 2026-12-04 | preview done (`docs/m3_damage_map_v1.md`); **panel B scale fixed 2026-11-30** (Yashashav, `dec4-yashashav`): small multiples, one y-axis per model from 0, since LFM2.5-2.6B (~50%) flattened the other five (1–9%); data and panel A unchanged |
| File OSF pre-registration | Vritika / Ekant | – | **filed 2026-11-22** (https://osf.io/xwq5y, embargoed to 2027-11-22; `results/m3/osf_registration.json`). Confirmatory stages C1–C3 can be submitted |
| Report Ch. 1–2 draft to advisor | team | **2026-11-24** | full draft v1 (2026-11-19): `docs/dec4/CMPE295A_Report_Ch1-2_draft_2026-11-19.docx`, built by `docs/dec4/report/build_report.py`; team review, then send |
| Holdout configs (C1, C2) | Ekant | – | done (`01e4272`); submit after filing |
| Stage C3 repair configs | Ekant | before C3 | **done**: 9 repairs × 3 core models incl. R2c (implemented 406d7f8, smoke-tested), 40,500 specs, hashes in prereg §7 (cf928c8) |
| **Confirmatory runs C1–C3** | Ekant | – | **done 2026-11-27** except 2 CPU episodes left open (final counts at the end of this row); **submitted 2026-11-24** (`scripts/submit_holdout.sh`, log `$TESTBED_OUT/holdout_submissions.txt`): C1 refs 167317–167327 (odd), C1 4-bit 167329–167339 after refs, C2 CPU 167341/167343 and C3 167345–167349 after C1; A100s, cs002 excluded; every experiment hash matches prereg §7. **Second share from account 019106997** (same script, 2026-11-24 14:35): arrays 167360–167393, same hashes and stage order; per-config locks split the work, so each account's 2-node limit adds capacity. **Run-order note (2026-11-24 22:58):** the dependency chain is per account, and an account's reference tasks exit in seconds when the other account holds or has finished their configurations, so 015945761's first Q4_0 task (Qwen3-0.6B, 400 episodes) ran after that model's reference was complete but while LFM2.5-2.6B's reference was still running. Consistent with prereg §5 (the inclusion set is fixed from the references before any 4-bit cell is analysed). Status then: 5 of 6 references complete, LFM2.5-2.6B 1,414/1,500; 4-bit 400/27,000; no retries or failures. **Final (`scripts/run_status.py`, 2026-11-27 10:37):** C1 refs 9,000/9,000, C1 4-bit 27,000/27,000, C3 40,500/40,500 (hashes 7877ed438f, d09d07829b, 3a7fd77597), all 0 excluded; C2 Qwen3-1.7B 400/400; C2 Qwen3-0.6B **398/400**: Q4_K_M 98/100, episodes `e769f7ffc34e` and `ed08f262b42c` hit the 900 s read timeout on c5 (2026-11-25) and again on c4 in rerun 171720 (2026-11-27), so 2 of 4 attempts each: open, not excluded. **Left at 398/400 (decided 2026-11-27)**; to close them, resubmit that run's `array.sbatch` (pending config only); the timeout stays as registered. Every run has a `report.md`; the Qwen3-0.6B 4-bit report job 167330 died at start (no log) and was rerun as 171722; the CPU Qwen3-0.6B report was rebuilt by 171721. Run folders `70e1289134`, `91c2e05fc3`, `5f17ad0746` under `hold_c3_*` are not prereg hashes and are not counted |
| **H1 tests on the holdout** | Ekant | – | **run 2026-11-27** (Slurm 172340, code `d88f48d`, `analysis/h1_tests.py` written after registration: the frozen code had no permutation test, Holm or GEE; deviation note `docs/m3_h1_tests_deviation.md`, dev check `docs/m3_h1_tests_dev_check.md`). Results `docs/m3_h1_holdout.md`: H1 14/18, H1-tep 0/15, H1-loc 1/6 (IQ4_XS step type), H1-cpu 4/6, H1-sens 10/18. Inclusion sets built first (`5d31512`): 5 of 6 models under 120 included tasks. **Open:** advisor decision on confirmatory vs exploratory label. **OSF:** all three deviation notes submitted 2026-11-27 as a registration update of xwq5y (justification + note text appended to "Context and additional information"; registered fields unchanged); accepted 2026-11-27 (OSF notification, 11:54 PM). |
| **H2 / RQ2 tests on C3** | Ekant | – | **run 2026-11-27** (Slurm 172344, code `ea72e4c`, `analysis/rq2_tests.py` written after registration; deviation note `docs/m3_rq2_tests_deviation.md`, dev check `docs/m3_rq2_tests_dev_check.md`). Results `docs/m3_rq2_holdout.md`: 7/7 directional contrasts supported (R1 format failures ratio 0.02; Q8_0 0.78; QAD-KL+CE vs train-longer 0.83); R1 and R2b (vs Q5_0) significantly lower on any failure; contrast 7 R2c vs Q8_0 equivalence not shown (−23.5 success pts on the 51 included clusters). **Open:** advisor decision on the label. **OSF:** all three deviation notes submitted 2026-11-27 as a registration update of xwq5y (justification + note text appended to "Context and additional information"; registered fields unchanged); accepted 2026-11-27 (OSF notification, 11:54 PM). |
| **H3 / RQ3 tests** | Ekant | – | **run 2026-11-27** (Slurm 172361, code `b437791`, `analysis/rq3_tests.py` written after registration and after H1/RQ2 were read; deviation note `docs/m3_rq3_tests_deviation.md`). Results `docs/m3_rq3_holdout.md`: **0/3 supported**. R1 closes 0.00 of the success gap but 0.30 of the failure gap (D −0.30, significant in the opposite direction); Q8_0 D −0.12 and QAD-KL+CE D +0.02, both n.s. Success gap is only 2.0 pts (BF16 3.8% vs Q4_0 1.8%). **Open:** advisor decision on the label. **OSF:** all three deviation notes submitted 2026-11-27 as a registration update of xwq5y (justification + note text appended to "Context and additional information"; registered fields unchanged); accepted 2026-11-27 (OSF notification, 11:54 PM). |
| **H4 / C4 cost runs** | Ekant | – | **planned 2026-11-27** (`docs/m3_c4_plan.md`, not run). CUDA full scope ≈ 13 h wall on 2 exclusive A100 nodes; registered CPU arm (51 configs) ≈ 45+ node-days, so **CPU scope C chosen 2026-11-27** (21 claim configs: 3 core models × BF16, Q4_0, R1, Q8_0, R2c, QAD-KL, QAD-KL+CE), a deviation to file on OSF Dec 9 before any C4 job. **Open:** RQ4 claim list (must be fixed before the runs), R1 extra-token measure; driver, profiler additions and `analysis/rq4_tests.py` to write; pilot Dec 8. **Cost set drawn 2026-11-30** (Yashashav, `dec4-yashashav`): `results/m3/c4_cost_set.json`, 20 holdout tasks, seed 295, 7/7/6, `scripts/draw_c4_cost_set.py --check` redraws it; tests in `tests/test_c4_cost_set.py`. **`analysis/rq4_tests.py` drafted** (same day): the 5 claims of plan §4, TOST on the log ratio with a stratified bootstrap CI, Holm, one-sided option for claim 1, reported TTFT/memory/extra tokens/energy/Pareto; proposed statistic and input schema in its docstring, to fix with the claims on Dec 9; synthetic planted-effect tests in `tests/test_rq4_tests.py`. **C4 code written 2026-11-30** (Yashashav, covering for Ekant, PR #12): driver `testbed/cost_run.py` + `slurm/c4.sbatch.tmpl`, experiment files from `scripts/make_c4_configs.py` (CUDA 51, CPU option C 21; confirmatory files refuse to run before the OSF filing), profiler `ServerMeter`/`idle_power`, R1 proxy (option a) in `rq4_tests.py`; pilot on 20 development tasks (`results/m3/c4_pilot_tasks_dev.json`, no holdout task); tests `tests/test_cost_run.py` (plan §6 status). **Pilot done 2026-11-30** (jobs 177044 CPU, 177056 CUDA): every metric recorded, no co-tenants; whole-node CPU 3.12× the 4-thread C2 speed; option C ≈ 362–382 node-hours (prompt-token cost model; R2c prefills every prompt twice), ≈ 6.1–6.4 days on 3 c-nodes with Qwen3-1.7B split over two (`scripts/estimate_c4_cpu.py`, `results/m3/c4_cpu_estimate.json`). That exceeds plan §5's "about 3 days", so the scope is revisited before filing (Dec 4 agenda) |
| Demo recording | team | 2026-12-03 | storyboard done |
| Canvas submission / Project Expo | team | 2026-12-04 / 2026-12-11 | – |

## 4. Open issues

- **Advisor decisions** 1–17, S16-1 and S16-4: **confirmed as proposed** (recorded 2026-11-16 in
  `docs/m2_decisions.md`). Decision 17 done 2026-11-16 (replay aligned, FR-E2 now passes for all six models).
  Follow-ups: decision 13 (CPU arm on the fixed subset); Nov 13 meeting notes still to be written in `meetings/`.
- **Qwen3-1.7B Q4_0: 123 exclusions** (BF16: 3), mostly empty simulated-user replies. The deck's count (59) is
  out of date. Bears on decision 16: excluding agent-caused empty replies can hide quantization damage.
- **Cluster queue (Yashashav to cancel):** `r2b-build` 112007 / 112012 will never start, so the `kl-check`
  jobs 112008, 112009, 112013, 112014 behind them won't either. Superseded by the 2026-11-19 resume (156550–156558).
- **Throughput:** the H1 grid is done; for the holdout (36,000 BFCL episodes, no simulator) each member submitting a
  share (`shard=i/n`) is still the fastest path under the two-node QoS.
