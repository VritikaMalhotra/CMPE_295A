# Dec 4 "Demonstrate Early Prototype to Advisor": storyboard v2 (2026-11-30)

v2 replaces v1 (Ekant, 2026-11-09). What changed: the project moved past the M3 plan. The H1 grid is complete,
the OSF registration is filed (xwq5y, 2026-11-22), the confirmatory stages C1–C3 have run, the H1/RQ2/RQ3 tests have
run on the holdout, and R1, R2b, R2c and R3 are built. So the demo can follow one run all the way to a registered
test, not only to a damage-map preview.

**Assignment** (Canvas 7852164, group, 25 pts, graded by Dr. Cordova-Diba; media recording or file upload; due
Fri Dec 4 11:59 PM). It must show core functionality, a basis for 295B, how each member's work fits together, and
each member's contribution.

**Two formats, decided at or before the Dec 4 meeting** (advisor ask 6 from Nov 13 is still unanswered):
- **Live:** run the shots below in the Dec 4 1:00–2:00 PM Google Meet with Bertin (screen share). Upload the
  recording of that call, or a short re-recording, to Canvas the same evening. The draft agenda's run of show gives the
  demo 15 minutes; `docs/dec4/demo/RUNBOOK.md` has the full talk track (about 13 minutes) and a 10-minute cut.
- **Recorded:** one screen recording of the full talk track (about 13 minutes) made Thu Dec 3 evening, uploaded
  Fri Dec 4.

Either way the shots are the same. Every number on screen is printed by `docs/dec4/demo/demo.py <shot>` from a
committed JSON file or read live from a run directory. Nothing is typed into a slide.

## Shots

| # | On screen | Point to make | Presenter | Built by (tracker / Workbook 2 owner) | Source | Time |
|---|---|---|---|---|---|---|
| 1 | Title frame; the three of us on camera | Question: where in a small agent's conversation does 4-bit damage appear, and which repair fixes it at what cost | Yashashav | — | `docs/dec4/demo/frames/` | 0:30 |
| 2 | One experiment config, then the registry planning it: run specs and the experiment hash, which matches the hash filed in the pre-registration | One file describes a run; every episode has a stable id; the filed hash proves the run is the registered one | Yashashav | C11 config and registry: Yashashav (M1 PR #7) | `configs/experiment/hold_h1_qwen3_0p6b.yaml`, `docs/preregistration_osf.md` §7 | 1:00 |
| 3 | `scripts/submit_holdout.sh`, the Slurm arrays of the confirmatory run (both accounts' shares), and the walltime-requeue check | Runs on the CoE HPC under the 2-node limit; restartable after walltime (S10); work split across accounts | Ekant | Holdout submission and confirmatory runs: Ekant. Slurm array layer, requeue: Yashashav. S7/S10: Yashashav (M2) † | `results/m2/s10_check_rerun.json`, `results/m2/s7_compare.json`, the Qwen3-0.6B lines of `$TESTBED_OUT/holdout_submissions.txt` (recorded copy in `docs/dec4/demo/recorded/`; `--live` reads the cluster) | 1:00 |
| 4 | The worked example's episode run live on the presenting laptop (llama.cpp on Metal), BF16 then Q4_0: each step printed as the logger writes it (prompt size, output, parsed call, tool result, failure class), the bfcl verdict, a comparison with the cluster's recorded run of the same spec | The prototype runs end to end, now; every step is recorded, not just the final score; the same spec gives the same prompts and outputs as on the cluster until sampling departs | Ekant | C2 runner, C3 backends, C5 logger: Ekant. C6 classifier: Vritika †. C11 registry and the demo's live driver (`docs/dec4/demo/live_episode.py`): Yashashav | `.venv/bin/python docs/dec4/demo/live_episode.py`; fallback `--replay docs/dec4/demo/live_rehearsal.jsonl` | 1:15 |
| 5 | The cluster's runs of the same two specs, BF16 vs Q4_0 side by side, split at the step where they diverge | What damage looks like at one step, as measured | Ekant | worked-example tool: Ekant † | `results/m3/worked_examples_qwen3-0.6b.json`, step logs in `docs/dec4/demo/recorded/` (read-only copies; `--live` reads `/scratch`) | 0:45 |
| 6 | Failure classes and their rules, printed from the codebook; the labels of shot 5's two runs; agreement between two raters | How steps get labels, and how we know the labels are reliable | Vritika | C6 classifier: Vritika †; codebook v0: Vritika †; codebook v1 and κ: Vritika, Ekant (tracker) | `python3 docs/dec4/demo/demo.py 6` † (printout to approve by Vritika); codebook v1 + κ **if ready** (see below) | 1:00 |
| 7 | Damage map v1: panel A (failure-rate ratio per model × format, 95% CI), panel B (success per model, ± 1 SD) | First answer to RQ1, development data | Vritika | damage map: Vritika (owner), previews by Ekant, panel B fix by Yashashav | `docs/figs/damage_map_v1.png`, `results/m3/damage_map_v1.json` | 1:00 |
| 8 | Repairs and what they cost in bits: KL table (BF16 → Q8_0 → Q4_K_M / IQ4_XS → Q4_0), R2b bits per weight, R2c routing, R3 arms | The three repair families exist as real files on the real runtime | Yashashav | Conversions and KL checks †, R2b ranking and the 0.6B build, QAD data mix †: Yashashav. R2b for 1.7B and LFM2.5-1.2B, R2c, R3 trainer and runs, R1 grammars: Ekant | `results/m3/kl_*`, `r2b_check_*`, `r3_export_*`, `docs/m3_results.md` | 1:15 |
| 9 | Registered tests on the holdout: H1 (4-bit vs BF16), RQ2 (repairs vs 4-bit), RQ3 (do repairs fix the failures) | The pre-registered answers so far; the test code was written after registration, so the label (confirmatory or exploratory) is the advisor's call | Ekant | H1/RQ2/RQ3 tests: Ekant; statistics plan C10: Vritika † | `results/m3/h1_holdout.json`, `rq2_holdout.json`, `rq3_holdout.json` | 1:15 |
| 9b | The C4 cost-run pilot on development tasks: blocks run and completed, nodes not shared, wall time per episode on each backend (configurations pooled), metric coverage (latency, decode time, energy, idle power, resident memory), CPU speed from the Q4_0 steps, then node-hours and wall time of the full CPU arm | The RQ4 cost harness runs end to end on both backends and the full runs are sized: the basis for the 295B cost work (M6). No repair-vs-Q4_0 cost is shown: that is a confirmatory RQ4 claim, filed on OSF before any cost-set run | Yashashav, then Ekant | C4 plan and H4 owner: Ekant (`94e21e3`, tracker). Cost set, driver `testbed/cost_run.py`, profiler additions, `analysis/rq4_tests.py` draft, pilot jobs and CPU estimate: Yashashav, covering for Ekant (PR #12) | `results/m3/c4_pilot_summary.json`, `results/m3/c4_cpu_estimate.json`, `configs/experiment/c4_pilot_qwen3_0p6b.yaml` | 1:15 |
| 10 | Closing frame: repository branch, OSF id (embargoed), next steps: RQ4 claims on OSF, then the C4 cost runs (pilot done 2026-11-30, shot 9b), core scope Dec 11, 295B (M6 costs, M7 paper) | Basis for 295B | all | — | `docs/dec4/demo/frames/` | 0:30 |

† Credit to confirm by the team before recording.

About 10.75 minutes of shots; with the three contribution segments, about 13 minutes (RUNBOOK talk track). Shots
2–9b run from one terminal: `python3 docs/dec4/demo/demo.py 2` … `9b` (this Mac has `python3`, not `python`), and
shot 4 with `.venv/bin/python docs/dec4/demo/live_episode.py` (about 25 s on this Mac). No shot needs the VPN:
shots 3–6 read read-only copies of the cluster files in `docs/dec4/demo/recorded/`; with `--live` they read the
cluster itself (VPN and `ssh hpc`). `bash docs/dec4/demo/preflight.sh --run` checks the laptop.

**The live run (shot 4) is a demonstration, not study data.** Development task (in neither the holdout nor the
cost set), BF16 and Q4_0 only, no repair and no cost comparison on screen, this laptop's llama.cpp build on Metal
instead of the pinned build on CUDA. The task and seed are the worked-example tool's, fixed before the first local
run. Rehearsals on 2026-11-30 (three runs on this Mac, identical step by step): BF16 passes; Q4_0 answers turn 1
without calling the tool and at turn 3 emits a logout call without its arguments field (malformed), so the
episode fails, as the cluster's Q4_0 run does at turn 3. Prompt token ids and outputs match the cluster's recorded
runs exactly for the first 5 steps (BF16) and the first step (Q4_0); after that, sampled tokens differ.

**Shot 6 has two versions.** If codebook v1 and the 300-step κ study are done by Wed Dec 2 (Vritika and Ekant), show
the κ report. If not, show codebook v0 and the classifier on one episode, and say plainly: "Codebook v1 and the
agreement study are the remaining M3 item; they move to <date>." Don't show a κ that a person didn't produce.

## Checklist

- [ ] Format decided: live in the Dec 4 meeting, or recorded Dec 3 (ask Bertin, or decide as a team by Wed Dec 2).
      If live: the full track (about 13 min, in the agenda's 15-minute slot), or the 10-minute cut if the meeting runs short
- [x] `demo.py` prints shots 2–9b (offline) and 3–6 (`--live`) without errors, with this Mac's `python3`
      (2026-11-30, rerun after the shot 3 and 9b changes, and after shots 3–6 moved to the recorded copies)
- [x] Shot 4 live: `live_episode.py` runs the worked example's two specs on this Mac (llama.cpp build 10621,
      Metal; model files copied from the cluster, SHA-256 equal); three runs identical; rehearsal saved as
      `live_rehearsal.jsonl` for `--replay` (2026-11-30)
- [x] `preflight.sh --run` reads `ready` on this Mac (2026-11-30); llama.cpp pinned in Homebrew so it is not
      upgraded before the demo (`brew unpin llama.cpp` afterwards)
- [x] `frames/pipeline.png`: the testbed's parts in run order, tagged with their shots, no names; the screen for
      the contribution segments (2026-11-30). Versions that highlight one member's parts only after the team
      confirms the credits marked †
- [ ] Dry run of shot 4 while sharing the screen in a test Meet or Zoom call (video encoding on the same Mac):
      same verdicts and about the same time as `preflight.sh --run`
- [ ] Shot 4: Ekant agrees to present the live run (the laptop with the setup shares its screen; RUNBOOK
      "Live-run setup" for another laptop)
- [ ] Shot 6: Vritika approves the `demo.py 6` printout or replaces it
- [x] Shot 3 `--live`: shows the demo model's submissions from both shares and the reruns (it showed only the last
      12 lines of the log, all from the second share) (2026-11-30)
- [x] Shot 9b added: the C4 pilot (coverage, pooled or Q4_0-only timing) and the CPU estimate; no repair-vs-Q4_0
      number (2026-11-30)
- [ ] Shot 9b: Ekant agrees with how his C4 plan and the pilot are shown, and with his line in the talk track
- [x] RUNBOOK: rubric map per shot, timed talk track with one contribution segment per member, 10-minute cut,
      recording routes available on this Mac (2026-11-30)
- [ ] Each member confirms or edits their contribution segment and the credits marked † (before the dry run)
- [x] Shots 4–5: the episode is the Qwen3-0.6B `bfcl_multi_turn_base` worked example (task multi_turn_base_122,
      seed 1), chosen by the worked-example tool, not by hand. Shot 5 shows the split at turn 3 (offline from the
      recorded step logs, or `--live`):
      BF16 calls `trading_logout` with `"arguments": {}`, Q4_0 drops the arguments key, the step is labelled
      malformed and the episode fails
- [ ] Shot 6: codebook v1 / κ ready, or the fallback wording agreed (Vritika, Wed Dec 2)
- [ ] Shot 9: the team agrees how to label the H1/RQ2/RQ3 results on screen before the advisor rules on it
- [ ] Terminal: font ≥ 16 pt, dark theme, window 1920×1080, no tokens, passwords or home-directory paths in the
      prompt
- [ ] Dry run of the whole talk track with a timer (all three, Thu Dec 3)
- [ ] Record: the Meet itself (live) or Zoom / QuickTime at 1080p (recorded); OBS is not installed and not needed
      (RUNBOOK "Recording"). Each presenter can record their own shots if we can't meet; Yashashav joins the clips
- [ ] Trim and encode one MP4 (H.264); raw clips in the shared Drive
- [ ] One member uploads the MP4 to Canvas 7852164 by Fri Dec 4 11:59 PM (media recording or file upload; Canvas
      has no link submission for this assignment)
