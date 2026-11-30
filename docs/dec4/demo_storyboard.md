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
  recording of that call, or a short re-recording, to Canvas the same evening.
- **Recorded:** one 8–10 minute screen recording made Thu Dec 3 evening, uploaded Fri Dec 4.

Either way the shots are the same. Every number on screen is printed by `docs/dec4/demo/demo.py <shot>` from a
committed JSON file or read live from a run directory. Nothing is typed into a slide.

## Shots

| # | On screen | Point to make | Presenter | Built by (tracker / Workbook 2 owner) | Source | Time |
|---|---|---|---|---|---|---|
| 1 | Title frame; the three of us on camera | Question: where in a small agent's conversation does 4-bit damage appear, and which repair fixes it at what cost | Yashashav | — | `docs/dec4/demo/frames/` | 0:30 |
| 2 | One experiment config, then the registry planning it: run specs and the experiment hash, which matches the hash filed in the pre-registration | One file describes a run; every episode has a stable id; the filed hash proves the run is the registered one | Yashashav | C11 config and registry: Yashashav (M1 PR #7) | `configs/experiment/hold_h1_qwen3_0p6b.yaml`, `docs/preregistration_osf.md` §7 | 1:00 |
| 3 | `scripts/submit_holdout.sh`, the Slurm arrays of the confirmatory run (both accounts' shares), and the walltime-requeue check | Runs on the CoE HPC under the 2-node limit; restartable after walltime (S10); work split across accounts | Ekant | Holdout submission and confirmatory runs: Ekant. Slurm array layer, requeue, S7/S10: Yashashav (M2) | `results/m2/s10_check_rerun.json`, `results/m2/s7_compare.json`, `$TESTBED_OUT/holdout_submissions.txt` (cluster) | 1:00 |
| 4 | One step record of one BFCL episode: prompt hash, raw output, parsed call, execution result, failure label | Every step is recorded, not just the final score | Ekant | C2 runner, C3 backends, C5 logger: Ekant | run directory on `/scratch` (read live) | 1:00 |
| 5 | Same task and seed, BF16 vs Q4_0, side by side at the step where they diverge | What damage looks like at one step | Ekant | worked-example tool: Ekant | `results/m3/worked_examples_qwen3-0.6b.json` | 1:00 |
| 6 | Failure classes from the C6 classifier and the codebook; agreement between two raters | How steps get labels, and how we know the labels are reliable | Vritika | C6 classifier, codebook: Vritika | `docs/codebook_v0.md`; codebook v1 + κ **if ready** (see below) | 1:00 |
| 7 | Damage map v1: panel A (failure-rate ratio per model × format, 95% CI), panel B (success per model, ± 1 SD) | First answer to RQ1, development data | Vritika | damage map: Vritika (owner), previews by Ekant, panel B fix by Yashashav | `docs/figs/damage_map_v1.png`, `results/m3/damage_map_v1.json` | 1:00 |
| 8 | Repairs and what they cost in bits: KL table (BF16 → Q8_0 → Q4_K_M / IQ4_XS → Q4_0), R2b bits per weight, R2c routing, R3 arms | The three repair families exist as real files on the real runtime | Yashashav | Conversions and KL checks, R2b ranking and the 0.6B build, QAD data mix: Yashashav. R2b for 1.7B and LFM2.5-1.2B, R2c, R3 trainer and runs, R1 grammars: Ekant | `results/m3/kl_*`, `r2b_check_*`, `r3_export_*`, `docs/m3_results.md` | 1:15 |
| 9 | Registered tests on the holdout: H1 (4-bit vs BF16), RQ2 (repairs vs 4-bit), RQ3 (do repairs fix the failures) | The pre-registered answers so far; the test code was written after registration, so the label (confirmatory or exploratory) is the advisor's call | Ekant | H1/RQ2/RQ3 tests: Ekant; statistics plan C10: Vritika | `results/m3/h1_holdout.json`, `rq2_holdout.json`, `rq3_holdout.json` | 1:15 |
| 10 | Closing frame: repository branch, OSF id (embargoed), next steps: C4 cost runs (Dec 8 pilot), core scope Dec 11, 295B (M6 costs, M7 paper) | Basis for 295B | all | — | `docs/dec4/demo/frames/` | 0:30 |

About 9.5 minutes. Shots 2–9 run from one terminal: `python docs/dec4/demo/demo.py 2` … `9`. Shots 3–4 need the
VPN and `ssh hpc`.

**Shot 6 has two versions.** If codebook v1 and the 300-step κ study are done by Wed Dec 2 (Vritika and Ekant), show
the κ report. If not, show codebook v0 and the classifier on one episode, and say plainly: "Codebook v1 and the
agreement study are the remaining M3 item; they move to <date>." Don't show a κ that a person didn't produce.

## Checklist

- [ ] Format decided: live in the Dec 4 meeting, or recorded Dec 3 (ask Bertin, or decide as a team by Wed Dec 2)
- [x] `demo.py` prints shots 2–9 (offline) and 3–5 (`--live`) without errors (2026-11-30)
- [x] Shots 4–5: the episode is the Qwen3-0.6B `bfcl_multi_turn_base` worked example (task multi_turn_base_122,
      seed 1), chosen by the worked-example tool, not by hand. With `--live`, shot 5 shows the split at turn 3:
      BF16 calls `trading_logout` with `"arguments": {}`, Q4_0 drops the arguments key, the step is labelled
      malformed and the episode fails
- [ ] Shot 6: codebook v1 / κ ready, or the fallback wording agreed (Vritika, Wed Dec 2)
- [ ] Shot 9: the team agrees how to label the H1/RQ2/RQ3 results on screen before the advisor rules on it
- [ ] Terminal: font ≥ 16 pt, dark theme, window 1920×1080, no tokens, passwords or home-directory paths in the
      prompt
- [ ] Recording: Zoom or OBS at 1080p; each presenter can record their own shots if we can't meet; Yashashav
      assembles; raw clips in the shared Drive; final MP4 (or a link) on Canvas
