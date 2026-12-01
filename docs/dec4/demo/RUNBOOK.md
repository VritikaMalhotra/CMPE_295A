# Dec 4 demo: runbook

Storyboard: `docs/dec4/demo_storyboard.md`. Shot script: `docs/dec4/demo/demo.py`. Frames:
`docs/dec4/demo/frames/shot01_title.png`, `shot10_closing.png` (rebuild with `make_frames.py`).

Canvas "Demonstrate Early Prototype to Advisor" (assignment 7852164, group). The prototype should demonstrate:
(1) core project functionality; (2) a basis for the broadening of functionality in CMPE 295B; (3) the integration
of work from each team member; (4) the contribution of each team member to the early prototype.

## Before (30 min)

1. VPN on; `ssh hpc true` works (shots 3–5 read the cluster with `--live`).
2. Fresh clone at the branch being shown, or `git pull`; from the repository root run
   `python3 docs/dec4/demo/demo.py all`. It must finish without errors. This Mac has `python3` (3.10, with
   PyYAML), not `python`; no virtual environment is needed for the demo. On another laptop, any `python3` with
   PyYAML works: it is the only import outside the standard library and the repository (shots 2 and 9b).
3. Dry-run the live shots: `python3 docs/dec4/demo/demo.py 3 --live`, `4 --live`, `5 --live`.
4. Terminal: dark theme, font ≥ 16 pt, 1920×1080 window, prompt without home-directory paths
   (`export PS1='$ '`). Close other windows and notifications (Do Not Disturb on).
5. Nothing secret on screen: no tokens, no `~/.ssh`, no browser tabs with mail.

## Talk track (about 13 min; a 15-min live slot leaves about 2 min for questions)

The same track works live and as a recording. Shots stay in pipeline order, because the order itself shows how the
parts connect (rubric 3). Each member has one contribution segment (rubric 4), placed where they first present.
Speakers cite no result numbers; they point at the line on screen. Every number on screen comes from `demo.py`.

| Start | Length | Segment | Speaker | Screen | Command |
|---|---|---|---|---|---|
| 0:00 | 0:30 | Shot 1, title | Yashashav | `frames/shot01_title.png`, cameras on | — |
| 0:30 | 0:45 | Contribution: Yashashav | Yashashav | camera, or the storyboard's "Built by" column | — |
| 1:15 | 1:00 | Shot 2, config → registry → hash | Yashashav | terminal | `python3 docs/dec4/demo/demo.py 2` |
| 2:15 | 0:45 | Contribution: Ekant | Ekant | camera, or the storyboard's "Built by" column | — |
| 3:00 | 1:00 | Shot 3, Slurm arrays and requeue | Ekant | terminal | `python3 docs/dec4/demo/demo.py 3 --live` |
| 4:00 | 1:00 | Shot 4, one step record | Ekant | terminal | `python3 docs/dec4/demo/demo.py 4 --live` |
| 5:00 | 1:00 | Shot 5, BF16 vs Q4_0 | Ekant | terminal | `python3 docs/dec4/demo/demo.py 5 --live` |
| 6:00 | 0:45 | Contribution: Vritika | Vritika | camera, or the storyboard's "Built by" column | — |
| 6:45 | 1:00 | Shot 6, failure classes | Vritika | `docs/codebook_v0.md` and the κ report, or the fallback line (storyboard) | — |
| 7:45 | 1:00 | Shot 7, damage map | Vritika | terminal, then the figure | `python3 docs/dec4/demo/demo.py 7 --open` |
| 8:45 | 1:15 | Shot 8, formats and repairs | Yashashav | terminal | `python3 docs/dec4/demo/demo.py 8` |
| 10:00 | 1:15 | Shot 9, registered tests | Ekant | terminal | `python3 docs/dec4/demo/demo.py 9` |
| 11:15 | 1:15 | Shot 9b, C4 cost-run pipeline | Yashashav, then Ekant | terminal | `python3 docs/dec4/demo/demo.py 9b` |
| 12:30 | 0:30 | Shot 10, closing | all | `frames/shot10_closing.png` | — |
| 13:00 | | End (live: questions) | | | |

If a live shot fails, rerun it without `--live`: the offline output comes from the committed files.

**10-minute cut** (if the meeting runs short; the agenda's run of show gives the demo 15 minutes: the full track plus 2 minutes of questions): each contribution segment becomes one sentence
(0:15), shot 4 is skipped (shot 5 shows the same episode's steps), and shots 8 and 9 take 1:00 each.

### What to say

- **Shot 1 (Yashashav).** We study where, inside a small tool-calling agent's conversation, 4-bit quantization causes
  failures, and which repair fixes them at what cost. Each of us shows the part they built, in the order a run moves
  through the testbed.
- **Shot 2 (Yashashav).** One YAML file describes an experiment. The registry expands it into run specs, each with a
  stable id, and hashes them. The hash is recomputed now and matches the one filed in the pre-registration, so the
  runs that follow are the registered ones.
- **Shot 3 (Ekant).** The confirmatory submissions for one model: the reference stage, then the 4-bit, CPU and repair
  stages, each waiting for the one before. Each experiment appears once per account's share; per-configuration locks
  split the work, so both accounts' node limits add up. The checks above show that a run cut by walltime resumes
  with no missing or duplicate episodes.
- **Shot 4 (Ekant).** One recorded step of the BF16 episode: prompt hash, raw output, parsed call, tool result,
  timing and failure label. Every step of every episode is recorded, not only the final score.
- **Shot 5 (Ekant).** Same task and seed, BF16 against Q4_0. The runs agree until the marked step, where the 4-bit
  model drops the arguments field; the step is labelled malformed and the episode fails. The worked-example tool
  picks the episode by a written rule, not by hand.
- **Shot 6 (Vritika).** Each step gets exactly one failure class; the first matching rule wins. The codebook defines
  the classes. Then either the κ report (two people labelled the pilot steps independently) or the fallback line
  from the storyboard.
- **Shot 7 (Vritika).** The damage map on development data: for each model and 4-bit format, the rate of failing
  steps relative to BF16, with confidence intervals. Panel B shows task success per model on its own scale. This is the
  first answer to RQ1.
- **Shot 8 (Yashashav).** The formats and repairs are real files on the real runtime. The KL table shows how far each
  format moves from BF16; the R2b lines show the bit budget is met; the R3 lines show the trained weights export to
  the expected Q4_0 codes. R2b for the other two core models, R2c, and the R3 trainer and runs are Ekant's.
- **Shot 9 (Ekant).** The registered tests on the holdout: H1 (is 4-bit damage there), RQ2 (do the repairs lower
  it), RQ3 (do they fix the failures or only the score). The test code was written after registration, so the label
  (confirmatory or exploratory) is the advisor's decision, on today's agenda.
- **Shot 9b (Yashashav).** The cost study (RQ4) is milestone M6, where 295B starts, and its pipeline already runs. The
  pilot on development tasks completed every block on both backends, with no other job on the nodes, and recorded
  every metric its configurations produce: latency, decode time, energy and idle power on the GPU, and memory. From its Q4_0 steps we measured the CPU speed
  and sized the full CPU runs; the last lines show the node-hours and the wall time. No repair-vs-Q4_0 cost is shown:
  that is a confirmatory claim, filed on OSF before any cost-set run.
  **(Ekant)** The C4 plan is mine; Yashashav wrote the code and ran the pilot on my behalf (PR #12). The full CPU arm
  takes longer than the plan assumed, so its scope is a decision for today.
- **Shot 10 (all).** Repository and the embargoed OSF registration. Next: the RQ4 claims on OSF, then the cost runs;
  the core scope by Dec 11; in 295B, costs (M6), the workshop paper (M7) and the release (M8).

## Contribution segments (draft: each member confirms or edits their own before the dry run)

Sources: **T** = owner column of `docs/m3_tracking.md` §3; **S** = storyboard "Built by" column (Workbook 2
owners); **C** = `CONTRIBUTORS.md`; **G** = commits under that member's name only in `git log --all`. The spoken
text lists what each person built or ran; it does not rank or compare. Source tags in parentheses and † are not
spoken; † marks a credit the team confirms before recording.

**Yashashav (0:45).** "I built the experiment configuration and the run registry (S, G: C11, merged as PR #7), the
repository scaffold and the QAD checkpoint-and-resume spike (C), and the Slurm array and walltime-requeue layer on
the CoE HPC (S, G: cluster onboarding, Oct 26). In M1 I made the Q8_0 variant and the toy-QAD export with KL checks
(G). In M3 I built the R2b ranking chain and the Qwen3-0.6B R2b model (T, S, G) and fixed the scale of the damage
map's panel B (T, G). This week, covering for Ekant, I wrote the C4 cost-run code and ran its pilot (T, G: PR #12),
and added the lockfile and the CPU Dockerfile for M4 (G)."

**Ekant (0:45).** "I built the runner, the llama.cpp backends and the step logger (S, C), the R1 grammars (T, C), and
the energy profiling (C). In M2 I ran the Qwen3 BF16 references and wrote the inclusion filter and the
mixed-effects models in R (C), and codebook v0 (C, G) †. In M3 I ran H1 4-bit cells and the damage previews for all
six models (T), built R2b for Qwen3-1.7B and LFM2.5-1.2B (T, G), R2c routing (G), and the R3 trainer and its runs
(T, G). I wrote the holdout and C3 configs, own the pre-registration filing with Vritika (T), submitted and ran the
confirmatory stages, and wrote and ran the H1, RQ2 and RQ3 tests (T, G). I also wrote the C4 cost-run plan (T, G)."

**Vritika (0:45).** "I built the BFCL multi-turn adapter, the Qwen3 prompt format, the step-classifier rules and the
paired statistics with the planted-effect check (S, C, G) †, the single-turn BFCL pilot and the v2 BFCL harness (C).
I prepared the label kit for the agreement study, ran Ekant's mixed-effects models on real data, and filled the
pre-registration hashes (C). I own the pre-registration filing with Ekant and the damage map (T); Ekant built the
map's code and Yashashav fixed panel B (G). Codebook v1 and the agreement study are mine with Ekant (T); shot 6 shows
where they stand."

## Shots and the rubric

| Shot | Rubric bullet(s) | How |
|---|---|---|
| 1 | 4 | the question; the three of us on camera |
| Contribution segments | 4 | what each member built or ran (T, S, C, G above) |
| 2 | 1, 3 | one config drives the registry, every run id and the hash filed on OSF; every later stage starts here |
| 3 | 1, 3 | the registry's specs run as Slurm arrays in stage order, split across two accounts; resume after walltime |
| 4 | 1, 3 | one step record joins the runner, the backend, the logger and the classifier's label |
| 5 | 1 | the core measurement: where 4-bit output departs from BF16 in the same episode |
| 6 | 1, 3, 4 | the classifier and codebook turn steps into failure classes; κ shows whether two people agree |
| 7 | 1, 3 | labels from every model and format, with the statistics, give the first RQ1 answer |
| 8 | 1, 3 | all three repair families exist as model files that run on the same runtime |
| 9 | 1, 3 | pre-registration, confirmatory runs and test code together give the registered answers |
| 9b | 2, 3, 4 | the RQ4 cost harness (M6, the first 295B item) runs end to end and the full runs are sized; it reuses the registry, runner, backends and profiler; plan by Ekant, code and pilot by Yashashav |
| 10 | 2 | next steps: RQ4 filing and cost runs, core scope Dec 11, 295B milestones M6–M8 |

Every shot also serves bullet 4 through its "Built by" credit, which the presenter says aloud.

## Recording

**What this Mac has** (checked 2026-11-30, nothing installed): QuickTime Player, the Screenshot toolbar
(Cmd-Shift-5), the `screencapture` command (`-v` records video), `ffmpeg` (AVFoundation screen input; H.264
encoders `h264_videotoolbox` and `libx264`), the Zoom app, iTerm. **Not installed:** asciinema, vhs, OBS. `script`
exists but saves terminal text only, which is not a media recording.

The app that records needs Screen Recording permission (System Settings → Privacy & Security → Screen & System
Audio Recording) and Microphone permission. Grant it before the meeting: macOS asks for a restart of the app.

- **Live (Dec 4, 1:00 PM Google Meet).** Share one terminal window.
  - Best: Meet's own recording (Activities → Recording), which captures everyone's audio. Ask Bertin first; whether
    the SJSU account offers it is not checked.
  - Otherwise, QuickTime or Cmd-Shift-5 records the screen and this Mac's microphone only; the others' voices are
    not captured. In that case, upload a short re-recording made the same evening (recorded route below).
  - Afterwards, trim the recording to the demo part.
- **Recorded (Dec 3 evening).**
  - Zoom meeting with the three of us, one shared terminal, Record → "Record on this Computer". Zoom writes an MP4
    when the meeting ends.
  - If we can't meet, each presenter records their own shots with Cmd-Shift-5 (Record Entire Screen or Selected
    Portion; Options → Microphone) and the same commands. Yashashav joins the clips in shot order.
  - Command-line alternative: `screencapture -v -g -k demo.mov` records the main display with the default
    microphone (`-g`) and shows clicks (`-k`); stop it with Ctrl-C in that terminal or the stop button in the menu
    bar. Not tried on this Mac (no recording was made); test it once beforehand.
- **Trim, join and shrink with ffmpeg** (file names are examples):
  ```sh
  ffmpeg -ss 00:01:05 -to 00:14:10 -i meet.mp4 -c copy demo.mp4          # trim (cuts at keyframes)
  printf "file '%s'\n" shot01.mov shot02.mov > clips.txt                 # join clips recorded with the same settings
  ffmpeg -f concat -safe 0 -i clips.txt -c copy joined.mov
  ffmpeg -i joined.mov -vf scale=1920:-2 -c:v h264_videotoolbox -b:v 3M -c:a aac -b:a 128k demo.mp4   # H.264 MP4
  ```
  `-c:v libx264 -crf 26 -preset slow` instead of the VideoToolbox encoder gives a smaller file at the same
  quality, more slowly.
- **Canvas accepts a media recording or a file upload for this assignment** (its submission settings), not a
  link. If the MP4 is too large, re-encode it smaller (lower `-b:v` or higher `-crf`) rather than submitting a
  Drive link.

## After

- One member uploads the MP4 to Canvas "Demonstrate Early Prototype to Advisor" (assignment 7852164) by Fri Dec 4
  11:59 PM.
- Keep the raw clips in the shared Drive.
