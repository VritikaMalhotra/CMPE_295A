# Dec 4 demo: runbook

Storyboard: `docs/dec4/demo_storyboard.md`. GUI (one window, every shot, three live operations):
`docs/dec4/demo/gui/`, see "GUI variant" below. Shot script: `docs/dec4/demo/demo.py`. Live run (shot 4):
`docs/dec4/demo/live_episode.py`, with the rehearsal recording `live_rehearsal.jsonl` as its fallback. Laptop check:
`docs/dec4/demo/preflight.sh`. Read-only copies of the cluster files that shots 3–6 show: `docs/dec4/demo/recorded/`.
Frames: `docs/dec4/demo/frames/shot01_title.png`, `shot10_closing.png`, and `pipeline.png` (the testbed's parts
in run order, each tagged with its shot, no names: the screen for the contribution segments); rebuild all three
with `python3 docs/dec4/demo/frames/make_frames.py`.

Canvas "Demonstrate Early Prototype to Advisor" (assignment 7852164, group). The prototype should demonstrate:
(1) core project functionality; (2) a basis for the broadening of functionality in CMPE 295B; (3) the integration
of work from each team member; (4) the contribution of each team member to the early prototype.

## Before (30 min)

1. On the presenting laptop, from the repository root: `bash docs/dec4/demo/preflight.sh --run`. Every line
   must read `ok` and the last line `ready`. It runs the live episode once (about 25 s); its verdicts must read
   BF16 pass, Q4_0 fail, as in the rehearsal. A `--` line is optional: the VPN is needed only for the `--live`
   variants of shots 3–6, which read the cluster instead of the recorded copies.
2. Fresh clone at the branch being shown, or `git pull`. This Mac has `python3` (3.10, with PyYAML), not `python`;
   `demo.py` and the replay need nothing else. The live run needs the setup below.
3. Terminal: dark theme, font ≥ 16 pt, 1920×1080 window, at least 135 columns (`tput cols`; the widest line
   printed is 134), prompt without home-directory paths (`export PS1='$ '`). Close other windows and
   notifications (Do Not Disturb on).
4. Nothing secret on screen: no tokens, no `~/.ssh`, no browser tabs with mail. Type `clear` before each
   command, so every shot starts at the top of the screen (each fits one 1080p screen except the live run,
   whose last screen holds the whole Q4_0 episode and the comparison).
5. Don't run `brew upgrade` before the demo: a different llama.cpp build can change the live run's tokens
   (`preflight.sh` says so if the build differs from the rehearsal's).

**Live-run setup (once per laptop; this Mac was set up 2026-11-30).**
- `bash scripts/setup_env.sh`: the repository's Python 3.12 environment in `.venv`, with bfcl-eval (needs the
  network, about a minute).
- llama-server: `brew install llama.cpp` (the rehearsal used build 10621, commit `c1d0e7a00`, Metal).
- The two model files and their checksums from the cluster (VPN on), into `~/models/gguf/cmpe295` or
  `$TESTBED_MODELS`:
  ```sh
  mkdir -p ~/models/gguf/cmpe295 && cd ~/models/gguf/cmpe295
  M=hpc:/scratch/cmpe295-bertin/models
  scp $M/Qwen3-0.6B-BF16.gguf $M/Qwen3-0.6B-BF16.gguf.sha256 $M/Qwen3-0.6B-Q4_0-pure.gguf $M/Qwen3-0.6B-Q4_0-pure.gguf.sha256 .
  ```
  The live run checks each file's SHA-256 against the cluster's `.sha256` and prints the result.

## GUI variant: the same track in one window

`docs/dec4/demo/gui/` (README there) is a local web app with a screen per shot and three live operations. The
script for recording the track with it, three presenters on Zoom: `docs/dec4/demo/RECORDING_SCRIPT.md`. The GUI
numbers turns from 1, the terminal from 0: the lines below say turn 1 and turn 3 where the GUI shows turn 2 and 4. It reads
the same files as `demo.py` and runs the same code path as `live_episode.py`; the terminal commands below stay the
fallback. Whether to present from the GUI or the terminal is the team's choice.

- **Start, before the call:** `.venv/bin/python docs/dec4/demo/gui/server.py` (it opens
  http://127.0.0.1:8295/). Browser full screen (⌃⌘F), zoom 100%; share that window in Meet.
- **Keys:** `←` `→` move between screens (a clicker's PageUp/PageDown too); on a live screen `R` runs live, `P`
  replays the rehearsal (the screen then says REPLAY with its date). Click any step for its details.
- **Check:** `bash docs/dec4/demo/preflight.sh --run` also runs the GUI's quantize and repair operations once;
  they must read "SHA-256 = the cluster's Q4_0 file", repair `q4_0` fail, `r1` fail (`empty_turn_model_response`).

| Talk-track segment | GUI screen | Do |
|---|---|---|
| Shot 1, title; shot 10, closing | the frames, as before | — |
| Contribution segments | How a run flows | point at your parts; each box opens its screen |
| Shot 2 | Config and registry | **Expand and hash**: the hash and its row in the pre-registration |
| Shot 3 | Runs on the cluster | — |
| *new, optional, about 0:20* | Quantize | `R`: the 4-bit file made here has the cluster file's SHA-256 |
| Shot 4 | BF16 vs Q4_0 | `R` (about 25 s); then click Q4_0's turn-4 step (malformed) for the details drawer |
| Shot 5 | The cluster's runs | — |
| Shot 6 † | Failure classes | proposed classes are marked; no κ is shown |
| *new, optional, about 1:00* | Repair R1 | `R` (about 20 s); then the panel of registered results below the lanes |
| Shots 7, 8, 9, 9b | Damage map, Formats and repairs, Registered tests, Cost pipeline | hover a damage-map cell for its rates |

The two new segments add about 1:20 to a 13-minute track, which leaves almost no time for questions in a
15-minute slot: the team decides whether to add them and what to trim. What to say, without citing numbers:
- *Quantize:* "llama.cpp's own quantizer turns the 16-bit file into the 4-bit one, here, now. The bottom line
  compares it with the file the cluster ran: identical, byte for byte."
- *Repair R1:* "Same 4-bit file, same seed; the decoder may only emit well-formed tool calls. The broken logout call
  comes out right, but the turn where the model answered without calling is still there: the grammar allows plain
  text. That is what H2 predicted; the registered results are on the right." The screen shows no timing: repair
  costs are RQ4, filed on OSF first.

Two more screens, under **Diagnostics** after the results, are not in the track; open them for questions about
reproducibility or where the time goes:
- *Trace and signals:* one BF16 vs Q4_0 run as a step timeline (prompt build, prefill, decode, tool calls), with
  per-configuration latency, throughput, tokens and context. The latest live run, or the rehearsal.
- *Token view:* the BF16 vs Q4_0 run again with the top-5 token probabilities (a separate run, `R`, about 25 s;
  no timing): the first token where the two outputs part, both models' top five there, and every generated token
  shaded by its probability. A green line confirms the steps equal the run without probabilities.
- *Run history:* every live run made in the GUI, with an episode fingerprint (SHA-256 over each step's prompt
  token ids and output), compared with the previous run, the rehearsal and the cluster's run.

## Talk track (about 13 min; a 15-min live slot leaves about 2 min for questions)

The same track works live and as a recording. Shots stay in pipeline order, because the order itself shows how the
parts connect (rubric 3). Each member has one contribution segment (rubric 4), placed where they first present.
Speakers cite no result numbers; they point at the line on screen. Every number on screen comes from `demo.py`.

| Start | Length | Segment | Speaker | Screen | Command |
|---|---|---|---|---|---|
| 0:00 | 0:30 | Shot 1, title | Yashashav | `frames/shot01_title.png`, cameras on | — |
| 0:30 | 0:45 | Contribution: Yashashav | Yashashav | `frames/pipeline.png`: point at your parts as you name them | — |
| 1:15 | 1:00 | Shot 2, config → registry → hash | Yashashav | terminal | `python3 docs/dec4/demo/demo.py 2` |
| 2:15 | 0:45 | Contribution: Ekant | Ekant | `frames/pipeline.png`: point at your parts as you name them | — |
| 3:00 | 1:00 | Shot 3, Slurm arrays and requeue | Ekant | terminal | `python3 docs/dec4/demo/demo.py 3` |
| 4:00 | 1:15 | Shot 4, one episode live on this laptop, BF16 then Q4_0 | Ekant | terminal | `.venv/bin/python docs/dec4/demo/live_episode.py` |
| 5:15 | 0:45 | Shot 5, the same specs as measured on the cluster | Ekant | terminal | `python3 docs/dec4/demo/demo.py 5` |
| 6:00 | 0:45 | Contribution: Vritika | Vritika | `frames/pipeline.png`: point at your parts as you name them | — |
| 6:45 | 1:00 | Shot 6, failure classes | Vritika | terminal, then the κ report if it exists (storyboard) † | `python3 docs/dec4/demo/demo.py 6` |
| 7:45 | 1:00 | Shot 7, damage map | Vritika | terminal, then the figure | `python3 docs/dec4/demo/demo.py 7 --open` |
| 8:45 | 1:15 | Shot 8, formats and repairs | Yashashav | terminal | `python3 docs/dec4/demo/demo.py 8` |
| 10:00 | 1:15 | Shot 9, registered tests | Ekant | terminal | `python3 docs/dec4/demo/demo.py 9` |
| 11:15 | 1:15 | Shot 9b, C4 cost-run pipeline | Yashashav, then Ekant | terminal | `python3 docs/dec4/demo/demo.py 9b` |
| 12:30 | 0:30 | Shot 10, closing | all | `frames/shot10_closing.png` | — |
| 13:00 | | End (live: questions) | | | |

**If something fails:**
- Shot 4's live run: `python3 docs/dec4/demo/live_episode.py --replay docs/dec4/demo/live_rehearsal.jsonl` prints
  the rehearsal run of 2026-11-30 with the same layout. Its header says REPLAY; say so too.
- A `--live` variant (shots 3–6 reading the cluster over ssh): run the shot without `--live`; it reads the recorded
  copies in `docs/dec4/demo/recorded/`. The shots in the table already run without `--live`, so the VPN is not
  needed for the talk track.

**10-minute cut** (if the meeting runs short; the agenda's run of show gives the demo 15 minutes: the full track
plus 2 minutes of questions): each contribution segment becomes one sentence (0:15), shot 5 is skipped (shot 4's
last lines give the cluster's verdicts for the same specs), and shots 8 and 9 take 1:00 each.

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
- **Shot 4 (Ekant).** The testbed running now, on this laptop, with the study's code. The registry rebuilds the
  run specs of one development episode from the experiment files: same task, seed and decoding as on the
  cluster. Each block is one model step as the logger writes it: prompt size, the model's output, the call the
  parser extracted, what bfcl's tool executor returned, and the class the classifier gave the step. BF16 finishes
  all four turns and the bfcl checker passes it. Q4_0, same seed: at turn 1 it says it retrieved the order details
  but never calls the tool, so the status it reports is not the one the tool would return; at turn 3 its logout
  call has no arguments field, the step is malformed and the episode fails. The comparison lines: up to the first
  sampled token that differs, the prompts and outputs here are identical to the cluster's recorded run, token for
  token. A different GPU need not repeat every token, so the measured results are the cluster's: next shot.
  (While the run prints, point at the lines; nothing needs to be read out.)
- **Shot 5 (Ekant).** The measured runs of the same two specs on the cluster. They agree until turn 3, where Q4_0
  drops the arguments field: the same failure as the live run, and the episode fails the same way. The
  worked-example tool picks the episode by a written rule, not by hand.
- **Shot 6 (Vritika) †.** Each step gets exactly one failure class; the first matching rule wins. The list is
  printed from the codebook itself; the classifier applies the rules in this order. Below it, the labels of the two
  cluster runs from shot 5. Then either the κ report (two people labelled the pilot steps independently) or the
  last line on screen: agreement is the open M3 item, and no κ is shown until it exists.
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
| Contribution segments | 3, 4 | what each member built or ran (T, S, C, G above), pointed out on `frames/pipeline.png`, which shows how the parts connect |
| 2 | 1, 3 | one config drives the registry, every run id and the hash filed on OSF; every later stage starts here |
| 3 | 1, 3 | the registry's specs run as Slurm arrays in stage order, split across two accounts; resume after walltime |
| 4 | 1, 3 | the prototype runs live: registry, runner, llama.cpp backend, prompt format and parser, bfcl's executor and checker, logger and classifier work together on one episode, and match the cluster's run token for token until sampling departs |
| 5 | 1 | the core measurement: where 4-bit output departs from BF16 in the same episode, as measured on the cluster |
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
