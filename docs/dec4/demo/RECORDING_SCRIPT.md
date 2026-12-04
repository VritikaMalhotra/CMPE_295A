# Recording script: the demo GUI, three presenters on Zoom

For Canvas "Demonstrate Early Prototype to Advisor" (assignment 7852164; upload or media recording, not a link;
due Fri Dec 4, 11:59 PM). This is the RUNBOOK's talk track with the GUI (`docs/dec4/demo/gui/`) as the screen. The
spoken lines are the RUNBOOK's "What to say", unchanged except where a line names a terminal output (now the GUI
panel) and the turn numbers: **the GUI numbers turns from 1, the terminal from 0**, so the RUNBOOK's "turn 1" and
"turn 3" are "turn 2" and "turn 4" here. Speakers cite no numbers; they point at the line on screen.

## What the assignment asks, and where the recording shows it

Canvas: "The early prototype should demonstrate: (1) core project functionality; (2) a basis for the broadening of
functionality in CMPE 295B; (3) the integration of work from each team member; (4) the contribution of each team
member to the early prototype." The Rubric column in the track gives the item(s) each segment covers.

1. **Core functionality:** Config and registry (the hash recomputed live), BF16 vs Q4_0 (the testbed running live,
   end to end), the cluster's runs, Failure classes, Damage map, Formats and repairs, Registered tests. The
   optional Quantize and Repair R1 are live as well.
2. **Basis for 295B:** Cost pipeline: the RQ4 harness (M6, the first 295B item) already runs end to end, reusing
   the registry, runner, backends and profiler. Then the closing frame: M6 costs, M7 paper, M8 release.
3. **Integration:** How a run flows shows the parts as one pipeline. On BF16 vs Q4_0, all three members' parts
   run together in one episode, and the speaker says which part is whose.
4. **Contribution:** three contribution segments, each placed where that member first presents, and each speaker
   presents the parts they built.

Four sentences are added to the RUNBOOK's lines so that the recording names these out loud: in shot 1 (what the
viewer will see), shot 4 (integration), shot 9b (what 295B reuses) and shot 10 (summary).

## Roles

- **Driver: the presenting Mac** (the only laptop set up for live runs: testbed environment, llama.cpp build
  10621, the two model files; `preflight.sh --run` checks all three). The driver hosts the Zoom call, shares the
  browser window, records, and presses the keys in the "Driver" column, also during the others' segments.
- **Speakers** say their rows. When a speaker names a box or a line, the driver moves the pointer to it. Cameras
  on; everyone not speaking is muted; headphones, so the shared audio doesn't echo.
- **Rehearsing:** each member can run the GUI on their own laptop in replay mode (`gui/README.md`, "Run it on
  your own laptop"). Every screen is there; the live screens replay the rehearsal (`P`).

## Decide before recording

The track below is the RUNBOOK's 13-minute track; these are still open and are the team's call:

- [ ] GUI or terminal for the recording (this script assumes the GUI; the terminal track stays in the RUNBOOK).
- [ ] Optional segments: Quantize (+0:20), Repair R1 (+1:00), Token view (+0:45, a diagnostic). A recording has
      no questions at the end, so the 2 minutes kept for them can hold one or two of these. Their speakers are
      not assigned; the rows below leave them open.
- [ ] Shot 4's narrator (the RUNBOOK has Ekant).
- [ ] Shot 6 †: Vritika approves the Failure classes screen.
- [ ] The † credits in the contribution segments; each member confirms or edits their own text.
- [ ] Whether the demo GUI itself is named in a contribution segment (it is in none now).

## Before the call (driver, 30 minutes)

1. `bash docs/dec4/demo/preflight.sh --run`: every line `ok`, the last `ready`.
2. Restart the GUI so it starts clean: `pkill -f gui/server.py; .venv/bin/python docs/dec4/demo/gui/server.py`.
3. One browser window, three tabs in this order: `docs/dec4/demo/frames/shot01_title.png`, the GUI
   (http://127.0.0.1:8295/, on "How a run flows"), `docs/dec4/demo/frames/shot10_closing.png`. Full screen (⌃⌘F),
   zoom 100%. Switch tabs with Ctrl-Tab (the arrow keys move between the GUI's screens). No other tabs.
4. Do Not Disturb on; mail, Slack and notifications closed; nothing secret on screen.
5. Zoom, as host: Settings → Recording, "Record video during screen sharing" and "Place video next to the shared
   screen" if your Zoom has them. Zoom needs Screen Recording and Microphone permission (System Settings →
   Privacy & Security); granting it restarts Zoom, so do it before the others join.
6. With all three on the call: share the browser window, record 30 seconds with each person saying one sentence,
   stop, and play it back. Check all three voices are there and the screen text is readable.

## The track (13:00; optional segments add their time)

Record → "Record on this Computer". The MP4 is written when the meeting ends.

| Start | Length | Speaker | Screen (left rail) | Driver | Rubric |
|---|---|---|---|---|---|
| 0:00 | 0:30 | Yashashav | tab 1: title frame | — | 1–4, named |
| 0:30 | 0:45 | Yashashav | tab 2: How a run flows | point at each box as it is named | 3, 4 |
| 1:15 | 1:00 | Yashashav | Config and registry | click **Expand and hash** | 1, 3 |
| 2:15 | 0:45 | Ekant | How a run flows | point at each box as it is named | 3, 4 |
| 3:00 | 1:00 | Ekant | Runs on the cluster | — | 1, 3 |
| *optional* | 0:20 | *open* | Quantize | `R` (about 2 s) | 1 |
| 4:00 | 1:15 | Ekant | BF16 vs Q4_0 | `R` (about 25 s); when both lanes finish, click Q4_0's turn-4 step; `Esc` closes it | 1, 3 |
| 5:15 | 0:45 | Ekant | The cluster's runs | — | 1 |
| 6:00 | 0:45 | Vritika | How a run flows | point at each box as it is named | 3, 4 |
| 6:45 | 1:00 | Vritika | Failure classes † | — | 1, 3, 4 |
| *optional* | 1:00 | *open* | Repair R1 | `R` (about 20 s); then scroll to the registered results below the lanes | 1 |
| 7:45 | 1:00 | Vritika | Damage map | hover a cell for its rates | 1, 3 |
| 8:45 | 1:15 | Yashashav | Formats and repairs | — | 1, 3 |
| 10:00 | 1:15 | Ekant | Registered tests | — | 1, 3 |
| 11:15 | 1:15 | Yashashav, then Ekant | Cost pipeline (295B) | — | 2, 3, 4 |
| *optional* | 0:45 | *open* | Token view (Diagnostics) | `R` (about 25 s); hover a few shaded tokens | 1 |
| 12:30 | 0:30 | all | tab 3: closing frame | — | 2; 1–4 summed up |
| 13:00 | | | | stop recording; end the meeting so Zoom writes the file | |

**If a live run fails** (error on screen, or nothing after 10 s): press `P` (or "Replay the rehearsal instead").
The screen says REPLAY with the rehearsal's date; the speaker says "This is the rehearsal run on this laptop,
replayed." Carry on; don't restart the recording.

## What to say

**Shot 1 (Yashashav).** We study where, inside a small tool-calling agent's conversation, 4-bit quantization causes
failures, and which repair fixes them at what cost. Each of us shows the part they built, in the order a run moves
through the testbed. You'll see the prototype run end to end, live on this laptop; how each of our parts plugs into
one pipeline, and who built it; and the pipeline that 295B builds on.

**Contribution: Yashashav (0:45).** Text in the RUNBOOK, "Contribution segments" (draft; source tags and † are not
spoken).

**Shot 2 (Yashashav).** One YAML file describes an experiment. The registry expands it into run specs, each with a
stable id, and hashes them. The hash is recomputed now and matches the one filed in the pre-registration, so the
runs that follow are the registered ones.

**Contribution: Ekant (0:45).** RUNBOOK, "Contribution segments".

**Shot 3 (Ekant).** The confirmatory submissions for one model: the reference stage, then the 4-bit, CPU and repair
stages, each waiting for the one before. Each experiment appears once per account's share; per-configuration locks
split the work, so both accounts' node limits add up. The checks above show that a run cut by walltime resumes
with no missing or duplicate episodes.

**Quantize (optional).** llama.cpp's own quantizer turns the 16-bit file into the 4-bit one, here, now. The bottom
line compares it with the file the cluster ran: identical, byte for byte.

**Shot 4 (Ekant).** The testbed running now, on this laptop, with the study's code. The registry rebuilds the run
specs of one development episode from the experiment files: same task, seed and decoding as on the cluster. Each
block is one model step as the logger writes it: prompt size, the model's output, the call the parser extracted,
what bfcl's tool executor returned, and the class the classifier gave the step. BF16 finishes all four turns and
the bfcl checker passes it. Q4_0, same seed: at turn 2 it says it retrieved the order details but never calls the
tool, so the status it reports is not the one the tool would return; at turn 4 its logout call has no arguments
field, the step is malformed and the episode fails. *(Driver opens that step.)* The comparison line: up to the
first sampled token that differs, the prompts and outputs here are identical to the cluster's recorded run, token
for token. A different GPU need not repeat every token, so the measured results are the cluster's: next screen.
*Integration (rubric 3):* In this one run, all three of our parts work together: Yashashav's registry builds the run
specs, and Yashashav wrote this live driver; my runner, backends and step logger run and record it; Vritika's BFCL
adapter and prompt format set up the task and the prompts, and Vritika's classifier rules † label each step.
(While the steps appear, the driver points at them; nothing needs to be read out.)

**Shot 5 (Ekant).** The measured runs of the same two specs on the cluster. They agree until turn 4, where Q4_0
drops the arguments field: the same failure as the live run, and the episode fails the same way. The
worked-example tool picks the episode by a written rule, not by hand.

**Contribution: Vritika (0:45).** RUNBOOK, "Contribution segments".

**Shot 6 (Vritika) †.** Each step gets exactly one failure class; the first matching rule wins. The list comes from
the codebook itself; the classifier applies the rules in this order. Two classes are marked proposed, for the
advisor to confirm. The two right columns count the labels of the two cluster runs from the last screen. The
agreement panel shows no κ yet: codebook v1 and the agreement study are the open M3 item, and no κ is shown until
two people have labelled the steps.

**Repair R1 (optional).** Same 4-bit file, same seed; the decoder may only emit well-formed tool calls. The broken
logout call comes out right, but the turn where the model answered without calling is still there: the grammar
allows plain text. That is what H2 predicted; the registered results are below. (No timing is shown: repair
costs are RQ4, filed on OSF first.)

**Shot 7 (Vritika).** The damage map on development data: for each model and 4-bit format, the rate of failing
steps relative to BF16, with confidence intervals. Beside it, task success per model on its own scale. This is the
first answer to RQ1.

**Shot 8 (Yashashav).** The formats and repairs are real files on the real runtime. The KL table shows how far each
format moves from BF16; the R2b rows show the bit budget is met; the R3 rows show the trained weights export to the
expected Q4_0 codes. R2b for the other two core models, R2c, and the R3 trainer and runs are Ekant's.

**Shot 9 (Ekant).** The registered tests on the holdout: H1 (is 4-bit damage there), RQ2 (do the repairs lower it),
RQ3 (do they fix the failures or only the score). The test code was written after registration, so the label
(confirmatory or exploratory) is the advisor's decision.

**Shot 9b (Yashashav).** The cost study (RQ4) is milestone M6, where 295B starts, and its pipeline already runs. The
pilot on development tasks completed every block on both backends, with no other job on the nodes, and recorded
every metric its configurations produce: latency, decode time, energy and idle power on the GPU, and memory. From
its Q4_0 steps we measured the CPU speed and sized the full CPU runs; the CPU estimate shows the node-hours and the
wall time. It reuses the registry, runner, backends and profiler, the same pipeline you just saw, so the 295B cost
work builds on what runs today. No repair-vs-Q4_0 cost is shown: that is a confirmatory claim, filed on OSF before any cost-set run.
**(Ekant)** The C4 plan is mine; Yashashav wrote the code and ran the pilot on my behalf (PR #12). The full CPU arm
takes longer than the plan assumed, so its scope is still to be decided.

**Token view (optional; a diagnostic, not study data).** One step of one development task. The same run again,
and llama-server also returns the model's five most likely tokens at every position. Asking for them changes no
token: the green line says both episodes equal the run without them. Same prompt, same words so far; here the two
models' most likely next tokens differ, each samples its own, and from this token on the outputs part, so every
later prompt differs too. Each generated token is shaded by its probability; the pointer shows its top five.

**Shot 10 (all).** Repository and the embargoed OSF registration. Next: the RQ4 claims on OSF, then the cost runs;
the core scope by Dec 11; in 295B, costs (M6), the workshop paper (M7) and the release (M8). To sum up: the core
pipeline runs end to end, each of our parts is in it, and 295B builds on it.

Changed from the RUNBOOK's lines: the four added sentences above (shots 1, 4, 9b, 10); and, because a recording has
no meeting around it, shot 9 drops "on today's agenda" and shot 9b says "still to be decided" for "a decision for
today".

## After

1. End the meeting; Zoom converts and opens the folder with the MP4.
2. Trim the start and end (RUNBOOK, "Recording": the ffmpeg lines) and play the result through once.
3. One member uploads the MP4 to Canvas assignment 7852164 by Fri Dec 4, 11:59 PM. Keep the raw file in the
   shared Drive.

## If we can't all be on one call

Each member records their own rows (on a Mac, Cmd-Shift-5; on any laptop, a Zoom meeting with only themselves,
recorded) and the driver joins the clips (RUNBOOK, "Recording"). Screens other than the live ones look the same on every laptop. On a laptop without
the live setup, shot 4 is a replay: the screen says REPLAY, and the speaker says so.
