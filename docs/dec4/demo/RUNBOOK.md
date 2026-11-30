# Dec 4 demo: recording runbook

Storyboard: `docs/dec4/demo_storyboard.md`. Shot script: `docs/dec4/demo/demo.py`. Frames:
`docs/dec4/demo/frames/shot01_title.png`, `shot10_closing.png` (rebuild with `make_frames.py`).

## Before (30 min)

1. VPN on; `ssh hpc true` works (shots 3–5 read the cluster with `--live`).
2. Fresh clone at the branch being shown, or `git pull`; from the repository root run
   `python docs/dec4/demo/demo.py all`. It must finish without errors.
3. Dry-run the live shots: `python docs/dec4/demo/demo.py 3 --live`, `4 --live`, `5 --live`.
4. Terminal: dark theme, font ≥ 16 pt, 1920×1080 window, prompt without home-directory paths
   (`export PS1='$ '`). Close other windows and notifications (Do Not Disturb on).
5. Nothing secret on screen: no tokens, no `~/.ssh`, no browser tabs with mail.

## Order (about 9.5 min)

| Shot | Presenter | Screen | Command |
|---|---|---|---|
| 1 | Yashashav | `frames/shot01_title.png` full screen, cameras on | — |
| 2 | Yashashav | terminal | `python docs/dec4/demo/demo.py 2` |
| 3 | Ekant | terminal | `python docs/dec4/demo/demo.py 3 --live` |
| 4 | Ekant | terminal | `python docs/dec4/demo/demo.py 4 --live` |
| 5 | Ekant | terminal | `python docs/dec4/demo/demo.py 5 --live` |
| 6 | Vritika | `docs/codebook_v0.md` and the κ report, or the fallback line (storyboard) | — |
| 7 | Vritika | terminal, then the figure | `python docs/dec4/demo/demo.py 7 --open` |
| 8 | Yashashav | terminal | `python docs/dec4/demo/demo.py 8` |
| 9 | Ekant | terminal | `python docs/dec4/demo/demo.py 9` |
| 10 | all | `frames/shot10_closing.png` | — |

Each presenter says what the screen shows and which part they built (storyboard "Built by" column). If a live
shot fails, rerun it without `--live`: the offline output comes from the committed files.

## Recording

- **Live (Dec 4, 1:00 PM Google Meet):** share one terminal window; record the call if Bertin agrees. Afterwards
  trim it to the demo part.
- **Recorded (Dec 3 evening):** Zoom cloud recording or OBS at 1080p, 30 fps. If we can't meet, each presenter
  records their own shots with the same commands; Yashashav joins the clips in shot order.
- Export MP4 (H.264). If the file is too large for Canvas, upload it to the shared Drive and submit the link.

## After

- One member uploads the MP4 or link to Canvas "Demonstrate Early Prototype to Advisor" (assignment 7852164) by Fri
  Dec 4 11:59 PM.
- Keep the raw clips in the shared Drive.
