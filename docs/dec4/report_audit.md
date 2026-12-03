# Report Ch. 1–2: audit of draft v1 (2026-11-19) against the Canvas assignment and template

Canvas assignment 7852172 (group, 25 pts, **due and locked Fri 2026-12-04 11:59 PM PT**). Rubric: advisor
"describes project sufficiently" 15, instructor "followed template" 5, instructor "writing quality" 5.
Template: `295A Final Report - 1st 2 Chapters-1.docx` (Canvas file 88201936). Checked: the built
`CMPE295A_Report_Ch1-2_draft_2026-11-19.pdf` (49 pages) and `.docx`, plus the sources in `docs/dec4/report/`.

## Template items

| Template item | Draft v1 | Action |
|---|---|---|
| Title page: title, "A Project Report Presented to … Master of Science in Software Engineering" | present | confirm each member's degree program (the line names MSSE for all three) |
| Authors in alphabetical order by last name | Devalapalli Kamalraj, Kapgate, Malhotra: correct | none |
| Graduation month/year | **placeholder left**: "[Your graduation month/year]" | **fixed in v2**: May 2027 (confirmed for all three, 2026-11-30) |
| Copyright page | **placeholder left**: "Copyright © [your graduation year]" | **fixed in v2**: 2027 |
| APPROVED line with advisor | "Dr. Bertin Cordova-Diba, Project Advisor": present | none |
| Abstract, updated from the Abstract assignment | present, rewritten for the current scope | optional: say the OSF registration was filed (2026-11-22) and the confirmatory runs finished |
| Acknowledgments | present | none |
| Table of Contents | **no page numbers** (PAGEREF fields never updated) | **fixed in v2** (`export_pdf.sh` updates all three indexes before the export) |
| List of Figures | **"Error! No table of figures entries found."** | **fixed in v2** (`export_pdf.sh` updates all three indexes before the export) |
| List of Tables | **"Error! No table of figures entries found."** | **fixed in v2** (`export_pdf.sh` updates all three indexes before the export) |
| Ch. 1: Introduction; Proposed Areas of Study and Academic Contribution; Current State of the Art | all three present (Scope, Contributions, Why It Matters; five state-of-the-art subsections and a summary) | none |
| Ch. 2: Introduction with a diagram; Architecture Subsystems | present (Figures 1 and 2, Table 3) | none |
| Glossary | present | none |
| References (APA; the syllabus points to APA 6 and the Purdue OWL) | present; 47 entries | see APA notes below |
| Appendix "Description of Implementation Repository" | **heading only, no content** in v1 | **fixed in v2**: `report/appendix.md` (repository, layout, how to reproduce a run, branch note) |

## Build and file problems

1. **The report can't be rebuilt from the repository.** `build_report.py` reads
   `../../../../workbook_md/references.md`, which is outside the repo, so nobody but its author can rebuild.
   Fix: commit `docs/dec4/report/references.md` and point the default `--refs` at it.
2. **File metadata is the template's.** `docProps/core.xml` has title "TITLE OF YOUR DISSERTATION GOES" and
   creator/lastModifiedBy "Keith Perry", and the PDF inherits both. Anyone who opens Properties sees them.
   Fix: set the title to the report title and the author to the three members.
3. **Fields not updated** (TOC, list of figures, list of tables). The builder's docstring says Word updates them on
   open, but the PDF was exported by LibreOffice without an update. Fix: refresh every index during the export and
   check the PDF text for "Error!" before submitting.

## APA notes (reference list)

- Several entries end with two URLs (a DOI and an arXiv abs link). APA gives one: keep the DOI.
- Some entries shorten the author list with "et al." (e.g. Bakouch et al.). APA 6 lists up to seven authors, then
  the first six, an ellipsis and the last; APA 7 lists up to 20. "et al." belongs in the in-text citation, not in
  the reference entry. Resolved in v3 (see "Changes in v3").

## Content currency (checked against `docs/m3_tracking.md`, 2026-11-27)

Ch. 2 already describes R2b, R2c and the R3 arms. The abstract and Ch. 1 call the main results development data
and the analysis pre-registered, which is still true for Ch. 1–2. No results chapter is required here, so no
confirmatory numbers are added.

## Status after v2 (2026-11-30)

`CMPE295A_Report_Ch1-2_v2_2026-11-30.docx/.pdf` (49 pages). The text of v1 is unchanged apart from the fixes below.
- Build problem 1 fixed: `docs/dec4/report/references.md` (64 entries, rebuilt from v1's reference list; each
  citation key matched exactly one entry). `--refs` now defaults to it.
- Build problem 2 fixed: title and author metadata set by the builder.
- Build problem 3 fixed: `docs/dec4/report/export_pdf.sh` updates the table of contents and both lists in a headless
  LibreOffice, exports the PDF, and fails if any "Error!" text remains.
- APA: 13 entries trimmed to one URL (the DOI when there is one). Still open: entries that end their author list with
  "et al." need the full list from the source papers.
- Appendix A written (`report/appendix.md`; it was empty in v1). The PDF is now 50 pages.
- Writing pass: 14 run-on sentences split at their semicolons or clause joints (abstract 1, Ch. 1 10, Ch. 2 3); citations unchanged, wording changed only at the joints (e.g. "The outputs, however,", "R2c is a step-selective variant"). Mechanical checks clean (no repeated words or stray spaces).
- Still open after v2: degree line per member; APA author lists ending in "et al." (closed in v3, below); the team's
  own read-through.

### Rubric criteria (Canvas 7852172, rubric "295A Final Report (1)", 25 pts; checked 2026-11-30 against v2, then v3)

The assignment asks for a PDF (the only allowed extension), one submission for the group (graded as a group). Its
note says "Proposed Areas of Study and Academic Contribution" should explain the project's boundaries and why it
matters, and is not graded here.

| Criterion | Points | Status after v2 and v3 | Gap or action |
|---|---|---|---|
| Advisor: Describes project sufficiently (15 = journal quality, 10 = capstone quality, 5 = below expectations) | 15 | Ch. 1 states the problem, four research questions, scope, four contributions and their significance, and reviews the state of the art (64 references, Tables 1 and 2). Ch. 2 gives the software and infrastructure views (Figures 1 and 2), a component table (Table 3) and one paragraph per component with its design choice and test. Development numbers trace to `results/` (see "Number provenance" below). | The grade is the advisor's judgment, and the advisor has not seen v2 or v3 yet. Questions 4 to 9 below are accuracy points a careful reader could raise. |
| Instructor: Followed template (5 / 3 / 1) | 5 | Every section of the SJSU template is present, in the template's order: title page, copyright page, APPROVED with the advisor, Abstract, Acknowledgments, Table of Contents, List of Figures, List of Tables, Ch. 1 (Introduction; Proposed Areas of Study and Academic Contribution; Current State of the Art), Ch. 2 (Introduction with diagrams; Architecture Subsystems), Glossary, References, Appendix "Description of Implementation Repository". The added third-level subsections fall under the rubric's "flexibility allowed in the chapters". The table of contents and both lists are filled in, with page numbers. | Degree line not yet confirmed per member (handoff I2). |
| Instructor: Writing quality (5 / 3 / 1; Criterion recommended) | 5 | The v2 writing pass, plus the v3 consistency fixes below. Mechanical checks are clean. | Nobody has run Criterion, which the rubric recommends; a team member can run it on the v3 PDF. The team read-through (Dec 2) is still to come. |

## Changes in v3 (2026-11-30)

`CMPE295A_Report_Ch1-2_v3_2026-11-30.docx/.pdf`, 50 pages, built with the handoff §2 commands (literal v3 file names).
`build_report.py` takes the output name from `--out`, so the builder needed no change. v2 was not modified (checksums
identical before and after the build).

APA author lists (APA 7: up to 20 authors listed in full; with 21 or more, the first 19, an ellipsis and the last).
- **Bakouch et al. (2025), SmolLM3**, the only entry whose author list ended in "et al.": the list was checked
  against https://huggingface.co/blog/smollm3. The post has 23 authors. The entry now gives the first 19 in byline
  order, an ellipsis, and Wolf, T. The byline shows the 16th author only as "Joshua"; his surname (Lochner) comes
  from the citation block on the same page. The in-text citation is still "Bakouch et al., 2025".
- Xin et al. (2026) and Yang et al. (2025) already use the 19-ellipsis-last form. Both were checked against their
  arXiv pages (https://arxiv.org/abs/2601.20088, 29 authors; https://arxiv.org/abs/2505.09388, 60 authors): the
  first 19 names and the last name match. No change.
- No reference entry contains "et al." any more. Note: the syllabus points to APA 6, but the list follows APA 7
  throughout, as the Xin and Yang entries already did.

Consistency fixes (each a small wording change; no number was changed):
- Ch. 1, Introduction: the KL sentence now says "on the CUDA backend". The range 1.5 to 5.4 holds on CUDA
  (1.50 to 5.36); on CPU it is 1.45 to 5.55.
- Ch. 1, Introduction, and Ch. 2, C3: the backend-parity figures are scoped to the three Qwen3 models. Only
  `results/m2/parity_qwen3-{0.6b,1.7b,4b}.json` exist.
- American spelling throughout: "modelled", "labelled" and "analysed" became "modeled", "labeled" and "analyzed".

Checks run: `pdfinfo` (50 pages); `pdftotext ... | grep -c 'Error!'` (0); the title page, table of contents (with
page numbers), List of Figures (2 entries) and List of Tables (3 entries) read in the PDF text; a text diff
against v2 shows only the changes above plus line reflow. Figure and table references all resolve: Figures 1 and 2
and Table 3 are cited in Ch. 2, and Tables 1 and 2 in Ch. 1, each before it appears. The graduation date reads
May 2027 on the title page, and the copyright year is 2027.

## Degree line (handoff I2; not changed)

"Master of Science in Software Engineering" is a bold run inside the title-page table of the SJSU template
(Canvas file 88201936). It is carried unchanged into `docs/dec4/CMPE295A_Report_Ch1-2_outline_2026-11-09.docx`,
which `build_report.py` uses as its `--template`. The builder does not touch it: `FRONT_FILL` in
`build_report.py` replaces only "[Your graduation month/year]" and "[your graduation year]". If the line has to
change, add a `FRONT_FILL` entry keyed on that exact string (or edit the outline .docx), then rebuild.

## Number provenance (spot check of Ch. 1, Ch. 2, Appendix A and the abstract, 2026-11-30)

Project numbers, with their source (recomputed from the JSON files on 2026-11-30):

| Number in the text | Source |
|---|---|
| Q4_0 KL 1.5 to 5.4 times Q4_K_M and IQ4_XS; Qwen3-0.6B 0.246 / 0.108 / 0.102 | `results/m3/kl_cuda_*.json`, `variants.*.kld_mean` (CUDA ratios 1.50 to 5.36) |
| Parity: identical outputs 90.5% to 96% (BF16), 53% to 67% (Q4_0); differing 4% to 9.5% and 33% to 47%; 200 prompts; identical prompt tokens | `results/m2/parity_qwen3-*.json`, `output_identical`, `prompt_tokens_identical`, `n` |
| BF16 episode success 1.0% (SmolLM3-3B) to 50.2% (LFM2.5-2.6B) | `results/m3/damage_map_v1.json`, `models.*.success.BF16.all.mean` (0.0096, 0.5023) |
| Amplification up to 1.33× (SmolLM3-3B, Q4_0); no step-level change for Qwen3-4B; lower Q4_0 success in every model | `damage_map_v1.json`, `cells.*.any_failure.ratio` and `ratio_ci95`, and `success` |
| 100 tasks per BFCL category; 201 τ² write tasks; 501 tasks | `results/m3/benchmark_domains.json` (26 + 104 + 71 write tasks) |
| 2,505 episodes per configuration (abstract: about 2,500) | 501 tasks × (4 sampled trials + 1 greedy pass): `configs/experiment/ref_*.yaml` (`baseline_seeds: [1, 2, 3, 4]` plus the greedy pass at seed 0) |
| Evaluator agreement on every episode, all six models | `results/m2/evaluator_agreement*.json` (no disagreements) |
| 104 of 104 episodes in the resume test | `results/m2/s10_check.json` (`planned`, `done`) |
| Planted effects recovered, none flagged on null data | `results/m2/planted_effect.json` (`pass`: true) |
| Layer-selective file at 5.5 bits per weight | `results/m3/r2b_selection_*.json` (`target_bpw`) |
| Context 40,960 tokens; 4,096 new tokens per step | `results/m2/parity_*.json` (`decoding`), `configs/experiment/*.yaml` (`n_predict`), decision 1 in `docs/m2_decisions.md` |
| Four attempts; NVML every 200 ms; 10,000 resamples; checkpoints every 30 minutes | `testbed/logger.py` (`MAX_INFRA_ATTEMPTS`), `testbed/profiler.py` (`period_s`), `testbed/stats.py` (`n_boot`), `train/qad.py` (`--ckpt-minutes`) |
| llama.cpp d812350 | `results/m2/parity_*.json` (`server_build`) |
| τ²-bench ends after ten failed calls; BFCL 20 steps per turn; simulated user gpt-oss-20b at temperature 0 | `configs/experiment/ref_*.yaml` (`tau2_settings.max_errors`, `max_steps_per_turn`, `simuser_settings`) |
| Walltimes, two GPU nodes per user, P100/A100/H100 | `docs/cluster.md` (see questions 4 and 5) |

Literature numbers (for example 8 GB and 2.5 GB, 62.3% to 16.8%, 1%, 13.6%, 2%, 1 to 3%, 10 to 15%, 21 to 52 points,
40%, 54%, 48.4% to 73.4%, 10,000 schemas, 14 failure modes, a 17-point gap) come from
the cited papers, not from `results/`. They were not re-checked against the papers in this pass.

## Changes in v4 (2026-12-02)

`CMPE295A_Report_Ch1-2_v4_2026-12-02.docx/.pdf`, 50 pages, built with the same commands. v2 and v3 are unchanged.
Team read: Ekant and Vritika said the draft looks fine (reported 2026-12-02). Degree line: all three members are
MSSE, so the template line stands (question 1 closed). Submission: Yashashav uploads the v4 PDF on Thu 2026-12-03
(question 3 closed).

Accuracy fixes in Ch. 2 (open questions 4, 5, 6 and 9):
- Cluster facts: "two days on the GPU partitions" now reads "two days on the GPU partition the runs use". The runs
  use `gpuqs` (2 d 1 h); `gpuqm` allows 7 d 1 h (`docs/cluster.md`).
- Cluster facts: "one A100 node's GPU 0 is still excluded" now reads "one A100 node is still excluded". A100 jobs
  exclude the whole of cs002 (`docs/cluster.md`, known bad nodes).
- C9: "an exclusively allocated node" now reads "a node reserved for the job (all four GPUs and all memory of an A100
  node for CUDA, an exclusive node for CPU)". Since commit 089853e the CUDA cost jobs take `gpu:a100:4`, 56 CPUs and
  all memory, because `--exclusive` is refused on the GPU partitions; the CPU jobs keep `--exclusive`.
- C1 and C3: the requirement IDs (FR-E2, FR-E17) were dropped. The test names (evaluator agreement, backend parity)
  already say what each test is, and the report does not define the Workbook 2 requirement IDs.

APA (question 8, a change to `build_report.py`):
- APA 7 section 8.20: first authors who share a surname but not initials now carry their initials in every in-text
  citation: P. Dong, Y. Dong and Z. Dong; K. Park and Y. Park; S. Li and Y. Li. The year suffixes that only
  separated different authors (Dong 2025a/b, Park 2024a/b) are gone.
- APA 7 section 9.47: works by the same author in the same year now get their letters in title order (the date
  string used to decide). Liquid AI (2026a) is now "Introducing LFM2.5" (January 5) and Liquid AI (2026b) the QAD
  post (August 19), in the text and in the reference list; v3 had them the other way round.

Question 7 (backend parity) is unchanged: only the Qwen3 parity files exist, and the text is already scoped to the
three Qwen3 models. Question 10 (Criterion) is still open.

Checks run: `pdfinfo` (50 pages); `pdftotext ... | grep -c 'Error!'` (0); title page (MSSE, May 2027), table of
contents with page numbers, List of Figures (2) and List of Tables (3) read in the PDF text; PDF metadata title and
authors correct; a word-level text diff against v3 shows only the changes above plus line reflow.

## Open questions for the team (also on the Dec 4 agenda)

1. ~~Each member's degree program, for the degree line (handoff I2)~~: all three MSSE, confirmed 2026-12-02.
2. ~~Graduation month/year~~: May 2027, confirmed.
3. ~~Who submits on Canvas, and by when~~: Yashashav, Thu Dec 3 (v4 PDF).
4. Ch. 2, cluster facts: "two days on the GPU partitions". `docs/cluster.md` gives `gpuqs` 2 d 1 h but `gpuqm`
   7 d 1 h. Should the sentence name the partition the runs use?
5. Ch. 2, cluster facts: "one A100 node's GPU 0 is still excluded". `docs/cluster.md` says A100 jobs exclude the
   whole node (`--exclude=cs002`). Reword?
6. Ch. 2, C9: "an exclusively allocated node". Since commit 089853e, the CUDA cost jobs take all four GPUs of an A100
   node instead of `--exclusive`, and only the CPU jobs stay exclusive. Ekant to confirm the wording.
7. Backend parity exists only for the Qwen3 models. Were SmolLM3 and LFM2.5 parity runs made? If so, commit their
   JSON files and widen the two sentences again.
8. APA 7 §8.20: when first authors share a surname but have different initials, the in-text citation uses the
   initials instead of a/b suffixes. This affects Dong P. and Dong Y. (now "Dong et al., 2025a/2025b") and Dong Z. (2019),
   Park K. and Park Y. (now "Park et al., 2024a/2024b"), and Li S. (2024) and Li Y. (2026). The fix is a change to `build_report.py`. Make it?
9. Ch. 2 cites the requirement IDs FR-E2 and FR-E17 without defining them. Define them, or drop the IDs?
10. Can someone run Criterion on the v3 PDF (the writing-quality criterion recommends it)?
