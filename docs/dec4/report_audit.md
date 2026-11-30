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
  the reference entry.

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
- Still open: degree line per member; APA author lists ending in "et al."; the team's own read-through.

## Open questions for the team (also on the Dec 4 agenda)

1. Each member's degree program, for the degree line.
2. ~~Graduation month/year~~: May 2027, confirmed.
3. Who submits on Canvas, and by when (proposed Thu Dec 3, since it locks at the deadline).
