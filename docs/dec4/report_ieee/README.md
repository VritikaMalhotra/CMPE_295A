# Report Ch. 1–2 in the course's LaTeX template (IEEEtran)

The Canvas assignment "Report – First 2 Chapters" allows the course's LaTeX template (`Report_Template-research.zip`,
IEEEtran) in place of the Word template. This folder builds that version from the same sources as the Word report
(`../report/*.md`), so the text stays identical apart from the cross-references noted in `build_ieee.py`.

```bash
bash build.sh            # report.tex from ../report/*.md, then report.pdf (needs python3 and tectonic)
bash fig/src/build.sh    # the two figures as vector PDFs (needs Chrome and poppler)
```

| Template section | Content |
|---|---|
| I. Introduction | Ch. 1 Introduction; Proposed Areas of Study and Academic Contribution |
| II. Project Architecture | Ch. 2 Introduction, Figs. 1 and 2 |
| III. System Design | Ch. 2 Architecture Subsystems, component table |
| VII. Related Works | Ch. 1 Current State of the Art, benchmark and repair tables |
| IV–VI, VIII | part of the final report (CMPE 295B) |

- Authors in alphabetical order by first name.
- References in IEEE numeric style from `references.bib`, a conversion of `../report/references.md` with the same keys.
- No appendices or glossary, as in the template.
- `IEEEtran.cls` is the copy shipped with the template.
