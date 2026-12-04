#!/usr/bin/env python3
"""Build the IEEE-format version of the Ch. 1-2 report (Canvas LaTeX template, IEEEtran) from the same sources as
the Word version: ../report/front.md (abstract), ch1.md, ch2.md. Citations [@key] become
\\cite{key} against references.bib (IEEE numeric style); figures come from fig/ (vector PDFs).

Section mapping onto the template's sections:
    I    Introduction            Ch. 1 Introduction, then Proposed Areas of Study and Academic Contribution
    II   Project Architecture    Ch. 2 Introduction (Figures 1 and 2)
    III  System Design           Ch. 2 Architecture Subsystems (Table I: tables are numbered in order of appearance)
    IV-VI, VIII                  part of the final report (CMPE 295B); a one-line note each
    VII  Related Works           Ch. 1 Current State of the Art (Tables II and III)
    (no appendices: the template has none; the Word report's glossary and Appendix A are not carried over)

    python3 build_ieee.py          # writes report.tex
    tectonic report.tex            # writes report.pdf (runs BibTeX itself)
"""
from __future__ import annotations

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "report")

TITLE = "Where 4-Bit Quantization Breaks Small Tool-Calling Agents, and Which Repairs Fix It"
AUTHORS = ["Ekant Kapgate", "Vritika Malhotra", "Yashashav Devalapalli Kamalraj"]   # alphabetical by first name
KEYWORDS = ("Agents, function calling, grammar-constrained decoding, llama.cpp, quantization, "
            "quantization-aware distillation, small language models")
ACK = "The authors are deeply indebted to Dr.~Bertin Cordova-Diba for his guidance on this project."
LATER = r"\emph{This section is part of the final report (CMPE 295B).}"

# Wording that names the Word report's chapters, rewritten for this layout (the only text changes).
REWRITE = {
    "later chapters report these results in full.":
        "the final report presents these results in full.",
    "The rest of this report is organized as follows. The remainder of Chapter 1 defines the scope and contributions "
    "of the study and reviews the state of the art. Chapter 2 presents the architecture of the testbed: its software "
    "components and the cluster infrastructure on which every reported number is measured.":
        "The rest of this report is organized as follows. The remainder of Section I defines the scope and "
        "contributions of the study. Sections II and III present the architecture of the testbed: its software "
        "components and the cluster infrastructure on which every reported number is measured. Section VII reviews "
        "the state of the art. Sections IV to VI and VIII are part of the final report.",
}

FIG = {"fig1_software.png": ("fig/fig1_software.pdf", "fig:software"),
       "fig2_infrastructure.png": ("fig/fig2_infrastructure.pdf", "fig:infrastructure")}
TAB = {1: "tab:benchmarks", 2: "tab:repairs", 3: "tab:components"}


# ---------- inline ----------
UNICODE = [("τ²", r"$\tau^2$"), ("τ", r"$\tau$"), ("²", r"\textsuperscript{2}"), ("→", r"$\rightarrow$"),
           ("×", r"$\times$"), ("–", "--"), ("±", r"$\pm$"), ("≤", r"$\leq$"), ("≥", r"$\geq$"),
           ("é", r"\'{e}"), ("…", r"\ldots{}")]


def esc(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("<", r"\textless{}"), (">", r"\textgreater{}")):
        s = s.replace(a, b)
    s = s.replace("^", r"\textasciicircum{}")
    return s


def inline(text: str) -> str:
    for a, b in REWRITE.items():
        text = text.replace(a, b)
    keep: list[str] = []

    def stash(v: str) -> str:
        keep.append(v)
        return f"\x00{len(keep) - 1}\x00"

    text = re.sub(r"\[(@[^\]]+)\]", lambda m: stash(r"~\cite{" + ",".join(k.strip().lstrip("@") for k in m.group(1).split(";")) + "}"), text)
    text = re.sub(r"`([^`]+)`", lambda m: stash(r"\texttt{" + esc(m.group(1)) + "}"), text)
    text = re.sub(r"https?://[^\s)]+?(?=[.,;]?(?:\s|$|\)))", lambda m: stash(r"\url{" + m.group(0) + "}"), text)
    text = re.sub(r"pass\^k", lambda m: stash(r"pass\textsuperscript{$k$}"), text)
    text = re.sub(r"\bTable (\d)\b", lambda m: stash(r"Table~\ref{" + TAB[int(m.group(1))] + "}"), text)
    text = re.sub(r"\bFigures 1 and 2\b", lambda m: stash(r"Figs.~\ref{fig:software} and~\ref{fig:infrastructure}"), text)
    text = re.sub(r"\bFigure (\d)\b", lambda m: stash(r"Fig.~\ref{" + ["fig:software", "fig:infrastructure"][int(m.group(1)) - 1] + "}"), text)
    text = esc(text)
    for a, b in UNICODE:
        text = text.replace(a, b)
    text = re.sub(r'"([^"]+)"', r"``\1''", text)
    text = text.replace("et al. ", "et al.\\ ")
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", text)
    text = re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], text)
    text = text.replace(" ~\\cite", "~\\cite")
    if any(ord(c) > 127 for c in text):
        raise ValueError("unmapped character in: " + "".join(c for c in text if ord(c) > 127))
    return text


# ---------- blocks ----------
def table(rows: list[list[str]], caption: str, label: str) -> str:
    ncol = len(rows[0])
    weight = [max(len(r[c]) for r in rows) ** 0.6 for c in range(ncol)]
    total = sum(weight)
    width = [w / total for w in weight]           # fractions of \textwidth, padding taken out of each column
    spec = "".join(r">{\raggedright\arraybackslash}p{\dimexpr" + f"{w:.3f}" + r"\textwidth-2\tabcolsep\relax}" for w in width)
    body = [" & ".join(r"\textbf{" + inline(c) + "}" for c in rows[0]) + r" \\ \hline"]
    body += [" & ".join(inline(c) for c in r) + r" \\" for r in rows[1:]]
    return ("\\begin{table*}[!t]\n\\caption{" + inline(caption) + "}\\label{" + label + "}\n\\centering\\footnotesize\n"
            "\\setlength{\\tabcolsep}{4pt}\\renewcommand{\\arraystretch}{1.15}\n"
            "\\begin{tabular}{" + spec + "}\n\\hline\n" + "\n".join(body) + "\n\\hline\n\\end{tabular}\n\\end{table*}\n")


def convert(md: str, h2: str, h3: str) -> str:
    """Markdown block -> LaTeX. h2/h3: the LaTeX commands for ## and ### headings."""
    out, lines, i, caption = [], md.splitlines(), 0, None
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln:
            i += 1
            continue
        if ln.startswith("### "):
            out.append(f"\\{h3}{{{inline(ln[4:])}}}\n")
        elif ln.startswith("## "):
            out.append(f"\\{h2}{{{inline(ln[3:])}}}\n")
        elif ln.startswith("Table: "):
            caption = re.match(r"Table: Table (\d+)\.\s*(.*)", ln)
        elif ln.startswith("!["):
            m = re.match(r"!\[Figure \d+\.\s*(.*)\]\((.+)\)", ln)
            path, label = FIG[m.group(2)]
            out.append("\\begin{figure*}[!t]\n\\centering\n\\includegraphics[width=\\textwidth]{" + path + "}\n"
                       "\\caption{" + inline(m.group(1)) + "}\\label{" + label + "}\n\\end{figure*}\n")
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            n = int(caption.group(1))
            out.append(table(rows, caption.group(2), TAB[n]))
            caption = None
            continue
        elif ln.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append("\\item " + inline(lines[i][2:].strip()))
                i += 1
            out.append("\\begin{itemize}\n" + "\n".join(items) + "\n\\end{itemize}\n")
            continue
        elif re.match(r"\d+\. ", ln):
            items = []
            while i < len(lines) and re.match(r"\d+\. ", lines[i]):
                items.append("\\item " + inline(re.sub(r"^\d+\.\s+", "", lines[i].strip())))
                i += 1
            out.append("\\begin{enumerate}\n" + "\n".join(items) + "\n\\end{enumerate}\n")
            continue
        else:
            out.append(inline(ln) + "\n")
        i += 1
    return "\n".join(out)


def split(md: str) -> dict[str, str]:
    """## sections of a chapter file, by heading."""
    parts = re.split(r"^## (.+)$", md, flags=re.M)
    return {parts[k].strip(): parts[k + 1] for k in range(1, len(parts), 2)}


def owners(ch2: str) -> dict[str, list[str]]:
    """Owner column of Table 3: "Ekant" or "Ekant (R1); Yashashav (R2, R3)" -> {"Ekant": ["C7 (R1)"], ...}."""
    own: dict[str, list[str]] = {}
    for ln in ch2.splitlines():
        m = re.match(r"\| (C\d+) [^|]+\|.*\| ([^|]+) \|$", ln)
        if not m:
            continue
        for part in m.group(2).split(";"):
            pm = re.match(r"\s*([A-Za-z]+)(?:\s*\(([^)]*)\))?", part)
            own.setdefault(pm.group(1), []).append(m.group(1) + (f" ({pm.group(2)})" if pm.group(2) else ""))
    return own


def main() -> None:
    rd = lambda f: open(os.path.join(SRC, f), encoding="utf-8").read()
    front, ch1, ch2 = rd("front.md"), rd("ch1.md"), rd("ch2.md")
    abstract = re.search(r"# Abstract\s+(.+?)\s+# Glossary", front, flags=re.S).group(1).strip()
    c1, c2 = split(ch1), split(ch2)
    proposed = c1["Proposed Areas of Study and Academic Contribution"]
    own = owners(ch2)
    names = {"Ekant": "Ekant Kapgate", "Vritika": "Vritika Malhotra", "Yashashav": "Yashashav Devalapalli Kamalraj"}

    def bio(first: str) -> str:
        comps = own.get(first, [])
        lst = ", ".join(comps[:-1]) + (" and " if len(comps) > 1 else "") + comps[-1] if comps else ""
        return ("\\begin{IEEEbiographynophoto}{" + names[first] + "}\nis a graduate student in the M.S. Software "
                "Engineering program at San Jose State University, San Jose, CA, USA (expected May 2027). "
                + (f"In this project, {names[first].split()[-1] if first != 'Yashashav' else 'Devalapalli Kamalraj'} owns components {lst} of the testbed (Table~\\ref{{tab:components}})." if lst else "")
                + "\n\\end{IEEEbiographynophoto}\n")

    tex = TEMPLATE
    tex = tex.replace("@@TITLE@@", inline(TITLE))
    tex = tex.replace("@@PDFTITLE@@", TITLE)
    tex = tex.replace("@@AUTHORS@@", ", ".join(AUTHORS))
    tex = tex.replace("@@ABSTRACT@@", inline(abstract))
    tex = tex.replace("@@KEYWORDS@@", KEYWORDS)
    # Section I: the Word report's "Proposed Areas of Study and Academic Contribution" becomes subsections A-C
    intro = convert(c1["Introduction"], "subsection", "subsubsection") + convert(proposed, "subsection", "subsection")
    intro = intro.replace("\\subsection{Scope}", "\\subsection{Proposed Areas of Study}")
    intro = intro.replace("\\subsection{Contributions}", "\\subsection{Academic Contribution}")
    tex = tex.replace("@@INTRO@@", intro)
    tex = tex.replace("@@ARCH@@", convert(c2["Introduction"], "subsection", "subsubsection"))
    tex = tex.replace("@@DESIGN@@", convert(c2["Architecture Subsystems"], "subsection", "subsection"))
    # the repair-comparison table follows the benchmark table, so it floats with it instead of into the references
    rel = convert(c1["Current State of the Art"], "subsection", "subsection")
    start = rel.rfind("\\begin{table*}", 0, rel.index("\\label{tab:repairs}"))
    end = rel.index("\\end{table*}\n", start) + len("\\end{table*}\n")
    block, rel = rel[start:end], rel[:start] + rel[end:]
    at = rel.index("\\end{table*}\n", rel.index("\\label{tab:benchmarks}")) + len("\\end{table*}\n")
    tex = tex.replace("@@RELATED@@", rel[:at] + block + rel[at:])
    tex = tex.replace("@@LATER@@", LATER)
    tex = tex.replace("@@ACK@@", ACK)
    tex = tex.replace("@@BIOS@@", "\n".join(bio(n.split()[0]) for n in AUTHORS))
    with open(os.path.join(HERE, "report.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    print("wrote report.tex")


TEMPLATE = r"""%% Built by build_ieee.py from ../report/*.md; edit the sources, not this file.
%% Template: SJSU CMPE 295A LaTeX report template (IEEEtran, bare_conf.tex V1.4b by Michael Shell).
\documentclass{IEEEtran}
\usepackage[T1]{fontenc}

\usepackage{amssymb}
\usepackage[cmex10]{amsmath}
\usepackage{algorithmic}
\usepackage{array}
\usepackage[hyphens]{url}
\usepackage{cite}
\ifCLASSOPTIONcompsoc
\usepackage[caption=false,font=normalsize,labelfont=sf,textfont=sf]{subfig}
\else
\usepackage[caption=false,font=footnotesize]{subfig}
\fi
\usepackage{mdwmath}
\usepackage{mdwtab}
\usepackage{multirow}
\usepackage{graphicx}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={@@PDFTITLE@@}, pdfauthor={@@AUTHORS@@}}

\def\figref#1{Fig.~\ref{#1}}
\def\secref#1{Section~\ref{#1}}
\def\tabref#1{Table~\ref{#1}}
\hyphenation{op-tical net-works semi-conduc-tor decoding}

\begin{document}
\bstctlcite{IEEEexample:BSTcontrol}

\title{@@TITLE@@}

\author{\IEEEauthorblockN{@@AUTHORS@@} \\
 \IEEEauthorblockA{Computer Engineering Department\\
 San Jose State University (SJSU)\\
 San Jose, CA, USA \\
 Email: \{ekant.kapgate, vritika.malhotra, yashashav.devalapallikamalraj\}@sjsu.edu}
}

\maketitle

\begin{abstract}
@@ABSTRACT@@
\end{abstract}

\begin{IEEEkeywords}
@@KEYWORDS@@
\end{IEEEkeywords}

\IEEEpeerreviewmaketitle

\section{Introduction}\label{sec:introduction}
@@INTRO@@

\section{Project Architecture}\label{sec:architecture}
@@ARCH@@

\section{System Design}\label{sec:design}
@@DESIGN@@

\section{Evaluation Methodology}\label{sec:evaluation}
@@LATER@@

\section{Results}\label{sec:results}
@@LATER@@

\section{Discussion}\label{sec:discussion}
@@LATER@@

\section{Related Works}\label{sec:related}
@@RELATED@@

\section{Conclusions}\label{sec:conclusions}
@@LATER@@

\section*{Acknowledgment}
@@ACK@@

\bibliographystyle{IEEEtran}
\bibliography{references}

@@BIOS@@

\end{document}
"""

if __name__ == "__main__":
    main()
