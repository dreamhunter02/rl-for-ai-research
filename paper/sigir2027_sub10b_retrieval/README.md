# SIGIR 2027 Full Paper Draft (`acm sigconf`, Double-Blind)

**Title:** *Exploring the Agentic Retrieval Capabilities of Sub-10B Parameter Models via Harness Engineering: A Four-Factor Causal Failure Decomposition*  
**Target Venue:** 50th International ACM SIGIR Conference on Research and Development in Information Retrieval (**SIGIR 2027**, San Jose, CA)  
**Deadlines:** Abstract **Jan 14, 2027 (AoE)** | Full Paper **Jan 21, 2027 (AoE)**  
**Format:** ACM `sigconf` two-column (`\documentclass[sigconf,anonymous,review]{acmart}`), max **9 pages** (excluding references) + unlimited references.

## Files
- `main.tex` — Complete double-blind ACM `sigconf` LaTeX manuscript (zero external image files; uses native `booktabs` tables and pure vector `tikz`/`pgfplots` figures).
- `references.bib` — 44 verified BibTeX references (2020–2026 IR, agentic RAG, harness engineering, looped transformers, post-training, and verifiable retrieval benchmarks).

## Building (Overleaf or Local TeX Live)
Upload `main.tex` and `references.bib` directly to Overleaf (select compiler `pdfLaTeX`, TeX Live 2024+), or run locally with TeX Live installed:
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Pre-Submission Checklist (Before Jan 14 / Jan 21, 2027)
1. **Drop in `Dory-1.0-4B` Step B (`RL-Only` GRPO)** locked `N=232` numbers into the final row of Table 6 (`main.tex` search: `Step B: Capacity-Matched RL-Only`).
2. *(Optional, high-ROI)* Run **`SFT-Only` on Zero-Shot OOD (`DocFinQA` + `FinDER`)** to populate the last missing cell in Table 7.
3. *(Optional, high-ROI)* Run **1 non-financial verifiable long-doc IR benchmark** (`QASPER` or `HybridQA`, `N=150–200`) under the identical Passive RAG vs. Active Harness protocol.
4. **Verify page budget** after compiling: confirm main body + tables + figures + appendices fit within **9 pages** (references are unlimited).
5. **Prepare anonymized code/harness artifact** (e.g., Anonymous GitHub / Zenodo archive) and replace the placeholder anonymized link in §1/§8.
