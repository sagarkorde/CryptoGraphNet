# CryptoGraphNet LaTeX Project

This folder contains the updated LaTeX manuscript and supporting assets after the reviewer-driven corrections, benchmark reruns, and standalone NOS heuristic baseline addition.

## Files

- `main.tex`: updated manuscript source
- `response_to_reviewers.tex`: LaTeX response letter
- `figures/`: manuscript figure assets

## Included revisions

- corrected F01 block-height leakage wording aligned with the code fix
- updated Elliptic and custom benchmark tables using the current five-seed summaries
- added the standalone NOS heuristic baseline to the manuscript discussion and result tables
- strengthened mathematical explanations around the NOS equations and Proposition 2
- restored the Figure 1 architecture panels as real image assets rather than a placeholder

## Notes

- The bibliography is stored directly inside `main.tex` using `thebibliography`, so the manuscript can be uploaded to Overleaf without BibTeX preprocessing.
- The reviewer-response letter is provided as a separate LaTeX file for convenience during resubmission.
- No local LaTeX engine was available on this machine, so the project was updated and checked structurally, but not compiled here.

## Suggested compilation

Upload the folder to Overleaf, or compile locally with:

```bash
pdflatex main.tex
pdflatex main.tex
```

For the reviewer response:

```bash
pdflatex response_to_reviewers.tex
pdflatex response_to_reviewers.tex
```
