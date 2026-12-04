# Camera-ready LaTeX: NewInML Workshop at NeurIPS 2026

Build: `python3 build.py && latexmk -pdf main.tex` (or upload `overleaf_upload.zip` to Overleaf and compile `main.tex`).

- `main.tex`: official NeurIPS 2026 style (`neurips_2026.sty`, workshop track, `final`), the workshop's required footer line, title, authors, abstract, body, references, appendix.
- `build.py`: converts the Claude Doc export (`source_doc_export.md`) into `abstract.tex`, `body.tex`, `appendix.tex`. Re-export the doc and rerun after edits there.
- `refs.bib`: references, author initials as in the paper.
- `figures/`: vector PDFs of every figure (Figures 1a and 1b are separate files).

Checks against the workshop email:
- NeurIPS 2026 template: yes. Footer replaced with "NewInML Workshop at the 40th Conference on Neural Information Processing Systems (NeurIPS 2026), Paris, France, 2026."
- 2 to 8 pages excluding references: main text ends on page 8; references start on page 8.
- De-anonymised: yes. Manan Wadhwa and Shivam Dubey (equal contribution, co-first authors), Redarc Labs and Secure AI Futures Lab.
- Title: uses the accepted OpenReview title, which is locked. Email the organisers to change it.
