# The paper

*Who Decides Matters: Moderator Prompts Confound Role-Prompt Comparisons in Multi-Agent LLM Claim
Verification*. Chhavi Pareek, Hitarth Mehra, Manonmani S (RVCE). For Prompt Engineering (CS375TGF).
IEEE conference format (IEEEtran, two columns), 6 pages.

The paper reads in one line: how the panel works (Sec. III, Fig. 1), how we study its moderator from
the logs (Sec. IV, Fig. 2), then three research questions (Sec. V): what the moderator loses against a
vote, whether it changes which role prompts look best, and which part of its prompt is responsible.

| File | What it is |
|---|---|
| `main.tex`, `main.pdf` | the paper (every number comes from `results/pe_paper/`) |
| `main_blind.tex`, `main_blind.pdf` | the same paper for double-blind review: no authors, no acknowledged people, the authors' earlier paper cited anonymously, no repository link. It only switches `\ifblind` in `main.tex`; edit `main.tex` |
| `main.tex` (TikZ) | Figure 1 (how the panel works) and Figure 2 (the study workflow) are drawn in the source |
| `make_figs.py` | Figure 3 (`figs/fig_gap.pdf`), computed from `results/pe_paper/logs.json` |
| `figs/fig_variants.pdf`, `tables/ablation.tex` | Figure 4 and Table III, written by `scripts/pe_paper/analyze_judges.py` |
| `figs/` | the figures |

Build, from the repo root:

```sh
uv run --with numpy --with matplotlib python paper_pe/make_figs.py
cd paper_pe && pdflatex main.tex && pdflatex main.tex
pdflatex main_blind.tex && pdflatex main_blind.tex   # the double-blind copy
```

The analyses behind the numbers are in [`scripts/pe_paper/README.md`](../scripts/pe_paper/README.md).
