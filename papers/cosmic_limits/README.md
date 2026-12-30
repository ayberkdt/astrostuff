# What distances can and cannot say about dark energy

| File | Content |
|---|---|
| [main.pdf](main.pdf) | The paper, a draft for Physical Review D or JCAP |
| [supplement.pdf](supplement.pdf) | Likelihood, solver, verification, all tables |
| [REFEREE_REPORT.md](REFEREE_REPORT.md) | A critical report written against the paper, and what was done about it |

Every number in the text and in the tables is written by `projects/cosmic_limits/tables.py` into `numbers.tex` and `tables/`; every figure by `projects/cosmic_limits/figures.py`. The page layout is in [journal_style.tex](../journal_style.tex) and [supplement_style.tex](../supplement_style.tex).

```
cd papers/cosmic_limits && latexmk -pdf main.tex supplement.tex
```

Section V.C uses results of CAMB. Its licence asks that a publication with them goes to arXiv no later than to a journal.

State: a working draft that has not been checked line by line. Before it goes anywhere: read the works that the [literature review](../../plan/active/cosmic-limits/LITERATURE_AND_NOVELTY.md) marks as "abstract", search NASA ADS, and repeat the calculation of at least one number by hand.
