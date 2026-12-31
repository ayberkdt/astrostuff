# The price of the distance ladder in universes without formulas

[main.pdf](main.pdf): a short paper, a draft. What does the distance ladder of Cepheids and supernovae cost in the best universe if the primordial spectrum, the ionization history, the potential of an early scalar field and the late expansion are each *any function* of a class?

Every number in the text and in the table is written by `projects/hubble_constant/tables.py` into `numbers.tex` and `tables/`, the figures by `projects/hubble_constant/figures.py`. The page layout is in [journal_style.tex](../journal_style.tex).

```
cd papers/hubble_constant && latexmk -pdf main.tex
```

State: a working draft that has not been checked line by line. Before it goes anywhere:

1. Read the works that the [literature review](../../plan/active/without-formulas/LITERATURE_AND_NOVELTY.md) marks as "abstract", and search NASA ADS, which could not be reached.
2. Repeat one joint fit with another code for the spectra. CAMB was compared with changed recombinations and with the best universes that have an axion-like field, but the search itself was made with one program only.
3. Decide whether the result is worth a paper: the physical conclusions are known for families of models. New is that they hold for whole classes and on one scale, that every measurement is used at once, and that one of the conclusions has a proof.
