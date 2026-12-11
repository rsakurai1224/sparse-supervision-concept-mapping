# Manuscript PDF bundle

This directory contains the LaTeX sources, the 11 referenced figures, and compiled PDFs for the main manuscript and supplement (`main_vr1.pdf` and `supp_vr1.pdf`). The bibliographies are embedded in the `.tex` files.

Build from this directory with TeX Live and `latexmk`:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error supp_vr1.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error main_vr1.tex
```

Compile the supplement first because `main_vr1.tex` reads its cross-reference labels from `supp_vr1.aux`.
