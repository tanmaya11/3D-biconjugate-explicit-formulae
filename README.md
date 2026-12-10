# Explicit envelopes of quadratics on polytopes in R^3

Catalog of closed-form cell formulas for the convex envelope of a quadratic
with one positive (or one negative) eigenvalue on a polytope in R^3, with
worked examples and an independent check against linear programming.

## Layout

| Path | Contents |
|------|----------|
| `paper/main.tex` | The paper (single self-contained file, TikZ figures inlined). |
| `code/lp_check.py` | Checks every cell formula against the convex envelope computed by linear programming (Table 5). |
| `code/gen_figs.py` | Regenerates the TikZ code of the 12 polytope figures. |
| `results/lp_check_output.txt` | Output of the run reported in Table 5. |

## Building the paper

    cd paper
    pdflatex main.tex && pdflatex main.tex

(On Overleaf, set the main document to `paper/main.tex` in Menu -> Main document.)

## Reproducing Table 5

    pip install -r code/requirements.txt
    python3 code/lp_check.py --points 40 --latex

About 80 seconds. The LP is solved by column generation (exact separation on
every edge and 2-face), so the LP value equals f** to within 1e-10; the script
prints the maximum |formula - LP| per cell and LaTeX rows for Table 5.

## Regenerating the figures

    cd code && python3 gen_figs.py

This writes `code/figs/fig01.tex ... fig12.tex`; paste a figure's TikZ block
into `paper/main.tex` to replace the inlined one.
