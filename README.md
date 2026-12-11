# Explicit envelopes of quadratics on polytopes in R^3

Catalog of closed-form cell formulas for the convex envelope of a quadratic
with one positive (or one negative) eigenvalue on a polytope in R^3, with
worked examples and an independent check against linear programming.

## Layout

| Path | Contents |
|------|----------|
| `paper/main.tex` | The paper (condensed version, 25 pages). |
| `paper/archive/main_long_catalog.tex` | The previous long version (34 pages): full catalog with figures, all worked examples, detailed proofs, the LP-check and tetrahedra tables. The scripts' docstrings and this README refer to its results by name. |
| `code/lp_check.py` | Checks every cell formula against the convex envelope computed by linear programming (Table 5). |
| `code/verify_lemmas.py` | Checks Lemma "common point" and Proposition "path of three edges" (and the two-face reduction) against the LP envelope and the catalog formulas. |
| `code/verify_families.py` | Checks Lemma 2 (parallel edges) and the reductions of Section 13 against the LP envelope. |
| `code/explore_families.py`, `explore_rational.py`, `explore_parallel.py` | Search random and designed polytopes for cells of the Section 13 families. |
| `code/family_degree.py` | Exact algebraic degree of a three-edge cell (eliminates the contact equations with sympy; Table 4 of Section 13). |
| `code/explore_faces.py`, `explore_faces_design.py` | Search for cells with a strictly convex face (signature (+,+,-)); every one found has exactly two active faces (Proposition "two contact points"). |
| `code/ff_closed.py` | Checks the closed form for two strictly convex faces (Proposition "two strictly convex faces") against the LP, and that the Section 12.3 formula reduces to a quadratic polynomial. |
| `code/ff_degree.py` | Exact factorization of the two-face stationarity polynomial at rational points. |
| `code/normal_form.py` | Closed form of the quartic cells of Section 13 via the planar normal form (Proposition "normal form of the quartic cells"), checked against the LP. |
| `code/face_edge_parallel.py` | Checks the closed form for a face with an edge parallel to its plane (Section 12.2) against the LP. |
| `code/galois_skew.py` | Verifies the hypotheses of Theorem "three skew edges": smooth tie curve, degree-12 eliminant irreducible over Q, and Galois group S_12 from Frobenius cycle types. Usage: `python3 galois_skew.py cells.json N`. |
| `code/galois_disc.py` | Discriminant-ratio test showing the geometric Galois group of the three-skew-edge cells is S_12. |
| `code/sec6_normal_form.py` | Normal form of the Section 6-7 cells (two skew edges and a vertex), checked against the LP. |
| `code/sec6_galois.py` | Exact degree 3 / 4 of the Section 6-7 cells (irreducibility, Frobenius cycle types, discriminant ratios). |
| `code/explore_incidence.py` | Truncated prisms whose lateral edge lines are concurrent / meet in one pair / two pairs (completeness theorem). |
| `code/tetra_table.py`, `tetra_summary.py` | Reproduce the tetrahedron table (260 random instances; about 25 minutes on two cores: `python3 tetra_table.py 101 130 a.json` and `... 102 130 b.json`, then `python3 tetra_summary.py a.json b.json`). |
| `code/gen_figs.py` | Regenerates the TikZ code of the 12 polytope figures. |
| `results/lp_check_output.txt` | Output of the LP check run (check-against-LP table). |
| `results/tetra_table_output.txt` | Output of the tetrahedron run (tetrahedra table). |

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
