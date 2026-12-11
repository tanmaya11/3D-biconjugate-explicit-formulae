"""Closed form on F+F cells of one quadratic (two strictly convex faces):
  f** = f(P) + grad f(P).(x-P) + a (r1 - r2)^2 + (sqrt(k1)|alpha1| + sqrt(k2)|alpha2|)^2,
a quadratic polynomial on the cell. Checked against the LP envelope, and against
the formula of Section 12.3 (which must then reduce to a polynomial)."""
import json, sys
import numpy as np, sympy as sp
import lp_check as L
from ff_degree import setup

def closed(f, P, e, B1, B2):
    Q = 2 * f.A; g = 2 * f.A @ P + f.b
    a = 0.5 * e @ Q @ e
    M = np.column_stack([B1, B2, e])
    k1 = 0.5 * (B1 @ Q @ B1 - (B1 @ Q @ e) ** 2 / (e @ Q @ e))
    k2 = 0.5 * (B2 @ Q @ B2 - (B2 @ Q @ e) ** 2 / (e @ Q @ e))
    def F(x):
        al1, al2, c = np.linalg.solve(M, np.asarray(x, float) - P)
        r1 = -al1 * (B1 @ Q @ e) / (e @ Q @ e)            # minimizer of q1(t)
        r2 = c + al2 * (B2 @ Q @ e) / (e @ Q @ e)          # minimizer of q2(t) = q(al2 B2 + (c-t) e)
        return f(P) + g @ (np.asarray(x) - P) + a * (r1 - r2) ** 2 + (np.sqrt(k1) * abs(al1) + np.sqrt(k2) * abs(al2)) ** 2
    return F

cells = [c for fn in sys.argv[1:] for c in json.load(open(fn)) if c['family'] == 'FF' and len(c['points']) >= 6]
rng = np.random.default_rng(1); worst = 0; n_tot = 0
for cell in cells[:25]:
    s = setup(cell)
    f = L.Quadratic(cell['A'], cell['b'], cell['c'])
    cl = frozenset(tuple(fc) for fc in cell['faces'])
    (_, n, err, _), = L.run_case(('FF', '', cell['V'], f, 1, [(cl, closed(f, *s))]), 5, rng)
    worst = max(worst, err); n_tot += n
print(f"closed form vs LP on {len(cells[:25])} F+F cells, {n_tot} points: max error {worst:.1e}")

# Section 12.3 example: is N(x)/(x1 - x2 - (2 - sqrt2) x3 + 3) a polynomial?
x1, x2, x3 = sp.symbols('x1 x2 x3'); r2 = sp.sqrt(2)
N = (x1**3 - x1**2*x2 + x1*x2**2 - x2**3 + 3*(x1**2 + x2**2) + (2*r2 - 4)*(x1**2 + x2**2)*x3 + (4 - 2*r2)*x1*x2*x3
     + (9 - 6*r2)*x1*x3**2 + (6*r2 - 9)*x2*x3**2 + (6*r2 - 12)*(x1 - x2)*x3 + (7*r2 - 10)*x3**3 + (27 - 18*r2)*x3**2 + (9*r2 - 18)*x3)
den = x1 - x2 - (2 - r2)*x3 + 3
q, rem = sp.div(sp.Poly(N, x1, x2, x3, extension=r2), sp.Poly(den, x1, x2, x3, extension=r2))
print("Section 12.3: remainder", sp.simplify(rem.as_expr()), "\n  quotient", sp.expand(q.as_expr()))
