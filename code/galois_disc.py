"""Is the geometric Galois group of the three-skew-edge eliminant A_12 or S_12?
If it were contained in A_12, the discriminant of the monic eliminant over Q(x)
would be c * h(x)^2 with c constant, so disc(x0)/disc(x1) would be a square in Q
for any two rational points. We compute the discriminants at rational points
of one cell; a non-square ratio proves the geometric group is S_12."""
import json, sys, itertools
import numpy as np, sympy as sp
from galois_skew import eliminant

def is_rational_square(q):
    q = sp.Rational(q)
    if q <= 0:
        return False
    return sp.sqrt(q.p).is_integer and sp.sqrt(q.q).is_integer

files = [a for a in sys.argv[1:] if not a.isdigit()]
nmax = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 2
cells = [c for fn in files for c in json.load(open(fn)) if c['kind'] == 'disjoint' and c['parallel_pairs'] == 0][:nmax]
for cell in cells:
    discs = []
    for x in cell['points'][:12]:
        x0 = np.round(np.array(x), 3)
        try:
            Rp, _ = eliminant(cell, x0)
        except AssertionError:
            continue
        if Rp.degree() != 12:
            continue
        monic = sp.Poly(Rp.as_expr() / Rp.LC(), Rp.gens[0])
        discs.append((x0.tolist(), sp.discriminant(monic)))
        if len(discs) == 3:
            break
    print(f"== {cell['name']} {cell['edges']}")
    for (xa, da), (xb, db) in itertools.combinations(discs, 2):
        r = da / db
        print(f"   disc ratio at {xa} / {xb}: sign {'+' if r > 0 else '-'}, rational square: {is_rational_square(r)}")
