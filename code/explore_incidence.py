"""Three pairwise disjoint edges whose LINES meet at points that are not vertices.
Prediction (projectively, parallel = meeting at infinity), by the number of
meeting pairs of lines: 0 -> degree 12 (Theorem), 1 -> quartic normal form with
virtual apex, 2 -> rational (path with virtual vertices), 3 concurrent ->
rational (Lemma 1 with P the common point).
Designs: lateral edges of a truncated triangular 'prism' between z=0 and z=3,
f = x3^2 - x1^2 - x2^2."""
import json
import numpy as np
import lp_check as L
from explore_families import search
import family_degree as FD
from fractions import Fraction as Fr

f = L.Quadratic(np.diag([-1., -1, 1]))
B = [np.array(v, float) for v in [(2, 0, 0), (-1, 2, 0), (-1, -2, 0)]]
def on_line(P, Y, z):            # point of the line through P and Y at height z
    t = (z - P[2]) / (Y[2] - P[2]); return P + t * (Y - P)
Y = np.array([0.0, 0.0, -6.0])   # common apex below the base (outside the polytope)
designs = {}
# (3 pairs, concurrent): frustum of a pyramid with apex Y
designs['concurrent'] = B + [on_line(b, Y, 3) for b in B]
# (1 pair): lines 1 and 2 meet at Y, line 3 skew (top vertex shifted sideways)
designs['one pair'] = B + [on_line(B[0], Y, 3), on_line(B[1], Y, 3), on_line(B[2], Y, 3) + np.array([0.4, 0.3, 0])]
# (2 pairs): lines 1, 2 meet at Y; lines 2, 3 meet at Y2, a different point of line 2
Y2 = 2 * B[1] - Y               # on line 2, at height 6 (above the top)
designs['two pairs'] = B + [on_line(B[0], Y, 3), on_line(B[1], Y, 3), on_line(B[2], Y2, 3)]
rng = np.random.default_rng(3)
out = []
for name, V in designs.items():
    V = [tuple(np.round(v, 6)) for v in V]
    r = search(V, f, 500, rng, name + ' x')
    r = [c for c in r if c['edges'] == [[1, 4], [2, 5], [3, 6]]]
    print(name, [(c['kind'], c['edges'], len(c['points'])) for c in r], flush=True)
    out += r
json.dump(out, open('fam_incidence.json', 'w'))
