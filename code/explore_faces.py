"""Search for cells with a strictly convex 2-face, for quadratics with two
positive eigenvalues (the convex envelope of g = -f, where f has signature
(+,-,-); the concave envelope of f is -g**).

Usage: python3 explore_faces.py SEED N_INSTANCES OUT.json
Polytopes are random hulls of 6-9 points with short rational coordinates,
and g = x^T A x + b^T x with A of signature (+,+,-), the negative direction
near x3, so that near-horizontal faces are strictly convex.
"""
import json
import sys
from collections import Counter

import numpy as np
import lp_check as L


def family(active):
    c = Counter(l[0] for l in active)
    return 'F' * c['F'] + 'E' * c['E'] + 'V' * c['V']


def search(V, f, n_pts, rng, name):
    poly = L.Polytope(V)
    env = L.Envelope(poly, f)
    found = {}
    for x in poly.sample(rng, n_pts):
        try:
            val, act = env.solve(x)
        except RuntimeError:
            continue
        if any(l[0] == 'F' for l in act):
            key = (family(act), tuple(sorted(act)))
            found.setdefault(key, []).append(list(map(float, x)))
    return [{'name': name, 'family': fam, 'faces': [list(a) for a in act],
             'V': [list(map(float, v)) for v in V], 'A': f.A.tolist(), 'b': f.b.tolist(),
             'c': f.c, 'points': xs} for (fam, act), xs in found.items()]


def instance(rng):
    n = rng.integers(6, 10)
    P = np.round(rng.normal(size=(n, 3)) * np.array([2, 2, 1]), 1)
    a = np.round(rng.uniform(0.3, 1.5, 2), 1)
    A = np.diag([a[0], a[1], -1.0])
    A[0, 1] = A[1, 0] = np.round(rng.uniform(-0.2, 0.2), 1)
    A[0, 2] = A[2, 0] = np.round(rng.uniform(-0.3, 0.3), 1)
    A[1, 2] = A[2, 1] = np.round(rng.uniform(-0.3, 0.3), 1)
    return list(map(tuple, P)), L.Quadratic(A, np.round(rng.normal(size=3) * 0.3, 1))


if __name__ == '__main__':
    rng = np.random.default_rng(int(sys.argv[1]))
    out, tally = [], Counter()
    for k in range(int(sys.argv[2])):
        V, f = instance(rng)
        if (np.linalg.eigvalsh(f.A) > 0).sum() != 2:
            continue
        try:
            r = search(V, f, 200, rng, f's{sys.argv[1]}_{k}x')
        except Exception:
            continue
        for c in r:
            tally[c['family']] += 1
        if r:
            print(f's{k}', sorted((c['family'], len(c['points'])) for c in r), flush=True)
        out += r
    print('tally of cells by family:', dict(tally))
    json.dump(out, open(sys.argv[3], 'w'))
