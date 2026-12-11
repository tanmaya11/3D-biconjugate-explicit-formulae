"""Reproduce the tetrahedron table: random tetrahedra and quadratics with one
positive eigenvalue (a third of them stretched along the positive eigenvector),
classify the graph of convex edges, and record the cell types found by the LP.

Usage: python3 tetra_table.py SEED N_INSTANCES OUT.json
"""
import json
import sys
from collections import Counter, defaultdict
import itertools

import numpy as np
import lp_check as L


def graph_type(edges):
    e = len(edges)
    deg = Counter(v for ed in edges for v in ed)
    if e == 0: return 'none'
    if e == 1: return 'one edge'
    if e == 2: return 'two adjacent' if len(deg) == 3 else 'two disjoint'
    if e == 3:
        if len(deg) == 3: return 'triangle'
        return 'star' if max(deg.values()) == 3 else 'path'
    if e == 4: return '4-cycle' if all(d == 2 for d in deg.values()) else 'triangle + pendant'
    if e == 5: return 'all but one'
    return 'all six'


def cell_type(active, V):
    E = [l[1:] for l in active if l[0] == 'E']
    nV = sum(1 for l in active if l[0] == 'V')
    m = len(active)
    if m == 4: return 1 if not E else 8
    if len(E) == 1 and nV == 2: return 2
    if len(E) == 2 and nV == 0: return 3
    if len(E) == 2 and nV == 1:
        return 9 if len(set(E[0]) & set(E[1])) == 1 else 'E+E+V other'
    if len(E) == 3:
        deg = Counter(v for e in E for v in e)
        return 4 if max(deg.values()) == 3 else 10 if len(deg) == 4 else 'E+E+E other'
    return 'other ' + str(sorted(active))


def instance(rng):
    while True:
        lam = np.array([rng.uniform(0.3, 2), -rng.uniform(0.3, 2), -rng.uniform(0.3, 2)])
        U = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        A = U @ np.diag(lam) @ U.T / 2
        V = rng.normal(size=(4, 3))
        if rng.random() < 1 / 3:                       # stretch along the positive eigenvector
            u = U[:, 0]
            V = V + np.outer(V @ u, u) * rng.uniform(1, 3)
        if abs(np.linalg.det(np.column_stack([V[1] - V[0], V[2] - V[0], V[3] - V[0]]))) > 0.3:
            return [tuple(v) for v in V], L.Quadratic(A, rng.normal(size=3) * 0.3)


if __name__ == '__main__':
    rng = np.random.default_rng(int(sys.argv[1]))
    n = int(sys.argv[2])
    res = []
    for k in range(n):
        V, f = instance(rng)
        conv = [(i + 1, j + 1) for i, j in itertools.combinations(range(4), 2)
                if (np.subtract(V[j], V[i])) @ f.A @ (np.subtract(V[j], V[i])) > 0]
        g = graph_type(conv)
        poly = L.Polytope(V)
        env = L.Envelope(poly, f)
        types = Counter()
        for x in poly.sample(rng, 150):
            try:
                val, act = env.solve(x)
            except RuntimeError:
                continue
            types[str(cell_type(act, V))] += 1
        res.append({'graph': g, 'convex_edges': conv, 'types': dict(types)})
        if k % 10 == 0:
            print(k, g, dict(types), flush=True)
    json.dump(res, open(sys.argv[3], 'w'))
    print('done')
