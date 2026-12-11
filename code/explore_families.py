"""Search for cells whose active faces are three edges in the configurations
'V + disjoint edge' and 'three disjoint edges', on random and designed
polytopes, using the exact LP of lp_check.py. Writes the cells found to a JSON
file for degree analysis (family_degree.py).
"""
import itertools
import json
import sys

import numpy as np
import lp_check as L


def classify(active, V):
    """Configuration of a set of three edges (labels ('E', i, j))."""
    E = [tuple(l[1:]) for l in active]
    verts = [v for e in E for v in e]
    nv = len(set(verts))
    d = [np.array(V[j - 1]) - np.array(V[i - 1]) for i, j in E]
    par = [(a, b) for a, b in itertools.combinations(range(3), 2)
           if np.linalg.norm(np.cross(d[a], d[b])) < 1e-9 * np.linalg.norm(d[a]) * np.linalg.norm(d[b])]
    if nv == 3:
        kind = 'triangle'
    elif nv == 4:
        kind = 'star' if max(verts.count(v) for v in verts) == 3 else 'path'
    elif nv == 5:
        kind = 'V+edge'
    else:
        kind = 'disjoint'
    return kind, len(par)


def search(V, f, n_pts, rng, name):
    poly = L.Polytope(V)
    env = L.Envelope(poly, f)
    found = {}
    for x in poly.sample(rng, n_pts):
        try:
            val, act = env.solve(x)
        except RuntimeError:
            continue
        if len(act) == 3 and all(l[0] == 'E' for l in act):
            kind, npar = classify(act, V)
            if kind in ('V+edge', 'disjoint'):
                key = (kind, npar, tuple(sorted(act)))
                found.setdefault(key, []).append(list(map(float, x)))
    out = []
    for (kind, npar, act), xs in found.items():
        out.append({'name': name, 'kind': kind, 'parallel_pairs': npar,
                    'edges': [list(a[1:]) for a in act], 'V': [list(map(float, v)) for v in V],
                    'A': f.A.tolist(), 'b': f.b.tolist(), 'c': f.c, 'points': xs})
    return out


def designed():
    f = L.Quadratic(np.diag([-1., -1, 1]))          # x3^2 - x1^2 - x2^2
    th = np.deg2rad([90, 210, 330])
    bot = [(round(np.cos(t), 3), round(np.sin(t), 3), 0) for t in th]
    prism = bot + [(a, b, 3) for a, b, _ in bot]
    tw = np.deg2rad(40)
    anti = bot + [(round(np.cos(t + tw), 3), round(np.sin(t + tw), 3), 3) for t in th]
    # V + disjoint edge: apex A low, B and C high (the V), and a separate steep edge D-E
    vedge = [(0, 0, 0), (-0.6, 0.2, 3), (0.6, 0.3, 3), (1.5, -1.2, 0.4), (1.7, -1.0, 3.3), (-0.8, -1.5, 1.0)]
    return [('prism', prism, f), ('twisted prism', anti, f), ('V+edge design', vedge, f)]


def random_instance(rng):
    n = rng.integers(6, 10)
    P = rng.normal(size=(n, 3)) * np.array([1, 1, 2.5])
    P = np.round(P, 2)
    # one positive eigenvalue along a random direction near x3
    u = rng.normal(size=3) * np.array([0.3, 0.3, 1]); u /= np.linalg.norm(u)
    B = np.linalg.qr(np.column_stack([u, rng.normal(size=3), rng.normal(size=3)]))[0]
    lam = np.array([1.0, -rng.uniform(0.3, 2), -rng.uniform(0.3, 2)])
    A = B @ np.diag(lam) @ B.T / 2
    return list(map(tuple, P)), L.Quadratic(A, rng.normal(size=3) * 0.3)


if __name__ == '__main__':
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    n_random = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    results = []
    for name, V, f in designed():
        r = search(V, f, 600, rng, name)
        print(name, [(c['kind'], c['parallel_pairs'], c['edges'], len(c['points'])) for c in r], flush=True)
        results += r
    for k in range(n_random):
        V, f = random_instance(rng)
        try:
            r = search(V, f, 250, rng, f'random{k}')
        except Exception as e:      # degenerate hull etc.
            continue
        if r:
            print(f'random{k}', [(c['kind'], c['parallel_pairs'], c['edges'], len(c['points'])) for c in r], flush=True)
        results += r
    json.dump(results, open(sys.argv[3] if len(sys.argv) > 3 else 'families.json', 'w'))
    print('done', len(results))
