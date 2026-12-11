"""Random instances with short rational data, for exact degree computations."""
import json, sys
import numpy as np
import lp_check as L
from explore_families import search
rng = np.random.default_rng(int(sys.argv[1]))
out = []
for k in range(int(sys.argv[2])):
    n = rng.integers(6, 9)
    P = np.round(rng.normal(size=(n, 3)) * np.array([1, 1, 2.5]), 1)
    a = np.round(rng.uniform(0.3, 1.5, 2), 1)
    A = np.diag([-a[0], -a[1], 1.0])
    A[0, 1] = A[1, 0] = np.round(rng.uniform(-0.2, 0.2), 1)
    A[0, 2] = A[2, 0] = np.round(rng.uniform(-0.3, 0.3), 1)
    if (np.linalg.eigvalsh(A) > 0).sum() != 1:
        continue
    f = L.Quadratic(A, np.round(rng.normal(size=3) * 0.3, 1))
    try:
        r = search(list(map(tuple, P)), f, 250, rng, f'rat{sys.argv[1]}_{k}x')
    except Exception:
        continue
    r = [c for c in r if c['parallel_pairs'] == 0 and len(c['points']) >= 8]
    if r:
        print(f'rat{k}', [(c['kind'], c['edges'], len(c['points'])) for c in r], flush=True)
    out += r
json.dump(out, open(f'fam_rat{sys.argv[1]}.json', 'w'))
