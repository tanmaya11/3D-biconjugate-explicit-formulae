"""Designed examples of the parallel subcases of the two families."""
import json, sys
import numpy as np
import lp_check as L
from explore_families import search
rng = np.random.default_rng(5)
f = L.Quadratic(np.diag([-1., -1, 1]))
th = np.deg2rad([90, 210, 330])
bot = [(round(np.cos(t), 3), round(np.sin(t), 3), 0) for t in th]
two_par = bot + [(bot[0][0], bot[0][1], 3), (bot[1][0], bot[1][1], 3), (bot[2][0] + 0.5, bot[2][1] + 0.3, 3)]
A, B = np.array((0, 0, 0.)), np.array((-0.6, 0.2, 3))
D = np.array((1.5, -1.2, 0.4))
v_par = [(0, 0, 0), (-0.6, 0.2, 3), (0.6, 0.3, 3), tuple(D), tuple(np.round(D + (B - A), 3)), (-0.8, -1.5, 1.0)]
res = []
for name, V in [('two parallel + one', two_par), ('V + edge parallel to arm', v_par)]:
    r = search(V, f, 600, rng, name)
    print(name, [(c['kind'], c['parallel_pairs'], c['edges'], len(c['points'])) for c in r], flush=True)
    res += r
json.dump(res, open('fam_par.json', 'w'))
