"""Designed polytopes where three-contact cells with a strictly convex face are possible:
contact points must be pairwise timelike (Q(p_i - p_j) <= 0) for g = x1^2 + x2^2 - x3^2."""
import json, sys
import numpy as np
import lp_check as L
from explore_faces import search
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
g = L.Quadratic(np.diag([1., 1, -1]))
designs = {
  # bottom triangle (strictly convex face) with two vertices stacked above it
  'tower':      [(-2, -1.5, 0), (2, -1.5, 0), (0, 2, 0), (0.3, 0.2, 2), (-0.4, 0.1, 4.5)],
  'tower2':     [(-2, -1.5, 0), (2, -1.5, 0), (0, 2, 0), (1.2, 0.2, 1.5), (-0.6, 0.4, 4)],
  # two horizontal faces (bottom and top) and a vertex above
  'two-floors': [(-2, -1.5, 0), (2, -1.5, 0), (0, 2, 0), (-1.5, 1.2, 2.5), (1.5, 1.2, 2.5), (0, -1.8, 2.5), (0.2, 0, 5)],
  # face with a timelike edge above it
  'face+edge':  [(-2, -1.5, 0), (2, -1.5, 0), (0, 2, 0), (0.2, -0.3, 1.5), (-0.3, 0.4, 4.5), (1.0, 1.0, 2.0)],
  # three floors
  'stack':      [(-2, -1.5, 0), (2, -1.5, 0), (0, 2, 0), (-1.2, 1.5, 3), (2.0, 0.5, 3), (-0.5, -2, 3), (0, 0, 6.5)],
}
out = []
for name, V in designs.items():
    try:
        r = search(V, g, 800, rng, name + 'x')
    except Exception as e:
        print(name, 'error', e); continue
    print(name, sorted((c['family'], c['faces'], len(c['points'])) for c in r), flush=True)
    out += r
json.dump(out, open('faces_design.json', 'w'))
