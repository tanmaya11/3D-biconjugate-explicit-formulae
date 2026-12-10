"""Generate the TikZ figures (figs/fig01.tex ... fig12.tex) of the polytopes
in the cell-formula catalog.

Usage:  python3 gen_figs.py      (needs numpy and scipy)

Each figure is the convex hull of the listed vertices, drawn in orthographic
projection. The view angle is chosen automatically to keep the vertices and
edges apart. Back edges are dashed, active edges are green, active vertices are
orange and strictly convex faces are shaded.
"""
import numpy as np
from fractions import Fraction as F
from scipy.spatial import ConvexHull
import itertools, math, sys

def fmt(v):
    f = F(v).limit_denominator(100)
    if f.denominator == 1:
        return str(f.numerator)
    s = '-' if f < 0 else ''
    return f"{s}\\tfrac{{{abs(f.numerator)}}}{{{f.denominator}}}"

def proj(V, az, el):
    a, e = math.radians(az), math.radians(el)
    view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    ex = np.array([-math.sin(a), math.cos(a), 0.0])
    ey = np.cross(view, ex)
    return np.array([[v @ ex, v @ ey] for v in V])

def segdist(p, a, b):
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - (a + t * (b - a)))

def best_view(V, edges, shaded):
    best = None
    for az in range(0, 360, 5):
        for el in range(10, 41, 5):
            P = proj(V, az, el)
            span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
            P = P / span
            aspect = min(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
            dmin = min(np.linalg.norm(P[i] - P[j]) for i in range(len(V)) for j in range(i))
            emin = min([segdist(P[k], P[i], P[j]) for (i, j) in edges for k in range(len(V)) if k not in (i, j)] or [1])
            score = min(dmin, 2 * emin) + 0.3 * aspect
            a_, e_ = math.radians(az), math.radians(el)
            vw = np.array([math.cos(e_) * math.cos(a_), math.cos(e_) * math.sin(a_), math.sin(e_)])
            for fc in shaded:
                i, j, k = [x - 1 for x in fc[:3]]
                nrm = np.cross(V[j] - V[i], V[k] - V[i]); nrm /= np.linalg.norm(nrm)
                score += 0.15 * min(abs(nrm @ vw), 0.5)
            if best is None or score > best[0]:
                best = (score, az, el)
    return best[1], best[2]

def fig(name, V, green=(), orange=(), shaded=(), extra=None, az=None, el=None, scale=0.9, label_pos=None):
    V = np.array(V, float)
    n = len(V)
    hull = ConvexHull(V)
    # group facets by plane
    planes = []
    for eq in hull.equations:
        if not any(np.allclose(eq, p, atol=1e-7) for p in planes):
            planes.append(eq)
    face_verts = []
    for p in planes:
        idx = [i for i in range(n) if abs(p[:3] @ V[i] + p[3]) < 1e-7]
        face_verts.append((p, idx))
    # true edges: pairs on >=2 facet planes
    cnt = {}
    for p, idx in face_verts:
        for i, j in itertools.combinations(idx, 2):
            cnt[(i, j)] = cnt.get((i, j), 0) + 1
    E = [k for k, c in cnt.items() if c >= 2]
    if az is None:
        az, el = best_view(V, E, shaded)
    print(name, az, el)
    a, e = math.radians(az), math.radians(el)
    view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    ex = np.array([-math.sin(a), math.cos(a), 0.0])
    ey = np.cross(view, ex)
    P = np.array([[v @ ex, v @ ey] for v in V])
    P = P - P.mean(axis=0)
    span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
    P = P * (5.2 * scale / span)
    edges = {}
    for p, idx in face_verts:
        for i, j in itertools.combinations(idx, 2):
            edges.setdefault((i, j), []).append(p[:3] @ view > 1e-9)
    # an edge of the polytope lies in >=2 facet planes and is not a diagonal of a face
    real = {}
    for (i, j), vis in edges.items():
        if len(vis) < 2:
            continue
        # reject if some other vertex lies strictly inside segment's line between i,j on the same faces
        real[(i, j)] = any(vis)
    out = [f"% {name}", "\\begin{tikzpicture}[line cap=round,line join=round]"]
    for k in shaded:
        k = [x - 1 for x in k]
        # order polygon by angle around centroid in projection
        c = P[k].mean(axis=0)
        k.sort(key=lambda i: math.atan2(P[i][1] - c[1], P[i][0] - c[0]))
        pts = " -- ".join(f"({P[i][0]:.3f},{P[i][1]:.3f})" for i in k)
        out.append(f"\\fill[facefill] {pts} -- cycle;")
    gset = {tuple(sorted((a - 1, b - 1))) for a, b in green}
    for (i, j), vis in sorted(real.items()):
        st = "edge" if vis else "hidden"
        out.append(f"\\draw[{st}] ({P[i][0]:.3f},{P[i][1]:.3f}) -- ({P[j][0]:.3f},{P[j][1]:.3f});")
    for (i, j) in sorted(gset):
        out.append(f"\\draw[active] ({P[i][0]:.3f},{P[i][1]:.3f}) -- ({P[j][0]:.3f},{P[j][1]:.3f});")
    c = P.mean(axis=0)
    for i in range(n):
        st = "overt" if (i + 1) in orange else "vert"
        out.append(f"\\fill[{st}] ({P[i][0]:.3f},{P[i][1]:.3f}) circle ({'2.2pt' if st=='overt' else '1.4pt'});")
        d = P[i] - c
        ang = math.degrees(math.atan2(d[1], d[0]))
        if label_pos and (i + 1) in label_pos:
            ang = label_pos[i + 1]
        lab = f"$V_{{{i+1}}}\\,({', '.join(fmt(x) for x in V[i])})$"
        out.append(f"\\node[vlabel,anchor={(ang+180)%360:.0f}] at ({P[i][0]:.3f},{P[i][1]:.3f}) {{{lab}}};")
    if extra:
        pt, text, ang = extra
        q = np.array(pt)
        x, y = q @ ex, q @ ey
        x0 = np.array([[v @ ex, v @ ey] for v in V]).mean(axis=0)
        x, y = (np.array([x, y]) - x0) * (5.2 * scale / span)
        out.append(f"\\fill[cpoint] ({x:.3f},{y:.3f}) circle (2.2pt);")
        out.append(f"\\node[vlabel,anchor={(ang+180)%360:.0f}] at ({x:.3f},{y:.3f}) {{{text}}};")
    out.append("\\end{tikzpicture}")
    with open(f"figs/{name}.tex", "w") as fh:
        fh.write("\n".join(out) + "\n")

import os
os.makedirs("figs", exist_ok=True)
tetE = [(2, -1, 0), (-1, 2, 1), (0, -1, 2), (1, 1, -2)]
tetA = [(0, 0, 0), (3, 1, 0), (1, 3, 1), (2, 2, 3)]
tetC = [(-1, 0, 0), (3, 2, 1), (0, 3, -1), (1, 1, 3)]
octa = [(1, 1, 0), (3, 1, 0), (2, 0, .5), (2, 2, -.5), (2, 1, 1.5), (2, 1, -1.5)]
p7 = [(-3, -1, -1), (3, 2, 1), (0, -1, 2), (3, -2, -2), (-1, 0, -2), (-1, 3, -1), (3, 0, -1)]
p8 = [(-2, 0, -1), (0, 1, 2), (2, 0, -3), (-2, 2, 1), (2, 0, 0), (-2, -3, -2), (1, 1, -2), (-1, 1, -1)]
tetF = [(0, 0, 0), (3, 0, 1), (0, 3, 1), (1, 1, 3)]
p5 = [(-1, -1, 0), (2, -1, 0), (-1, 2, 0), (-1, 0, 1), (1, 0, 2)]

fig("fig01", tetE)
fig("fig02", tetA, green=[(1, 4)], orange=[2, 3])
fig("fig03", tetC, green=[(1, 3), (2, 4)])
fig("fig04", tetA, green=[(1, 2), (1, 3), (1, 4)], orange=[1])
fig("fig05", octa, green=[(1, 4), (2, 3)], orange=[5, 6])
fig("fig06", octa, green=[(2, 6), (3, 5)], orange=[4])
fig("fig07", p7, green=[(1, 6), (2, 3)], orange=[4], label_pos={4: 0}, scale=1.05)
s = math.sqrt(6) / 3
cp = tuple(np.array(p8[0]) + s * (np.array(p8[3]) - np.array(p8[0])))
fig("fig08", p8, green=[(1, 4)], orange=[3, 7, 8], scale=1.05,
    extra=(cp, "contact point, $\\tau=\\sqrt6/3$", 180), label_pos={8: 30, 1: 200})
fig("fig09", tetC, green=[(1, 2), (2, 4)], orange=[3])
fig("fig10", tetC, green=[(1, 4), (1, 2), (2, 3)])
fig("fig11", tetF, shaded=[(1, 2, 3)], orange=[4])
fig("fig12", p5, shaded=[(1, 2, 3), (3, 4, 5)], green=[(4, 5)])
print("ok")
