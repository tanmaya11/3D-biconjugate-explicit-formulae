"""Check the reductions for the three-edge families against the LP envelope.

* Lemma 3 (parallel edges, with or without vertices): closed form.
* V + edge, and two parallel edges + one edge: one-variable convex problem.
* Three skew disjoint edges: two-variable convex problem.

By fact (*) of the catalog, f** on a cell is the minimum, over decompositions
of x into points of the affine hulls of the active faces with positive weights,
of sum lambda_k f(y_k). Each reduction below parametrizes these decompositions.
"""
import json

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize, minimize_scalar
import lp_check as L


def edge_data(f, P, d):
    P, d = np.asarray(P, float), np.asarray(d, float)
    al = d @ f.A @ d
    be = 2 * P @ f.A @ d + f.b @ d
    return P, d, al, be


def parallel_lemma(f, starts, e, verts):
    """f** = sum lam_k mu_k + sum nu_j f(W_j) + a (T - sum lam_k tbar_k)^2 / Lambda."""
    e = np.asarray(e, float)
    a = e @ f.A @ e
    S = [np.asarray(p, float) for p in starts]
    W = [np.asarray(w, float) for w in verts]
    tbar = [-(2 * p @ f.A @ e + f.b @ e) / (2 * a) for p in S]
    mu = [f(p + t * e) for p, t in zip(S, tbar)]
    M = np.vstack([np.r_[np.ones(len(S) + len(W)), 0],
                   np.column_stack([*S, *W, e])])
    assert M.shape == (4, 4)

    def F(x):
        sol = np.linalg.solve(M, np.r_[1, x])
        lam, nu, T = sol[:len(S)], sol[len(S):len(S) + len(W)], sol[-1]
        return (lam @ mu + sum(n * f(w) for n, w in zip(nu, W))
                + a * (T - lam @ tbar) ** 2 / lam.sum())
    return F


def decomposition_min(f, vertices, edges, nvar):
    """min over decompositions x = sum nu_j W_j + sum (lam_k P_k + w_k d_k)."""
    W = [np.asarray(w, float) for w in vertices]
    E = [edge_data(f, P, d) for P, d in edges]
    cols = [np.r_[1, w] for w in W] + [c for P, d, _, _ in E for c in (np.r_[1, P], np.r_[0, d])]
    M = np.column_stack(cols)                       # 4 x (m + 2r)
    N = null_space(M)
    assert N.shape[1] == nvar

    def F(x):
        u0 = np.linalg.lstsq(M, np.r_[1, x], rcond=None)[0]

        def val(t):
            u = u0 + N @ np.atleast_1d(t)
            nu, rest = u[:len(W)], u[len(W):]
            if (nu < 0).any():
                return 1e9
            v = sum(n * f(w) for n, w in zip(nu, W))
            for k, (P, d, al, be) in enumerate(E):
                lam, w = rest[2 * k], rest[2 * k + 1]
                if lam <= 1e-12:
                    return 1e9
                v += lam * f(P) + be * w + al * w * w / lam
            return v
        best = None
        for t0 in np.random.default_rng(0).normal(size=(12, nvar)) * 0.5:
            r = minimize(val, t0, method='Nelder-Mead',
                         options={'xatol': 1e-13, 'fatol': 1e-15, 'maxiter': 20000})
            if best is None or r.fun < best:
                best = r.fun
        return best
    return F


def check(name, V, f, cl, F, n=15, seed=3):
    case = (name, '', V, f, 1, [(cl, F)])
    (_, k, err, _), = L.run_case(case, n, np.random.default_rng(seed))
    print(f"{name:44s} points {k:3d}   max |reduction - LP| = {err:.1e}", flush=True)


if __name__ == '__main__':
    ff = L.Quadratic(np.diag([-1., -1, 1]))
    th = np.deg2rad([90, 210, 330])
    bot = [(round(np.cos(t), 3), round(np.sin(t), 3), 0) for t in th]
    prism = bot + [(a, b, 3) for a, b, _ in bot]
    up = (0, 0, 3)
    check("Lemma 3: prism, three parallel edges", prism, ff, L.cell('E14', 'E25', 'E36'),
          parallel_lemma(ff, bot, up, []))
    oc = L.octa
    e = np.array(oc[3]) - np.array(oc[0])
    check("Lemma 3: Section 5 octahedron, V5 cell", oc, L.X1X2, L.cell('E14', 'E23', 'V5'),
          parallel_lemma(L.X1X2, [oc[0], oc[2]], e, [oc[4]]))
    check("Lemma 3: Section 5 octahedron, V6 cell", oc, L.X1X2, L.cell('E14', 'E23', 'V6'),
          parallel_lemma(L.X1X2, [oc[0], oc[2]], e, [oc[5]]))

    two_par = bot + [(bot[0][0], bot[0][1], 3), (bot[1][0], bot[1][1], 3), (bot[2][0] + 0.5, bot[2][1] + 0.3, 3)]
    P = [np.array(v, float) for v in two_par]
    check("two parallel + one (1-variable problem)", two_par, ff, L.cell('E14', 'E25', 'E36'),
          decomposition_min(ff, [], [(P[0], P[3] - P[0]), (P[1], P[4] - P[1]), (P[2], P[5] - P[2])], 2))
    tw = np.deg2rad(40)
    anti = bot + [(round(np.cos(t + tw), 3), round(np.sin(t + tw), 3), 3) for t in th]
    P = [np.array(v, float) for v in anti]
    check("three skew edges, twisted prism (2-variable)", anti, ff, L.cell('E14', 'E25', 'E36'),
          decomposition_min(ff, [], [(P[0], P[3] - P[0]), (P[1], P[4] - P[1]), (P[2], P[5] - P[2])], 2))
    vedge = [(0, 0, 0), (-0.6, 0.2, 3), (0.6, 0.3, 3), (1.5, -1.2, 0.4), (1.7, -1.0, 3.3), (-0.8, -1.5, 1.0)]
    P = [np.array(v, float) for v in vedge]
    check("V + disjoint edge (design)", vedge, ff, L.cell('E12', 'E13', 'E45'),
          decomposition_min(ff, [], [(P[0], P[1] - P[0]), (P[0], P[2] - P[0]), (P[3], P[4] - P[3])], 2))
    Bv = np.array((-0.6, 0.2, 3.))
    vpar = [(0, 0, 0), (-0.6, 0.2, 3), (0.6, 0.3, 3), (1.5, -1.2, 0.4), tuple(np.round(np.array((1.5, -1.2, 0.4)) + Bv, 3)), (-0.8, -1.5, 1.0)]
    P = [np.array(v, float) for v in vpar]
    check("V + edge parallel to an arm", vpar, ff, L.cell('E12', 'E13', 'E45'),
          decomposition_min(ff, [], [(P[0], P[1] - P[0]), (P[0], P[2] - P[0]), (P[3], P[4] - P[3])], 2))
