"""Algebraic degree of f** on cells with two strictly convex faces (F+F).

By the reduction of the catalog (Remark on two faces), with P on the line where
the two planes meet, e its direction, and x - P = a B1 + c2 B2 + c e,
  Y1(t) = a B1 + t e,  Y2(t) = c2 B2 + (c - t) e,  q_k = 1/2 Y_k^T Q Y_k,
  f**(x) = f(P) + grad f(P).(x - P) + min_t (sqrt q1(t) + sqrt q2(t))^2 .
Stationarity q1'/sqrt(q1) + q2'/sqrt(q2) = 0, squared: q1'^2 q2 - q2'^2 q1 = 0,
a polynomial of degree <= 4 in t. We factor it exactly at rational points x
of each cell and report the degree of the factor that has the true t.
Also checks the reduction against the LP envelope.
"""
import json
import sys

import numpy as np
import sympy as sp
from scipy.optimize import minimize_scalar
import lp_check as L

R = lambda v: sp.Rational(str(round(float(v), 6)))


def setup(cell):
    V = [np.array(v, float) for v in cell['V']]
    Fs = [[i - 1 for i in fc[1:]] for fc in cell['faces']]
    planes = []
    for idx in Fs:
        p0, p1, p2 = V[idx[0]], V[idx[1]], V[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        planes.append((n, n @ p0, p1 - p0, p2 - p0))
    (n1, c1, u1, v1), (n2, c2, u2, v2) = planes
    e = np.cross(n1, n2)
    if np.linalg.norm(e) < 1e-9:
        return None
    P = np.linalg.lstsq(np.vstack([n1, n2, e]), np.array([c1, c2, 0.0]), rcond=None)[0]
    B1 = np.cross(n1, e)          # in plane 1, not along e
    B2 = np.cross(n2, e)
    return P, e, B1, B2


def reduction(f, P, e, B1, B2):
    Q = 2 * f.A
    g = 2 * f.A @ P + f.b
    M = np.column_stack([B1, B2, e])

    def parts(x):
        a, c2, c = np.linalg.solve(M, np.asarray(x, float) - P)
        return a, c2, c

    def F(x):
        a, c2, c = parts(x)
        h = lambda t: (np.sqrt(max(0.5 * (a * B1 + t * e) @ Q @ (a * B1 + t * e), 0))
                       + np.sqrt(max(0.5 * (c2 * B2 + (c - t) * e) @ Q @ (c2 * B2 + (c - t) * e), 0)))
        r = minimize_scalar(h, bracket=(-1.0, 1.0), tol=1e-14)
        return f(P) + g @ (np.asarray(x) - P) + r.fun ** 2, r.x
    return F, parts


def degree_at(f, P, e, B1, B2, x, t_true):
    Q = sp.Matrix(3, 3, [R(2 * v) for v in f.A.flatten()])
    P_, e_, B1_, B2_ = [sp.Matrix([R(v) for v in w]) for w in (P, e, B1, B2)]
    M = sp.Matrix.hstack(B1_, B2_, e_)
    a, c2, c = list(M.inv() * (sp.Matrix([R(v) for v in x]) - P_))
    t = sp.symbols('t')
    Y1, Y2 = a * B1_ + t * e_, c2 * B2_ + (c - t) * e_
    q1, q2 = sp.expand((Y1.T * Q * Y1)[0] / 2), sp.expand((Y2.T * Q * Y2)[0] / 2)
    Ppoly = sp.expand(sp.diff(q1, t) ** 2 * q2 - sp.diff(q2, t) ** 2 * q1)
    best = None
    for fac, _ in sp.factor_list(sp.Poly(Ppoly, t))[1]:
        p = sp.Poly(fac, t)
        if p.degree() < 1:
            continue
        roots = np.roots([float(cf) for cf in p.all_coeffs()])
        d = min(abs(roots - t_true))
        if best is None or d < best[0]:
            best = (d, p.degree())
    return sp.Poly(Ppoly, t).degree(), best[1], best[0]


if __name__ == '__main__':
    cells = [c for fn in sys.argv[1:] for c in json.load(open(fn)) if c['family'] == 'FF']
    rng = np.random.default_rng(0)
    print(f"{'instance':12s} {'faces':28s} {'LP pts':>6s} {'|red-LP|':>9s} {'deg P':>5s} {'deg k':>5s}")
    seen = 0
    for cell in cells:
        if len(cell['points']) < 6:
            continue
        s = setup(cell)
        if s is None:
            continue
        f = L.Quadratic(cell['A'], cell['b'], cell['c'])
        F, parts = reduction(f, *s)
        cl = frozenset(tuple(fc) for fc in cell['faces'])
        case = ('FF', '', cell['V'], f, 1, [(cl, lambda x: F(x)[0])])
        (_, n, err, _), = L.run_case(case, 6, rng)
        x = np.round(np.array(cell['points'][0]), 3)
        _, ttrue = F(x)
        dP, k, dist = degree_at(f, *s, x, ttrue)
        print(f"{cell['name']:12s} {str(cell['faces']):28s} {n:6d} {err:9.1e} {dP:5d} {k:5d}   (root match {dist:.0e})", flush=True)
        seen += 1
        if seen >= 12:
            break
