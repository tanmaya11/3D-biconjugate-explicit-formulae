"""Algebraic degree of f** on a cell with three active edges.

Unknown: the dual point s. Equations (Theorem 3 of the companion paper):
  g_1(s) = g_2(s) = g_3(s)                      (the three conjugate pieces tie)
  det[(1,m_1(s)) (1,m_2(s)) (1,m_3(s)) (1,x)] = 0   (x lies in the plane of the
                                                    three contact points)
with g_k(s) = (d_k.s - beta_k)^2/(4 alpha_k) + V_k.s - f(V_k) and
m_k(s) = V_k + (d_k.s - beta_k)/(2 alpha_k) d_k.  At a rational point x of the
cell we eliminate s with a lex Groebner basis, factor the eliminant of a
generic linear form z of s, and keep the factor that vanishes at the true s
(the LP dual). Its degree is the degree k of Theorem 3 (over Q, and over
Q(sqrt(alpha_k)) to allow the square roots that rational cells may contain).
"""
import json
import sys
import time

import numpy as np
import sympy as sp
from scipy.optimize import linprog
import lp_check as L

R = lambda v: sp.Rational(str(round(float(v), 6)))


def dual_point(env, x):
    val, act = env.solve(x)
    P = np.array(env.pts)
    r = linprog(env.vals, A_eq=np.vstack([np.ones(len(P)), P.T]), b_eq=np.concatenate([[1], x]),
                bounds=(0, None), method='highs-ds', options=L.HIGHS_OPTS)
    return val, act, r.eqlin.marginals[1:]


def degree(cell, x, s_true):
    A = sp.Matrix(3, 3, [R(a) for row in cell['A'] for a in row])
    b = sp.Matrix([R(v) for v in cell['b']])
    c = R(cell['c'])
    Vs = [sp.Matrix([R(t) for t in v]) for v in cell['V']]
    f = lambda y: (y.T * A * y)[0] + (b.T * y)[0] + c
    s1, s2, s3, z = sp.symbols('s1 s2 s3 z')
    s = sp.Matrix([s1, s2, s3])
    g, m, alphas = [], [], []
    for i, j in cell['edges']:
        P, d = Vs[i - 1], Vs[j - 1] - Vs[i - 1]
        al = (d.T * A * d)[0]
        be = 2 * (P.T * A * d)[0] + (b.T * d)[0]
        tau = ((d.T * s)[0] - be) / (2 * al)
        g.append(((d.T * s)[0] - be) ** 2 / (4 * al) + (P.T * s)[0] - f(P))
        m.append(P + tau * d)
        alphas.append(al)
    xr = sp.Matrix([R(t) for t in x])
    H = sp.Matrix(4, 4, lambda r, k: 1 if r == 0 else ([*m, xr][k][r - 1])).det()
    lin = s1 + 2 * s2 + 5 * s3
    eqs = [sp.expand(sp.together(e) * 1) for e in (g[0] - g[1], g[1] - g[2], H)]
    eqs = [sp.numer(sp.together(e)) for e in eqs] + [z - lin]
    # polish the LP dual point by Newton's method on the three equations
    from scipy.optimize import fsolve
    Fn = sp.lambdify([(s1, s2, s3)], eqs[:3], 'numpy')
    Jn = sp.lambdify([(s1, s2, s3)], sp.Matrix(eqs[:3]).jacobian([s1, s2, s3]), 'numpy')
    s_true = fsolve(lambda v: np.array(Fn(v), float), np.array(s_true, float),
                    fprime=lambda v: np.array(Jn(v), float), xtol=1e-14)
    t0 = time.time()
    G = sp.groebner(eqs, s1, s2, s3, z, order='lex')
    elim = [p for p in G.exprs if p.free_symbols <= {z}][0]
    zt = float(s_true[0] + 2 * s_true[1] + 5 * s_true[2])
    best, dists = None, []
    for fac, _ in sp.factor_list(elim)[1]:
        p = sp.Poly(fac, z)
        if p.degree() < 1:
            continue
        roots = np.roots([float(cf) for cf in p.all_coeffs()])
        v = min(abs(roots - zt)) / max(1.0, abs(zt))
        dists.append(v)
        if best is None or v < best[0]:
            best = (v, p)
    p = best[1]
    ext = [sp.sqrt(a) for a in set(alphas) if not sp.sqrt(a).is_rational]
    dq = p.degree()
    if ext:
        parts = sp.factor_list(p.as_expr(), z, extension=ext)[1]
        dext = None
        for fac, _ in parts:
            fp = sp.Poly(fac, z, domain=sp.QQ.algebraic_field(*ext))
            fp_c = sp.Poly(fac, z)
            rts = [complex(r) for r in sp.Poly(fp_c.as_expr(), z).nroots(n=30, maxsteps=200)] if fp_c.degree() > 0 else []
            val = min(abs(np.array(rts) - zt)) if rts else 1e9
            if dext is None or val < dext[0]:
                dext = (val, fp.degree())
        dext = dext[1]
    else:
        dext = dq
    return elim.as_poly(z).degree(), dq, dext, best[0], time.time() - t0, sorted(dists)[1] if len(dists) > 1 else float('nan')


def degree_tau(cell, x, s_true):
    """Same degree, eliminating with resultants in the contact positions tau_k.

    With independent edge directions, s is affine in tau (d_k.s = beta_k + 2 alpha_k tau_k),
    g_k = alpha_k tau_k^2 + V_k.s(tau) - f(V_k), the tie g_1 = g_2 is linear in tau_3,
    and the plane condition is trilinear in tau.
    """
    A = sp.Matrix(3, 3, [R(a) for row in cell['A'] for a in row])
    b = sp.Matrix([R(v) for v in cell['b']])
    c = R(cell['c'])
    Vs = [sp.Matrix([R(t) for t in v]) for v in cell['V']]
    f = lambda y: (y.T * A * y)[0] + (b.T * y)[0] + c
    t1, t2, t3, z = sp.symbols('t1 t2 t3 z')
    T = [t1, t2, t3]
    P, D, al, be = [], [], [], []
    for i, j in cell['edges']:
        p, d = Vs[i - 1], Vs[j - 1] - Vs[i - 1]
        P.append(p); D.append(d)
        al.append((d.T * A * d)[0]); be.append(2 * (p.T * A * d)[0] + (b.T * d)[0])
    Dm = sp.Matrix.hstack(*D).T                       # rows d_k
    s = Dm.inv() * sp.Matrix([be[k] + 2 * al[k] * T[k] for k in range(3)])
    g = [al[k] * T[k] ** 2 + (P[k].T * s)[0] - f(P[k]) for k in range(3)]
    xr = sp.Matrix([R(v) for v in x])
    Y = [P[k] + T[k] * D[k] for k in range(3)]
    H = sp.Matrix(4, 4, lambda r, k: 1 if r == 0 else ([*Y, xr][k][r - 1])).det()
    E1, E2 = sp.expand(g[0] - g[1]), sp.expand(g[1] - g[2])
    tau_true = [float(((D[k].T * sp.Matrix(s_true))[0] - be[k]) / (2 * al[k])) for k in range(3)]
    t0 = time.time()
    # eliminate t3 (E1 is linear in t3), then t2, keep a polynomial in t1
    if t3 in E1.free_symbols:
        r1 = sp.resultant(E1, E2, t3)
        r2 = sp.resultant(E1, sp.expand(H), t3)
        r = sp.resultant(sp.Poly(r1, t2), sp.Poly(r2, t2)).as_expr()
    else:                                   # edges 1, 2 share a vertex: E1 = a1 t1^2 - a2 t2^2
        r1 = sp.resultant(E2, sp.expand(H), t3)
        r = sp.resultant(sp.Poly(r1, t2), sp.Poly(E1, t2)).as_expr()
    best, dists = None, []
    for fac, _ in sp.factor_list(sp.Poly(r, t1))[1]:
        p = sp.Poly(fac, t1)
        if p.degree() < 1:
            continue
        roots = np.roots([float(cf) for cf in p.all_coeffs()])
        v = min(abs(roots - tau_true[0]))
        dists.append(v)
        if best is None or v < best[0]:
            best = (v, p)
    p = best[1]
    ext = [sp.sqrt(a) for a in set(al) if not sp.sqrt(a).is_rational]
    dext = p.degree()
    if ext and p.degree() > 1 and '--noext' not in sys.argv:
        dext = None
        for fac, _ in sp.factor_list(p.as_expr(), t1, extension=ext)[1]:
            rts = [complex(rr) for rr in sp.Poly(fac, t1).nroots(n=30, maxsteps=200)]
            v = min(abs(np.array(rts) - tau_true[0]))
            if dext is None or v < dext[0]:
                dext = (v, sp.Poly(fac, t1).degree())
        dext = dext[1]
    return (sp.Poly(r, t1).degree(), p.degree(), dext, best[0], time.time() - t0,
            sorted(dists)[1] if len(dists) > 1 else float('nan'))


if __name__ == '__main__':
    files = [a for a in sys.argv[1:] if not a.startswith('--')] or ['fam_par.json', 'fam1.json']
    cells = [c for fn in files for c in json.load(open(fn))]
    seen = set()
    print(f"{'example':26s} {'kind':9s} par {'edges':22s} {'elim':>4s} {'k/Q':>4s} {'k/Q(sqrt a)':>11s}  residual  time")
    for cell in cells:
        if not cell['name'].endswith(('design', 'prism', 'one', 'arm', 'x')):
            continue
        key = (cell['name'], str(cell['edges']))
        if key in seen:
            continue
        seen.add(key)
        poly = L.Polytope(cell['V'])
        f = L.Quadratic(cell['A'], cell['b'], cell['c'])
        env = L.Envelope(poly, f)
        want = frozenset(('E', *e) for e in cell['edges'])
        res = []
        for x in cell['points'][:40]:
            xr = np.round(np.array(x), 3)
            if not poly.inside(xr):
                continue
            val, act, s = dual_point(env, xr)
            if act != want:
                continue
            try:
                res.append(degree_tau(cell, xr, s) if '--tau' in sys.argv else degree(cell, xr, s))
            except Exception as e:
                res.append(('err', str(e)[:60]))
            if len(res) == (1 if cell['name'].endswith('x') else 2):
                break
        for r in res:
            if r[0] == 'err':
                print(cell['name'], r)
                continue
            print(f"{cell['name']:26s} {cell['kind']:9s} {cell['parallel_pairs']:3d} {str(cell['edges']):22s} "
                  f"{r[0]:4d} {r[1]:4d} {r[2]:11d}  {r[3]:.1e} (next {r[5]:.1e})  {r[4]:.0f}s", flush=True)

