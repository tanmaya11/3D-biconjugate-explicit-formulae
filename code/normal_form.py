"""Closed form on the quartic cells of Section 13 via the planar normal form.

For a V + disjoint edge cell (and for two parallel edges + one edge), with mu the
total weight of the V (of the parallel pair), the value of the best
decomposition is
    C(x) + a(x)^2/mu + E(x)^2/(1-mu) + D mu,
with C, a, E affine in x and D a constant. The minimum over mu in (0,1) is the
normal form of [KL, Proposition 7], evaluated by the radical formula of
[KL, Corollary 3]:
    phi(a,b) = min_lambda (a^2/lambda + b^2/(1-lambda) - lambda),   a, b > 0.
This script builds C, a, E, D from the geometry, checks that D does not depend
on x, and compares C + psi(a, E, D) with the LP envelope.
"""
import math

import numpy as np
from scipy.linalg import null_space
import lp_check as L


def phi(a, b):
    """[KL, Corollary 3]: exact root of the normal-form quartic, a, b > 0."""
    a, b = abs(a), abs(b)
    P = 1 + a * a - b * b
    Dd = a * a * b * b + P ** 3 / 27
    if Dd >= 0:
        y = np.cbrt(-a * b + math.sqrt(Dd)) + np.cbrt(-a * b - math.sqrt(Dd))
    else:
        y = 2 * math.sqrt(-P / 3) * math.cos(math.acos(3 * a * b / P * math.sqrt(-3 / P)) / 3 - 4 * math.pi / 3)
    m = math.sqrt((a + b) ** 2 + 2 * y)
    c = (a - b - (a + b) * y) / m
    S = a + b + math.copysign(1, c) * m
    w = 0.5 * (S + math.sqrt(S * S + 4 * (math.sqrt(1 + y * y) - y)))
    return a * (w - 1 / w) + b * (w + 1 / w) - 0.25 * (w + 1 / w) ** 2


def psi(a, E, D):
    """min over mu in (0,1) of a^2/mu + E^2/(1-mu) + D mu."""
    if abs(D) < 1e-14:
        return (abs(a) + abs(E)) ** 2
    if D < 0:
        d = -D
        return d * phi(abs(a) / math.sqrt(d), abs(E) / math.sqrt(d))
    return D + D * phi(abs(E) / math.sqrt(D), abs(a) / math.sqrt(D))


def v_edge(f, A, B, C_, D_, E_):
    """Cell with edges A->B, A->C (the V) and D->E. Returns x -> (C, a, E, D)."""
    A, B, C_, D_, E_ = [np.asarray(v, float) for v in (A, B, C_, D_, E_)]
    d1, d2, d3 = B - A, C_ - A, E_ - D_
    al = [d @ f.A @ d for d in (d1, d2, d3)]
    be = [2 * A @ f.A @ d1 + f.b @ d1, 2 * A @ f.A @ d2 + f.b @ d2, 2 * D_ @ f.A @ d3 + f.b @ d3]
    M = np.column_stack([D_ - A, d1, d2, d3])        # unknowns (lam3, w1, w2, w3)
    n = null_space(M)[:, 0]

    def coeffs(x):
        u0 = np.linalg.lstsq(M, np.asarray(x, float) - A, rcond=None)[0]
        # parametrize by mu = 1 - lam3
        t_of_mu = lambda mu: ((1 - mu) - u0[0]) / n[0]
        u = lambda mu: u0 + t_of_mu(mu) * n
        Lf = lambda mu: math.sqrt(al[0]) * u(mu)[1] + math.sqrt(al[1]) * u(mu)[2]
        w3 = lambda mu: u(mu)[3]
        aff = lambda mu: mu * f(A) + (1 - mu) * f(D_) + be[0] * u(mu)[1] + be[1] * u(mu)[2] + be[2] * u(mu)[3]
        a_, b_ = Lf(0), Lf(1) - Lf(0)
        p_, q_ = w3(0), w3(1) - w3(0)
        c0, dd = aff(0), aff(1) - aff(0)
        Dc = dd + b_ ** 2 - al[2] * q_ ** 2
        Cc = c0 + 2 * a_ * b_ - 2 * al[2] * q_ * (p_ + q_) + al[2] * q_ ** 2
        Ec = math.sqrt(al[2]) * (p_ + q_)
        return Cc, a_, Ec, Dc
    return coeffs


def two_parallel(f, P1, P2, e, D_, E_):
    """Cell with parallel edges P1 + t e, P2 + t e and the edge D->E."""
    P1, P2, e, D_, E_ = [np.asarray(v, float) for v in (P1, P2, e, D_, E_)]
    a0 = e @ f.A @ e
    tb = [-(2 * P @ f.A @ e + f.b @ e) / (2 * a0) for P in (P1, P2)]
    mu_ = [f(P + t * e) for P, t in zip((P1, P2), tb)]
    d3 = E_ - D_
    al3 = d3 @ f.A @ d3
    be3 = 2 * D_ @ f.A @ d3 + f.b @ d3
    M = np.vstack([np.r_[1, 1, 1, 0, 0], np.column_stack([P1, P2, D_, e, d3])])   # (lam1, lam2, lam3, T, w3)
    n = null_space(M)[:, 0]

    def coeffs(x):
        u0 = np.linalg.lstsq(M, np.r_[1, x], rcond=None)[0]
        lam_sum = lambda u: u[0] + u[1]
        tt = lambda mu: (mu - lam_sum(u0)) / lam_sum(n)
        u = lambda mu: u0 + tt(mu) * n
        Nf = lambda mu: math.sqrt(a0) * (u(mu)[3] - u(mu)[0] * tb[0] - u(mu)[1] * tb[1])
        w3 = lambda mu: u(mu)[4]
        aff = lambda mu: u(mu)[0] * mu_[0] + u(mu)[1] * mu_[1] + (1 - mu) * f(D_) + be3 * w3(mu)
        a_, b_ = Nf(0), Nf(1) - Nf(0)
        p_, q_ = w3(0), w3(1) - w3(0)
        c0, dd = aff(0), aff(1) - aff(0)
        Dc = dd + b_ ** 2 - al3 * q_ ** 2
        Cc = c0 + 2 * a_ * b_ - 2 * al3 * q_ * (p_ + q_) + al3 * q_ ** 2
        return Cc, a_, math.sqrt(al3) * (p_ + q_), Dc
    return coeffs


def check(name, V, f, cl, coeffs, n=25, seed=4):
    Ds = []

    def F(x):
        Cc, a_, Ec, Dc = coeffs(x)
        Ds.append(Dc)
        return Cc + psi(a_, Ec, Dc)
    (_, k, err, _), = L.run_case((name, '', V, f, 1, [(cl, F)]), n, np.random.default_rng(seed))
    print(f"{name:34s} points {k:3d}  max|closed form - LP| = {err:.1e}   D = {np.mean(Ds):+.6f} (spread {np.ptp(Ds):.0e})")


if __name__ == '__main__':
    ff = L.Quadratic(np.diag([-1., -1, 1]))
    vedge = [(0, 0, 0), (-0.6, 0.2, 3), (0.6, 0.3, 3), (1.5, -1.2, 0.4), (1.7, -1.0, 3.3), (-0.8, -1.5, 1.0)]
    check("V + disjoint edge (Example 13.1)", vedge, ff, L.cell('E12', 'E13', 'E45'),
          v_edge(ff, vedge[0], vedge[1], vedge[2], vedge[3], vedge[4]))
    th = np.deg2rad([90, 210, 330])
    bot = [(round(np.cos(t), 3), round(np.sin(t), 3), 0) for t in th]
    tp = bot + [(bot[0][0], bot[0][1], 3), (bot[1][0], bot[1][1], 3), (bot[2][0] + 0.5, bot[2][1] + 0.3, 3)]
    check("two parallel + one (moved prism)", tp, ff, L.cell('E14', 'E25', 'E36'),
          two_parallel(ff, tp[0], tp[1], (0, 0, 3), tp[2], tp[5]))
    # random V + edge cells with rational data from the earlier search
    import json
    cells = [c for c in json.load(open('fam_rat11.json')) + json.load(open('fam_rat12.json')) if c['kind'] == 'V+edge'][:6]
    for c in cells:
        E = c['edges']
        verts = [v for e in E for v in e]
        apex = max(set(verts), key=verts.count)
        arms = [e for e in E if apex in e]
        other = [e for e in E if apex not in e][0]
        Vs = [np.array(v) for v in c['V']]
        tips = [e[0] if e[1] == apex else e[1] for e in arms]
        f = L.Quadratic(c['A'], c['b'], c['c'])
        check(f"random {c['name']} {E}", c['V'], f, frozenset(('E', *e) for e in E),
              v_edge(f, Vs[apex - 1], Vs[tips[0] - 1], Vs[tips[1] - 1], Vs[other[0] - 1], Vs[other[1] - 1]), n=10)
