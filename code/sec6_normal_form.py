"""Two skew edges + a vertex (Sections 6-7): reduction to the planar normal form.

Along the one-parameter family of decompositions, the edge weights lambda_1,
lambda_2 are affine in the parameter. If both vary (quartic case), the affine
substitution lambda = (t - t1*)/(t2* - t1*) sends their zeros to 0 and 1 and
  value = K(x) + M(x) lambda + P(x)/lambda + S(x)/(1 - lambda),
so f** = K + psi(sqrt P, sqrt S, M), with psi the normal form of [KL, Prop. 7].
If lambda_2 is fixed (cubic case), with mu = lambda_1,
  value = K + M mu + N mu^2 + P/mu,   stationarity 2N mu^3 + M mu^2 - P = 0.
The script fits these forms (checking the fit at an extra point) and compares
the closed form with the LP envelope and with the catalog formulas.
"""
import math

import numpy as np
from scipy.linalg import null_space
import lp_check as L
from normal_form import psi


def sec6(f, W, P, d1, R, d2):
    W, P, d1, R, d2 = [np.asarray(v, float) for v in (W, P, d1, R, d2)]
    al1, al2 = d1 @ f.A @ d1, d2 @ f.A @ d2
    be1, be2 = 2 * P @ f.A @ d1 + f.b @ d1, 2 * R @ f.A @ d2 + f.b @ d2
    M = np.column_stack([np.r_[1, W], np.r_[1, P], np.r_[0, d1], np.r_[1, R], np.r_[0, d2]])
    n = null_space(M)[:, 0]
    fit_err = [0.0]

    def phi_t(u):
        a, l1, w1, l2, w2 = u
        return a * f(W) + l1 * f(P) + be1 * w1 + al1 * w1 ** 2 / l1 + l2 * f(R) + be2 * w2 + al2 * w2 ** 2 / l2

    def F(x):
        u0 = np.linalg.lstsq(M, np.r_[1, x], rcond=None)[0]
        if abs(n[3]) < 1e-12 * np.abs(n).max():          # cubic case: lambda_2 fixed
            mu_of = lambda mu: u0 + (mu - u0[1]) / n[1] * n
            pts = [0.15, 0.35, 0.55, 0.75]
            Amat = np.array([[1, m, m * m, 1 / m] for m in pts])
            K, Mc, N, Pc = np.linalg.solve(Amat, [phi_t(mu_of(m)) for m in pts])
            fit_err[0] = max(fit_err[0], abs(K + Mc * .45 + N * .2025 + Pc / .45 - phi_t(mu_of(.45))))
            roots = np.roots([2 * N, Mc, 0, -Pc])
            best = None
            for r in roots:
                if abs(r.imag) < 1e-9 and r.real > 0:
                    u = mu_of(r.real)
                    if (u[[0, 1, 3]] > -1e-12).all():
                        v = K + Mc * r.real + N * r.real ** 2 + Pc / r.real
                        best = v if best is None else min(best, v)
            return best
        t1s, t2s = -u0[1] / n[1], -u0[3] / n[3]
        lam_of = lambda lam: u0 + (t1s + lam * (t2s - t1s)) * n
        pts = [0.15, 0.35, 0.55, 0.75]
        Amat = np.array([[1, l, 1 / l, 1 / (1 - l)] for l in pts])
        K, Mc, Pc, Sc = np.linalg.solve(Amat, [phi_t(lam_of(l)) for l in pts])
        fit_err[0] = max(fit_err[0], abs(K + Mc * .45 + Pc / .45 + Sc / .55 - phi_t(lam_of(.45))))
        # poles at lambda = 0, 1, infinity; the feasible arc is the one where P, S, and the
        # coefficient at infinity have the right signs. A Moebius map sends it to (0, 1).
        if Pc >= 0 and Sc >= 0:                      # arc (0, 1)
            return K + psi(math.sqrt(Pc), math.sqrt(Sc), Mc)
        if Sc < 0 and Mc >= 0:                       # arc (1, inf): nu = 1/lambda
            return K - abs(Sc) + psi(math.sqrt(Mc), math.sqrt(abs(Sc)), Pc)
        if Pc < 0 and Mc <= 0:                       # arc (-inf, 0): nu = 1/(1 - lambda)
            return K + Mc - abs(Pc) + psi(math.sqrt(-Mc), math.sqrt(abs(Pc)), Sc)
        raise ValueError((K, Mc, Pc, Sc))
    return F, fit_err


def run(name, V, f, cl, W, P, Pend, R, Rend, catalog=None, n=25):
    F, fe = sec6(f, V[W - 1], V[P - 1], np.subtract(V[Pend - 1], V[P - 1]), V[R - 1], np.subtract(V[Rend - 1], V[R - 1]))
    (_, k, err, _), = L.run_case((name, '', V, f, 1, [(cl, F)]), n, np.random.default_rng(5))
    msg = f"{name:40s} points {k:3d}  |closed form - LP| = {err:.1e}  fit residual {fe[0]:.0e}"
    if catalog:
        (_, _, err2, _), = L.run_case((name, '', V, f, 1, [(cl, lambda x: F(x) - catalog(x))]), 8, np.random.default_rng(6))
    print(msg, flush=True)


if __name__ == '__main__':
    # Example 6 (cubic): octahedron, f = x1x2 + x2x3 + x1x3, cell E26, E35, V4
    run("Section 6 example (cubic)", L.octa, L.SYM, L.cell('E26', 'E35', 'V4'), 4, 2, 6, 3, 5)
    # Example 7 (quartic): 7-vertex polytope, f = x1x2, cell E16, E23, V4
    run("Section 7 example (quartic)", L.p7, L.X1X2, L.cell('E16', 'E23', 'V4'), 4, 1, 6, 2, 3)
