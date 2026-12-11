"""Exact degree of the Section 6 (cubic) and Section 7 (quartic) cells.
At rational points x of the cell, build the reduced one-variable function exactly
(rational arithmetic), take its stationarity polynomial, and check:
irreducible over Q, Galois group S_3 / S_4 over Q (cycle types mod p), and
discriminant ratios between points that are not rational squares. Then the
geometric Galois group is a normal subgroup of S_n containing an odd
permutation, hence S_n, so the degree over C(x) is exactly 3 / 4."""
import itertools
from collections import Counter
import numpy as np, sympy as sp
import lp_check as L

def exact_poly(Vdata, Amat, bvec, W, P, Pend, R, Rend, x):
    Q = lambda v: sp.Rational(str(v))
    A = sp.Matrix(3, 3, [Q(a) for a in np.array(Amat).flatten()]); b = sp.Matrix([Q(v) for v in bvec])
    V = [sp.Matrix([Q(t) for t in v]) for v in Vdata]
    f = lambda y: (y.T * A * y)[0] + (b.T * y)[0]
    Wv, Pv, Rv = V[W - 1], V[P - 1], V[R - 1]; d1, d2 = V[Pend - 1] - Pv, V[Rend - 1] - Rv
    al1, al2 = (d1.T * A * d1)[0], (d2.T * A * d2)[0]
    be1, be2 = 2 * (Pv.T * A * d1)[0] + (b.T * d1)[0], 2 * (Rv.T * A * d2)[0] + (b.T * d2)[0]
    M = sp.Matrix.hstack(sp.Matrix([1, *Wv]), sp.Matrix([1, *Pv]), sp.Matrix([0, *d1]), sp.Matrix([1, *Rv]), sp.Matrix([0, *d2]))
    n = M.nullspace()[0]
    xr = sp.Matrix([1, *[Q(v) for v in x]])
    u0 = M.T * (M * M.T).inv() * xr                      # a particular solution
    phi = lambda u: u[0] * f(Wv) + u[1] * f(Pv) + be1 * u[2] + al1 * u[2] ** 2 / u[1] + u[3] * f(Rv) + be2 * u[4] + al2 * u[4] ** 2 / u[3]
    lam = sp.symbols('lam')
    if n[3] == 0:                                        # cubic: parametrize by mu = lambda_1
        u = u0 + (lam - u0[1]) / n[1] * n
    else:
        t1s, t2s = -u0[1] / n[1], -u0[3] / n[3]
        u = u0 + (t1s + lam * (t2s - t1s)) * n
    num = sp.numer(sp.together(sp.diff(phi(u), lam)))
    return sp.Poly(num, lam)

def cycle_types(Pp, primes):
    lam = Pp.gens[0]
    Z = sp.Poly(sp.primitive(sp.Poly(Pp.as_expr() * sp.ilcm(*[sp.fraction(c)[1] for c in Pp.all_coeffs()]), lam).as_expr())[1], lam)
    out = Counter()
    for p in primes:
        if Z.LC() % p == 0: continue
        fl = sp.factor_list(Z.as_expr(), lam, modulus=p)[1]
        if any(e > 1 for _, e in fl): continue
        out[tuple(sorted((sp.Poly(fc, lam).degree() for fc, _ in fl), reverse=True))] += 1
    return out

def sq(q):
    q = sp.Rational(q); return q > 0 and sp.sqrt(q.p).is_integer and sp.sqrt(q.q).is_integer

cases = [("Section 6 example (cubic)", L.octa, np.diag([0, 0, 0.]) + np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]), (0, 0, 0), L.cell('E26', 'E35', 'V4'), (4, 2, 6, 3, 5)),
         ("Section 7 example (quartic)", L.p7, np.array([[0, .5, 0], [.5, 0, 0], [0, 0, 0]]), (0, 0, 0), L.cell('E16', 'E23', 'V4'), (4, 1, 6, 2, 3))]
primes = list(sp.primerange(3, 400))
rng = np.random.default_rng(8)
for name, V, Am, bv, cl, idx in cases:
    f = L.Quadratic(Am, bv); poly = L.Polytope(V); env = L.Envelope(poly, f)
    polys = []
    for x in poly.sample(rng, 4000):
        val, act = env.solve(x)
        if act == cl:
            xr = np.round(x, 2)
            if env.solve(xr)[1] != cl: continue
            Pp = exact_poly(V, Am, bv, *idx, xr)
            Pp = sp.Poly(sp.factor_list(Pp.as_expr())[1][-1][0], Pp.gens[0]) if False else Pp
            polys.append((xr.tolist(), Pp))
            if len(polys) == 3: break
    print(f"== {name}")
    for xr, Pp in polys:
        facs = [(sp.Poly(fc, Pp.gens[0]).degree()) for fc, _ in sp.factor_list(Pp.as_expr())[1] if sp.Poly(fc, Pp.gens[0]).degree() > 0]
        print(f"   x = {xr}: stationarity polynomial degree {Pp.degree()}, factor degrees over Q {facs}")
    main = [sp.Poly(max(sp.factor_list(Pp.as_expr())[1], key=lambda fe: sp.Poly(fe[0], Pp.gens[0]).degree())[0], Pp.gens[0]) for _, Pp in polys]
    print("   cycle types mod p:", dict(cycle_types(main[0], primes)))
    ds = [sp.discriminant(sp.Poly(m.as_expr() / m.LC(), m.gens[0])) for m in main]
    print("   discriminant ratios rational squares:", [sq(a / b) for a, b in itertools.combinations(ds, 2)])
