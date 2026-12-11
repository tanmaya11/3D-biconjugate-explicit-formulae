"""Three pairwise skew active edges: degree 12 and Galois group.

Checks, for given rational data and a rational point x0 of the cell:
 (a) the tie curve T = {g1 = g2 = g3} in P^3 is smooth: the pencil of quadrics
     spanned by N1 - N2 and N2 - N3 has a binary quartic discriminant with four
     distinct roots, so T is an irreducible elliptic quartic curve;
 (b) the eliminant R(t1) at x0 has degree 12 and is irreducible over Q
     (so the generic fibre has 12 points and k = 12);
 (c) factorization patterns of R mod primes p (cycle types of Frobenius, by
     Dedekind's theorem): a pattern (11,1) gives an 11-cycle, so the group is
     2-transitive, hence primitive; a pattern (2, odd, odd, ...) gives a
     transposition after raising to an odd power. Primitive + transposition
     => S_12 (Jordan). The Galois group over Q(x) contains this group.
"""
import json
import sys
from collections import Counter

import numpy as np
import sympy as sp
import lp_check as L
import family_degree as FD

R = FD.R


def edge_forms(cell):
    """Homogeneous conjugate pieces Q_E(s0, s) = (d.s - beta s0)^2/(4 alpha) + s0 (P.s - f(P) s0)."""
    A = sp.Matrix(3, 3, [R(a) for row in cell['A'] for a in row])
    b = sp.Matrix([R(v) for v in cell['b']])
    c = R(cell['c'])
    Vs = [sp.Matrix([R(t) for t in v]) for v in cell['V']]
    f = lambda y: (y.T * A * y)[0] + (b.T * y)[0] + c
    s0, s1, s2, s3 = sp.symbols('s0 s1 s2 s3')
    s = sp.Matrix([s1, s2, s3])
    forms = []
    for i, j in cell['edges']:
        P, d = Vs[i - 1], Vs[j - 1] - Vs[i - 1]
        al = (d.T * A * d)[0]
        be = 2 * (P.T * A * d)[0] + (b.T * d)[0]
        forms.append(sp.expand(((d.T * s)[0] - be * s0) ** 2 / (4 * al) + s0 * ((P.T * s)[0] - f(P) * s0)))
    return forms, (s0, s1, s2, s3)


def pencil_check(cell):
    forms, S = edge_forms(cell)
    H = lambda q: sp.hessian(q, S)
    A1, A2 = H(forms[0] - forms[1]), H(forms[1] - forms[2])
    lam, mu = sp.symbols('lam mu')
    disc = sp.Poly(sp.expand((lam * A1 + mu * A2).det()), lam, mu)
    q = sp.Poly(disc.as_expr().subs(mu, 1), lam)
    roots = sp.Poly(disc.as_expr().subs(mu, 1), lam)
    d = sp.discriminant(q.as_expr(), lam) if q.degree() >= 2 else 0
    return disc.total_degree(), q.degree(), d != 0


def eliminant(cell, x0):
    poly = L.Polytope(cell['V'])
    f = L.Quadratic(cell['A'], cell['b'], cell['c'])
    env = L.Envelope(poly, f)
    val, act, s = FD.dual_point(env, x0)
    want = frozenset(('E', *e) for e in cell['edges'])
    assert act == want, (act, want)
    # reuse the resultant elimination of family_degree, returning the polynomial
    import types
    src = FD.degree_tau
    t1 = sp.symbols('t1')
    out = {}

    def capture(cell, x, s_true):
        A = sp.Matrix(3, 3, [R(a) for row in cell['A'] for a in row])
        b = sp.Matrix([R(v) for v in cell['b']])
        c = R(cell['c'])
        Vs = [sp.Matrix([R(t) for t in v]) for v in cell['V']]
        fq = lambda y: (y.T * A * y)[0] + (b.T * y)[0] + c
        t1, t2, t3 = sp.symbols('t1 t2 t3')
        T = [t1, t2, t3]
        P, D, al, be = [], [], [], []
        for i, j in cell['edges']:
            p, d = Vs[i - 1], Vs[j - 1] - Vs[i - 1]
            P.append(p); D.append(d)
            al.append((d.T * A * d)[0]); be.append(2 * (p.T * A * d)[0] + (b.T * d)[0])
        Dm = sp.Matrix.hstack(*D).T
        sv = Dm.inv() * sp.Matrix([be[k] + 2 * al[k] * T[k] for k in range(3)])
        g = [al[k] * T[k] ** 2 + (P[k].T * sv)[0] - fq(P[k]) for k in range(3)]
        xr = sp.Matrix([R(v) for v in x])
        Y = [P[k] + T[k] * D[k] for k in range(3)]
        Hm = sp.Matrix(4, 4, lambda r, k: 1 if r == 0 else ([*Y, xr][k][r - 1])).det()
        E1, E2 = sp.expand(g[0] - g[1]), sp.expand(g[1] - g[2])
        r1 = sp.resultant(E1, E2, t3)
        r2 = sp.resultant(E1, sp.expand(Hm), t3)
        r = sp.resultant(sp.Poly(r1, t2), sp.Poly(r2, t2)).as_expr()
        tau1 = float(((D[0].T * sp.Matrix(s_true))[0] - be[0]) / (2 * al[0]))
        return sp.Poly(r, t1), tau1
    return capture(cell, x0, s)


def patterns(Rp, primes):
    t1 = Rp.gens[0]
    Z = sp.Poly(Rp.as_expr() * sp.ilcm(*[sp.fraction(cf)[1] for cf in Rp.all_coeffs()]), t1)
    Z = sp.Poly(sp.primitive(Z.as_expr())[1], t1)
    lc, disc = Z.LC(), None
    pats = Counter()
    found = {}
    for p in primes:
        if lc % p == 0:
            continue
        fl = sp.factor_list(Z.as_expr(), t1, modulus=p)[1]
        degs = []
        for fac, e in fl:
            if e > 1:
                degs = None
                break
            degs.append(sp.Poly(fac, t1).degree())
        if degs is None or sum(degs) != 12:
            continue
        pat = tuple(sorted(degs, reverse=True))
        pats[pat] += 1
        found.setdefault(pat, p)
    return pats, found


if __name__ == '__main__':
    cells = [c for fn in [a for a in sys.argv[1:] if not a.isdigit()] for c in json.load(open(fn)) if c['kind'] == 'disjoint' and c['parallel_pairs'] == 0]
    primes = list(sp.primerange(3, 600))
    for cell in cells[:int(sys.argv[-1]) if sys.argv[-1].isdigit() else 3]:
        x0 = np.round(np.array(cell['points'][0]), 3)
        print(f"== {cell['name']} edges {cell['edges']} at x0 = {x0.tolist()}", flush=True)
        dt, dq, distinct = pencil_check(cell)
        print(f"   pencil discriminant: degree {dq} in lambda, distinct roots: {distinct}  -> tie curve smooth: {distinct and dq == 4}")
        Rp, tau1 = eliminant(cell, x0)
        fl = sp.factor_list(Rp.as_expr())[1]
        print(f"   eliminant degree {Rp.degree()}, irreducible over Q: {len([f for f in fl if sp.Poly(f[0]).degree() > 0]) == 1}")
        pats, found = patterns(Rp, primes)
        print("   Frobenius cycle types mod p (count):", dict(sorted(pats.items(), key=lambda kv: -kv[1])))
        has11 = (11, 1) in pats
        trans = [pt for pt in pats if pt.count(2) == 1 and all(d % 2 == 1 for d in pt if d != 2)]
        print(f"   11-cycle: {has11} (p={found.get((11, 1))});  transposition power: {bool(trans)} {trans[:2]}"
              f"  =>  Galois group over Q(x) is S_12: {has11 and bool(trans)}", flush=True)
