"""Check the cell formulas of the catalog against linear programming.

For a function f on a polytope Omega in R^3, the convex envelope at x is

    f**(x) = min  sum_i lam_i f(p_i)
             s.t. sum_i lam_i (1, p_i) = (1, x),  lam >= 0,

over all points p_i of Omega. Only vertices, points of edges and points of
2-faces are needed (for a quadratic with at least one negative eigenvalue,
f - l has no interior minimum on Omega). This script solves the LP by column
generation: after each LP solve, the dual gives an affine minorant l, and for
every edge and every 2-face we add the point where f - l is smallest, if it is
negative. At convergence the dual certifies l <= f on Omega to within TOL, so
the LP value is f**(x) to within TOL (not just a sampling approximation).

The faces that carry LP weight identify the cell of x. Each formula is compared
with the LP only at points whose active faces are exactly those of its cell.

Usage:  python3 lp_check.py [--points N] [--seed S] [--latex]
Needs numpy and scipy.
"""
import argparse
import itertools
import math
import sys
import time

import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.spatial import ConvexHull, Delaunay

TOL = 1e-10          # violation tolerance in column generation
WTOL = 1e-8          # LP weight counted as active
HIGHS_OPTS = {'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10}


# ---------------------------------------------------------------------------
# Polytope combinatorics
# ---------------------------------------------------------------------------
class Polytope:
    def __init__(self, V):
        self.V = np.array(V, float)
        n = len(self.V)
        hull = ConvexHull(self.V)
        planes, tris = [], []
        for eq, simp in zip(hull.equations, hull.simplices):
            for k, p in enumerate(planes):
                if np.allclose(eq, p, atol=1e-9):
                    tris[k].append(tuple(simp))
                    break
            else:
                planes.append(eq)
                tris.append([tuple(simp)])
        self.faces = []        # (label, list of triangles (i,j,k) 0-based)
        cnt = {}
        for eq, tr in zip(planes, tris):
            idx = sorted(i for i in range(n) if abs(eq[:3] @ self.V[i] + eq[3]) < 1e-9)
            self.faces.append((('F',) + tuple(i + 1 for i in idx), tr))
            for i, j in itertools.combinations(idx, 2):
                cnt[(i, j)] = cnt.get((i, j), 0) + 1
        self.edges = sorted(k for k, c in cnt.items() if c >= 2)
        self.delaunay = Delaunay(self.V)
        vols = [abs(np.linalg.det(self.V[s[1:]] - self.V[s[0]])) / 6 for s in self.delaunay.simplices]
        self.vols = np.array(vols) / sum(vols)

    def sample(self, rng, k):
        out = []
        for s in rng.choice(len(self.vols), size=k, p=self.vols):
            w = rng.dirichlet(np.ones(4))
            out.append(w @ self.V[self.delaunay.simplices[s]])
        return np.array(out)

    def inside(self, x, eps=1e-12):
        return self.delaunay.find_simplex(x, tol=eps) >= 0


# ---------------------------------------------------------------------------
# Separation oracles: minimize h = f - l over an edge or a triangle
# ---------------------------------------------------------------------------
class Quadratic:
    """f(x) = x^T A x + b^T x + c (A symmetric). Exact minimization."""
    def __init__(self, A, b=(0, 0, 0), c=0.0):
        self.A = np.array(A, float)
        self.b = np.array(b, float)
        self.c = float(c)

    def __call__(self, x):
        x = np.asarray(x, float)
        return np.einsum('...i,ij,...j->...', x, self.A, x) + x @ self.b + self.c

    def neg(self):
        return Quadratic(-self.A, -self.b, -self.c)

    def min_on_segment(self, P, d, s):
        # h(t) = f(P + t d) - s.(P + t d); interior stationary point only
        a = d @ self.A @ d
        if a <= 1e-14:
            return None
        beta = 2 * P @ self.A @ d + self.b @ d - s @ d
        t = -beta / (2 * a)
        return t if 1e-12 < t < 1 - 1e-12 else None

    def min_on_triangle(self, P, e1, e2, s):
        E = np.column_stack([e1, e2])
        H = 2 * E.T @ self.A @ E
        if np.linalg.eigvalsh(H)[0] <= 1e-12:
            return None
        g = E.T @ (2 * self.A @ P + self.b - s)
        z = -np.linalg.solve(H, g)
        return z if (z > 1e-12).all() and z.sum() < 1 - 1e-12 else None


class Generic:
    """Any smooth f, minimized numerically (grid, then local polish)."""
    def __init__(self, F):
        self.F = F

    def __call__(self, x):
        return self.F(np.asarray(x, float))

    def min_on_segment(self, P, d, s):
        ts = np.linspace(0, 1, 401)
        pts = P + ts[:, None] * d
        h = self.F(pts) - pts @ s
        k = int(np.argmin(h))
        if k in (0, len(ts) - 1):
            return None
        r = minimize_scalar(lambda t: self.F(P + t * d) - (P + t * d) @ s,
                            bounds=(ts[k - 1], ts[k + 1]), method='bounded',
                            options={'xatol': 1e-13})
        return r.x if 1e-12 < r.x < 1 - 1e-12 else None

    def min_on_triangle(self, P, e1, e2, s):
        m = 40
        grid = np.array([(i / m, j / m) for i in range(1, m) for j in range(1, m - i)])
        pts = P + grid @ np.vstack([e1, e2])
        h = self.F(pts) - pts @ s
        z0 = grid[int(np.argmin(h))]

        def obj(z):
            pen = 1e6 * (max(0, -z[0]) + max(0, -z[1]) + max(0, z.sum() - 1)) ** 2
            p = P + z[0] * e1 + z[1] * e2
            return self.F(p) - p @ s + pen
        r = minimize(obj, z0, method='Nelder-Mead', options={'xatol': 1e-12, 'fatol': 1e-15, 'maxiter': 4000})
        z = r.x
        return z if (z > 1e-9).all() and z.sum() < 1 - 1e-9 else None


# ---------------------------------------------------------------------------
# Envelope by column generation
# ---------------------------------------------------------------------------
class Envelope:
    def __init__(self, poly, f):
        self.poly, self.f = poly, f
        V = poly.V
        self.pts = [v for v in V]
        self.lab = [('V', i + 1) for i in range(len(V))]
        for (i, j) in poly.edges:           # a few seed points on each edge
            for t in (0.25, 0.5, 0.75):
                self.pts.append(V[i] + t * (V[j] - V[i]))
                self.lab.append(('E', i + 1, j + 1))
        self.vals = [float(f(p)) for p in self.pts]
        self.n_base = len(self.pts)
        self.recent = []            # points active at recent solves (warm start)

    def _reset(self):
        keep = self.recent[-300:]
        del self.pts[self.n_base:], self.lab[self.n_base:], self.vals[self.n_base:]
        for p, l in keep:
            self._add(p, l)

    def _add(self, p, label):
        self.pts.append(p)
        self.lab.append(label)
        self.vals.append(float(self.f(p)))

    def solve(self, x, max_iter=200):
        V = self.poly.V
        xh = np.concatenate([[1.0], x])
        self._reset()
        for _ in range(max_iter):
            P = np.array(self.pts)
            Aeq = np.vstack([np.ones(len(P)), P.T])
            r = linprog(self.vals, A_eq=Aeq, b_eq=xh, bounds=(0, None), method='highs-ds',
                        options=HIGHS_OPTS)
            if r.status != 0:            # numerical trouble: retry with default tolerances
                r = linprog(self.vals, A_eq=Aeq, b_eq=xh, bounds=(0, None), method='highs')
                if r.status != 0:
                    if self.recent:     # drop the warm-start points and start over
                        self.recent = []
                        self._reset()
                        continue
                    raise RuntimeError(r.message)
            y = r.eqlin.marginals
            c0, s = y[0], y[1:]
            added = False
            for (i, j) in self.poly.edges:
                d = V[j] - V[i]
                t = self.f.min_on_segment(V[i], d, s)
                if t is not None:
                    p = V[i] + t * d
                    if self.f(p) - c0 - s @ p < -TOL:
                        self._add(p, ('E', i + 1, j + 1))
                        added = True
            for label, tris in self.poly.faces:
                for (a, b, c) in tris:
                    z = self.f.min_on_triangle(V[a], V[b] - V[a], V[c] - V[a], s)
                    if z is not None:
                        p = V[a] + z[0] * (V[b] - V[a]) + z[1] * (V[c] - V[a])
                        if self.f(p) - c0 - s @ p < -TOL:
                            self._add(p, label)
                            added = True
            if not added:
                support = np.nonzero(r.x > WTOL)[0]
                self.recent += [(self.pts[k], self.lab[k]) for k in support if k >= self.n_base]
                active = frozenset(self.lab[k] for k in support)
                return r.fun, active
        raise RuntimeError('column generation did not converge')


def cell(*names):
    """cell('E14', 'V3', 'F123') -> frozenset of face labels."""
    out = []
    for s in names:
        out.append((s[0],) + tuple(int(ch) for ch in s[1:]))
    return frozenset(out)


# ---------------------------------------------------------------------------
# Closed-form roots, as written in Sections 6 and 7
# ---------------------------------------------------------------------------
def largest_cubic_root(b, c, d):
    """Largest real root of u^3 + b u^2 + c u + d = 0 (Section 6 formula, k = 0)."""
    p = c - b * b / 3
    q = 2 * b ** 3 / 27 - b * c / 3 + d
    D = q * q / 4 + p ** 3 / 27
    if D >= 0:
        y = np.cbrt(-q / 2 + math.sqrt(D)) + np.cbrt(-q / 2 - math.sqrt(D))
    else:
        y = 2 * math.sqrt(-p / 3) * math.cos(math.acos(np.clip((-q / 2) / (-p / 3) ** 1.5, -1, 1)) / 3)
    return y - b / 3


def ferrari(c4, c3, c2, c1, c0, sign):
    """Root of the quartic by the formula of Section 7; sign multiplies sqrt(2m)."""
    b, c, d, e = c3 / c4, c2 / c4, c1 / c4, c0 / c4
    P = c - 3 * b * b / 8
    Q = d - b * c / 2 + b ** 3 / 8
    R = e - b * d / 4 + b * b * c / 16 - 3 * b ** 4 / 256
    m = largest_cubic_root(P, P * P / 4 - R, -Q * Q / 8)
    return -b / 4 + 0.5 * (sign * math.sqrt(2 * m) + math.sqrt(-2 * P - 2 * m + math.sqrt(2) * abs(Q) / math.sqrt(m)))


# ---------------------------------------------------------------------------
# Domains and functions
# ---------------------------------------------------------------------------
tetE = [(2, -1, 0), (-1, 2, 1), (0, -1, 2), (1, 1, -2)]
tetA = [(0, 0, 0), (3, 1, 0), (1, 3, 1), (2, 2, 3)]
tetC = [(-1, 0, 0), (3, 2, 1), (0, 3, -1), (1, 1, 3)]
octa = [(1, 1, 0), (3, 1, 0), (2, 0, .5), (2, 2, -.5), (2, 1, 1.5), (2, 1, -1.5)]
p7 = [(-3, -1, -1), (3, 2, 1), (0, -1, 2), (3, -2, -2), (-1, 0, -2), (-1, 3, -1), (3, 0, -1)]
p8 = [(-2, 0, -1), (0, 1, 2), (2, 0, -3), (-2, 2, 1), (2, 0, 0), (-2, -3, -2), (1, 1, -2), (-1, 1, -1)]
tetF = [(0, 0, 0), (3, 0, 1), (0, 3, 1), (1, 1, 3)]
p5 = [(-1, -1, 0), (2, -1, 0), (-1, 2, 0), (-1, 0, 1), (1, 0, 2)]

X1X2 = Quadratic([[0, .5, 0], [.5, 0, 0], [0, 0, 0]])
SYM = Quadratic([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])          # x1x2+x2x3+x1x3
F8 = Quadratic([[0, 0, 2], [0, -.5, 1], [2, 1, 0]])                # 4x1x3+2x2x3-x2^2/2
SADDLE = Quadratic(np.diag([1., 1., -1.]))                        # x1^2+x2^2-x3^2
S2, S3, S6, S7 = math.sqrt(2), math.sqrt(3), math.sqrt(6), math.sqrt(7)
S11, S14 = math.sqrt(11), math.sqrt(14)


# ---------------------------------------------------------------------------
# Cell formulas, transcribed from the paper
# ---------------------------------------------------------------------------
def f1(x):
    x1, x2, x3 = x
    return x1 + x2 + x3 - 3


def f2(x):
    x1, x2, x3 = x
    return 3 / 5 * (x1 + 2 * x2 - 2 * x3) + (x1 - 3 * x2 + 8 * x3) ** 2 / (20 * (5 - x1 - 2 * x2 + 2 * x3))


def f3(x):
    x1, x2, x3 = x
    G = (3 * x1 ** 3 - x1 ** 2 * x2 + 3 * x1 ** 2 * x3 - 9 * x1 ** 2 - 2 * x1 * x2 ** 2 - 2 * x1 * x2 * x3
         + 15 * x1 * x2 + 6 * x1 * x3 - 27 * x1 - 2 * x2 ** 2 * x3 - 4 * x2 ** 2 - x2 * x3 ** 2
         + 3 * x2 * x3 + 16 * x2 + 3 * x3 - 15)
    return G / ((x1 + x3 - 4) * (x1 + x3 + 1))


def f4(x):
    x1, x2, x3 = x
    return (S3 / 5 * (x1 + 2 * x2 - 2 * x3) + (x1 - 3 * x2 + 8 * x3) / 10) ** 2


def f5a(x):
    x1, x2, x3 = x
    return -(9 * x1 ** 2 + 6 * x1 * x2 - 24 * x1 * x3 - 6 * x1 - 16 * x2 ** 2 - 52 * x2 * x3 + 74 * x2
             - 4 * x3 ** 2 + 64 * x3 - 31) / (12 * (x2 + 2 * x3 - 4))


def f5b(x):
    x1, x2, x3 = x
    return (9 * x1 ** 2 + 30 * x1 * x2 + 24 * x1 * x3 - 30 * x1 + 32 * x2 ** 2 + 44 * x2 * x3 - 34 * x2
            - 4 * x3 ** 2 - 56 * x3 + 29) / (12 * (x2 + 2 * x3 + 2))


def f6(x):
    x1, x2, x3 = x
    L = 3 * x1 - x2 - 2 * x3 - 5
    M = 3 * x1 + 2 * x2 - 2 * x3 - 11
    N = (12 * x1 ** 2 - 19 * x1 * x2 - 32 * x1 * x3 - 38 * x1 - 6 * x2 ** 2 + 2 * x2 * x3 + 55 * x2
         + 16 * x3 ** 2 + 84 * x3 + 26)
    # largest real root of u^3 - (L/3) u^2 + (x1-2)^2 M / 8 = 0, by the formula of the example
    p = -L * L / 27
    q = -2 * L ** 3 / 729 + (x1 - 2) ** 2 * M / 8
    D = q * q / 4 + p ** 3 / 27
    if D >= 0:
        u = L / 9 + np.cbrt(-q / 2 + math.sqrt(D)) + np.cbrt(-q / 2 - math.sqrt(D))
    else:
        u = L / 9 + 2 * abs(L) / 9 * math.cos(math.acos(np.clip(-q / 2 * 729 / abs(L) ** 3, -1, 1)) / 3)
    return (-6 * u * u + 4 * L * u - N / 2) / M + 3 * (x1 - 2) ** 2 / (2 * u)


def f7(x):
    x1, x2, x3 = x
    K = 2 * x1 - x2 + 3 * x3 - 2
    c4 = 32 * K ** 2
    c3 = 64 * K * (17 * x1 - 6 * x2 + 33 * x3 + 3)
    c2 = -4 * (844 * x1 ** 2 - 2124 * x1 * x2 - 1488 * x1 * x3 - 12288 * x1 + 801 * x2 ** 2
               - 1476 * x2 * x3 + 6624 * x2 - 5031 * x3 ** 2 - 18612 * x3 + 6444)
    c1 = -12 * (986 * x1 ** 2 + 159 * x1 * x2 + 5493 * x1 * x3 + 5388 * x1 - 576 * x2 ** 2
                - 2529 * x2 * x3 - 7839 * x2 + 1521 * x3 ** 2 - 15453 * x3 - 31374)
    c0 = -9 * (374 * x1 ** 2 + 1686 * x1 * x2 + 2802 * x1 * x3 + 6732 * x1 + 351 * x2 ** 2
               + 9414 * x2 * x3 + 15174 * x2 + 3699 * x3 ** 2 + 25218 * x3 + 30294)
    b, c, d = c3 / c4, c2 / c4, c1 / c4
    Q = d - b * c / 2 + b ** 3 / 8
    t = ferrari(c4, c3, c2, c1, c0, -np.sign(Q))
    A3 = (416 * x1 ** 2 - 496 * x1 * x2 + 1008 * x1 * x3 - 1472 * x1 + 144 * x2 ** 2
          - 624 * x2 * x3 + 816 * x2 + 576 * x3 ** 2 - 1968 * x3 + 1056)
    A2 = (-2520 * x1 ** 2 + 3100 * x1 * x2 - 3060 * x1 * x3 + 15440 * x1 - 1020 * x2 ** 2
          + 1800 * x2 * x3 - 9900 * x2 - 720 * x3 ** 2 + 10260 * x3 - 22920)
    A1 = (-1088 * x1 ** 2 - 5982 * x1 * x2 - 3354 * x1 * x3 - 10104 * x1 + 3438 * x2 ** 2
          - 3978 * x2 * x3 + 23022 * x2 - 2808 * x3 ** 2 - 5166 * x3 + 33192)
    A0 = (327 * x1 ** 2 - 972 * x1 * x2 + 2196 * x1 * x3 + 2286 * x1 - 4077 * x2 ** 2
          + 297 * x2 * x3 - 11448 * x2 - 648 * x3 ** 2 + 864 * x3 - 5913)
    den = 5 * (2 * t + 15) * ((4 * x1 - 2 * x2 + 6 * x3 - 4) * t + 4 * x1 + 3 * x2 + 21 * x3 + 36)
    return -(A3 * t ** 3 + A2 * t ** 2 + A1 * t + A0) / den


def f8(x):
    x1, x2, x3 = x
    return (-68 + 8 * S6) + (-43 / 2 + 2 * S6) * x1 + (19 - 2 * S6) * x2 + (-29 + 4 * S6) * x3


def f9(x):
    x1, x2, x3 = x
    return x1 * (3 * x1 - x2 + 3) / (x1 - 2 * x2 + 6)


def f10(x):
    x1, x2, x3 = x
    bA = (2 * x3 + x2 - x1 - 1) / 5
    bB = (5 - 2 * x2 - x3) / 5
    bC = (2 * x1 - x2 - x3 + 2) / 5
    bD = (2 * x2 - x1 - 1) / 5
    r = S11 - S14
    return 7 * bA + 11 * bC - 3 * bD - (bA * r ** 2 + 14 * bB + bD) + (bA * r - S14 * bB - bD) ** 2


def w_star(x):
    x1, x2, x3 = x
    return (4 - x1 - x2) / 4, (7 * x1 - x2 - 4 * x3) / 20, (9 * x2 - 3 * x1 - 4 * x3) / 20


def cav1(x):
    x1, x2, x3 = x
    return (77 * x1 ** 2 + 54 * x1 * x2 - 28 * x1 * x3 - 55 * x2 ** 2 + 132 * x2 * x3
            - 112 * x3 ** 2) / (16 * (2 * x1 - x2 + x3))


def cav2(x):
    w1, w2, w3 = w_star(x)
    return -(1 - 2 * w1 - 18 * w2 - 12 * w3 + (w1 + S7 * w2 + S2 * w3) ** 2)


def cav3(x):
    mu, w2, w3 = w_star(x)
    return -(1 - mu - 18 * w2 - 12 * w3 + (S7 * w2 + S2 * w3) ** 2 / (1 - mu))


G112 = np.array([1 / 10, 1 / 20, 2 / 25])


def T112(x):
    return np.asarray(x) / (np.asarray(x) @ G112 + 1)


def fprime(xp):                     # f'(x') = x1' x2' / (1 - g.x'), vectorized
    xp = np.asarray(xp, float)
    return xp[..., 0] * xp[..., 1] / (1 - xp @ G112)


def f112(xp):
    x1, x2, x3 = xp
    L = S3 / 5 * (x1 + 2 * x2 - 2 * x3) + (x1 - 3 * x2 + 8 * x3) / 10
    return L * L / (1 - np.asarray(xp) @ G112)


def f121(x):
    x1, x2, x3 = x
    return (9 * x1 ** 2 + 4 * x1 * x2 - 12 * x1 * x3 + 7 * x1 + 9 * x2 ** 2 - 12 * x2 * x3 + 7 * x2
            + 11 * x3 ** 2 - 21 * x3) / (x1 + x2 - 3 * x3 + 7)


def f122(x):
    x1, x2, x3 = x
    return (math.sqrt((x1 - 2 * x3 + 3) ** 2 + x2 ** 2) + S3 * x3) ** 2 - 6 * x1 - 9


def f123(x):
    x1, x2, x3 = x
    N = (x1 ** 3 - x1 ** 2 * x2 + x1 * x2 ** 2 - x2 ** 3 + 3 * (x1 ** 2 + x2 ** 2)
         + (2 * S2 - 4) * (x1 ** 2 + x2 ** 2) * x3 + (4 - 2 * S2) * x1 * x2 * x3
         + (9 - 6 * S2) * x1 * x3 ** 2 + (6 * S2 - 9) * x2 * x3 ** 2 + (6 * S2 - 12) * (x1 - x2) * x3
         + (7 * S2 - 10) * x3 ** 3 + (27 - 18 * S2) * x3 ** 2 + (9 * S2 - 18) * x3)
    return N / (x1 - x2 - (2 - S2) * x3 + 3)


# Each case: (row label, example, domain, function for the LP, sign, [(cell, formula), ...])
# sign = -1 means: the LP computes (-f)** and the formula is for cav f = -(-f)**.
CASES = [
    ("1. Flat", r"tetrahedron E, $x_1x_2+x_2x_3+x_1x_3$", tetE, SYM, 1,
     [(cell('V1', 'V2', 'V3', 'V4'), f1)]),
    ("2. Edge with vertices", r"tetrahedron A, $x_1x_2$", tetA, X1X2, 1,
     [(cell('E14', 'V2', 'V3'), f2)]),
    ("3. Two skew edges", r"tetrahedron C, $x_1x_2$", tetC, X1X2, 1,
     [(cell('E13', 'E24'), f3)]),
    ("4. Star", r"tetrahedron A, $x_1x_2$", tetA, X1X2, 1,
     [(cell('E12', 'E13', 'E14'), f4)]),
    ("5. Parallel edges, $V_5$ / $V_6$", r"octahedron, $x_1x_2$", octa, X1X2, 1,
     [(cell('E14', 'E23', 'V5'), f5a), (cell('E14', 'E23', 'V6'), f5b)]),
    ("6. Skew edges, cubic", r"octahedron, $x_1x_2+x_2x_3+x_1x_3$", octa, SYM, 1,
     [(cell('E26', 'E35', 'V4'), f6)]),
    ("7. Skew edges, quartic", r"7-vertex polytope, $x_1x_2$", p7, X1X2, 1,
     [(cell('E16', 'E23', 'V4'), f7)]),
    ("8. Flat with edge point", r"8-vertex polytope (Section~\ref{sec:flatedge})", p8, F8, 1,
     [(cell('E14', 'V3', 'V7', 'V8'), f8)]),
    ("9. Adjacent edges with a vertex", r"tetrahedron C, $x_1x_2$", tetC, X1X2, 1,
     [(cell('E12', 'E24', 'V3'), f9)]),
    ("10. Path of three edges", r"tetrahedron C, $x_1x_2+x_2x_3+x_1x_3$", tetC, SYM, 1,
     [(cell('E14', 'E12', 'E23'), f10)]),
    ("11.1 Concave (3 cells)", r"tetrahedron A, $x_1^2+x_2^2-x_3^2$", tetA, SADDLE.neg(), -1,
     [(cell('E24', 'V1', 'V3'), cav1), (cell('E14', 'E24', 'E34'), cav2),
      (cell('E24', 'E34', 'V1'), cav3)]),
    ("11.2 Quadratic / linear", r"image of tetrahedron A", [T112(v) for v in tetA], Generic(fprime), 1,
     [(cell('E12', 'E13', 'E14'), f112)]),
    ("12.1 Face with a vertex", r"tetrahedron F, $x_1^2+x_2^2-x_3^2$", tetF, SADDLE, 1,
     [(cell('F123', 'V4'), f121)]),
    ("12.2 Face with an edge", r"Prop.~5 polytope", p5, SADDLE, 1,
     [(cell('F123', 'E45'), f122)]),
    ("12.3 Two faces", r"Prop.~5 polytope", p5, SADDLE, 1,
     [(cell('F123', 'F345'), f123)]),
]


def fmt_label(lbl):
    return lbl[0] + ''.join(str(i) for i in lbl[1:])


def run_case(case, n_points, rng, budget_factor=60):
    name, example, V, f, sign, cells = case
    poly = Polytope(V)
    env = Envelope(poly, f)
    results = []
    for cl, formula in cells:
        missing = [l for l in cl if l[0] == 'F' and l not in {fl for fl, _ in poly.faces}]
        if missing:
            raise ValueError(f"{name}: {missing} is not a face of the domain")
        errs, found, tried, failed = [], [], 0, 0
        pool = list(poly.sample(rng, 200))
        while len(errs) < n_points and tried < budget_factor * n_points:
            if found and rng.random() < 0.7:      # explore near points already in the cell
                base = found[rng.integers(len(found))]
                x = base + rng.normal(scale=0.05 * np.ptp(poly.V, axis=0).max(), size=3)
                if not poly.inside(x):
                    continue
            elif pool:
                x = pool.pop()
            else:
                x = poly.sample(rng, 1)[0]
            tried += 1
            try:
                val, active = env.solve(x)
            except RuntimeError:
                failed += 1
                continue
            if active != cl:
                continue
            found.append(x)
            errs.append(abs(formula(x) - sign * val))
        if failed:
            print(f'  note: LP failed at {failed} of {tried} points (skipped)')
        results.append((cl, len(errs), max(errs) if errs else float('nan'), tried))
    return results


def spot_checks():
    """The numerical values printed in the paper."""
    rows = []
    x = np.array([1.41, 1.67, 0.89])
    claimed = (168279 + 33666 * S14 - 19344 * S11 + 66352 * math.sqrt(154)) / 250000
    rows.append(("Sec. 10 value at (1.41,1.67,0.89)", f10(x), claimed, 4.21398))
    v = f122(np.array([0, 0, 0.6]))
    rows.append(("Sec. 12.2 value at (0,0,3/5)", v, (-117 + 54 * S3) / 25, None))
    # Section 8: volume of the tetrahedron V3, V7, V8, contact point
    V = np.array(p8, float)
    cpt = V[0] + S6 / 3 * (V[3] - V[0])
    vol = abs(np.linalg.det(np.array([V[6] - V[2], V[7] - V[2], cpt - V[2]]))) / 6
    rows.append(("Sec. 8 cell volume", vol, 0.272, None))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--points', type=int, default=40, help='test points per cell (default 40)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--latex', action='store_true', help='also print the LaTeX table rows')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rows = []
    print(f"{'cell type':34s} {'cell (active faces)':22s} {'points':>6s} {'tried':>6s} {'max |f** - LP|':>15s}  time")
    for case in CASES:
        t0 = time.time()
        res = run_case(case, args.points, rng)
        for cl, n, err, tried in res:
            print(f"{case[0]:34s} {' '.join(sorted(map(fmt_label, cl))):22s} {n:6d} {tried:6d} {err:15.2e}  {time.time() - t0:5.1f}s")
            sys.stdout.flush()
        rows.append((case, res))

    print("\nSpot checks of numbers printed in the paper:")
    for name, got, claimed, approx in spot_checks():
        extra = f"   (paper: ~{approx})" if approx is not None else ""
        print(f"  {name:38s} formula {got:.10f}   paper {claimed:.10f}{extra}")

    if args.latex:
        print("\n% LaTeX rows for Table 5")
        for case, res in rows:
            pts = ' / '.join(str(n) for _, n, _, _ in res) if len(res) == 2 else str(sum(n for _, n, _, _ in res))
            errs = [e for _, _, e, _ in res]
            ers = ' / '.join(latex_sci(e) for e in errs) if len(res) == 2 else latex_sci(max(errs))
            print(f"{case[0]} & {case[1]} & {pts} & {ers}\\\\")


def latex_sci(e):
    if not np.isfinite(e):
        return '--'
    if e == 0:
        return '$0$'
    m, ex = f"{e:.1e}".split('e')
    return f"${m}\\cdot10^{{{int(ex)}}}$"


if __name__ == '__main__':
    main()
