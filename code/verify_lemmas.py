"""Numerical check of the two lemmas added to the catalog.

Lemma 1 (common point): if the active faces are vertices W_j and faces F_k of
one quadratic f whose affine hulls pass through a common point P, with the
vectors W_j - P and the spaces L_k forming a direct sum R^3, then

  f**(x) = sum_j mu_j f(W_j) + (1 - sum_j mu_j) f(P) + grad f(P).sum_k Y_k
           + (sum_k sqrt(q_k))^2 / (1 - sum_j mu_j),     q_k = 1/2 Y_k^T Q Y_k,

where x - P = sum_j mu_j (W_j - P) + sum_k Y_k.

Proposition 2 (path A-B-C-D of three edges of one quadratic):

  f**(x) = sum_v b_v f(v) - [b_A r1^2 + b_C r2^2 + b_D (r3 - r2)^2] + sigma^2,
  sigma  = b_A r1 + (b_C + b_D) r2 - b_D r3.

Each lemma formula is compared with the LP envelope (lp_check.py) on the cells
of the catalog examples, and with the catalog's own formula.
"""
import numpy as np
from scipy.optimize import minimize_scalar
import lp_check as L


def common_point(f, P, verts, spaces):
    """Build the Lemma 1 formula. spaces: list of (n x dim) basis matrices."""
    P = np.array(P, float)
    W = [np.array(w, float) for w in verts]
    cols = [w - P for w in W] + [B[:, i] for B in spaces for i in range(B.shape[1])]
    M = np.column_stack(cols)
    assert M.shape == (3, 3) and abs(np.linalg.det(M)) > 1e-12, "not a direct sum"
    Minv = np.linalg.inv(M)
    g = 2 * f.A @ P + f.b
    Q = 2 * f.A

    def F(x):
        c = Minv @ (np.asarray(x) - P)
        mu = c[:len(W)]
        rest, k, val = c[len(W):], 0, 0.0
        roots, lin = 0.0, 0.0
        for B in spaces:
            Y = B @ rest[k:k + B.shape[1]]
            k += B.shape[1]
            q = 0.5 * Y @ Q @ Y
            assert q >= -1e-12, "Q not positive on L_k"
            roots += np.sqrt(max(q, 0))
            lin += g @ Y
        m = 1 - mu.sum()
        return sum(mu[j] * f(W[j]) for j in range(len(W))) + m * f(P) + lin + roots ** 2 / m
    return F


def path(f, A, B, C, D):
    V = [np.array(v, float) for v in (A, B, C, D)]
    al = lambda u, v: (v - u) @ f.A @ (v - u)
    r1, r2, r3 = np.sqrt(al(V[0], V[1])), np.sqrt(al(V[1], V[2])), np.sqrt(al(V[2], V[3]))
    Minv = np.linalg.inv(np.vstack([np.ones(4), np.column_stack(V)]))
    fv = [f(v) for v in V]

    def F(x):
        bA, bB, bC, bD = Minv @ np.concatenate([[1.0], x])
        sig = bA * r1 + (bC + bD) * r2 - bD * r3
        return (bA * fv[0] + bB * fv[1] + bC * fv[2] + bD * fv[3]
                - (bA * r1 ** 2 + bC * r2 ** 2 + bD * (r3 - r2) ** 2) + sig ** 2)
    return F


def two_faces_reduction(f, P, e, B1, B2):
    """F+F of one quadratic: f** = f(P) + g.(x-P) + min_s (|Y1(s)|_Q + |Y2(s)|_Q)^2 (remark)."""
    P = np.array(P, float)
    Q, g = 2 * f.A, 2 * f.A @ P + f.b
    M = np.column_stack([B1[:, 0], e, B2[:, 0]])   # L1 = span(B1[:,0], e), L2 = span(e, B2[:,0])
    Minv = np.linalg.inv(M)

    def F(x):
        a, t, c = Minv @ (np.asarray(x) - P)
        Z1, Z2 = a * B1[:, 0], c * B2[:, 0]
        h = lambda s: (np.sqrt(0.5 * (Z1 + s * e) @ Q @ (Z1 + s * e))
                       + np.sqrt(0.5 * (Z2 + (t - s) * e) @ Q @ (Z2 + (t - s) * e)))
        r = minimize_scalar(h, bracket=(-1, 1), tol=1e-14)
        return f(P) + g @ (np.asarray(x) - P) + r.fun ** 2
    return F


tetA, tetC, tetE, tetF, p5 = L.tetA, L.tetC, L.tetE, L.tetF, L.p5
col = lambda *v: np.array(v, float).reshape(-1, 1)
V = lambda P, i: np.array(P[i - 1], float)

checks = [
    ("Sec 1  flat (P=V4, 3 vertices)", tetE, L.SYM, L.cell('V1', 'V2', 'V3', 'V4'), L.f1,
     common_point(L.SYM, tetE[3], tetE[:3], [])),
    ("Sec 2  edge + 2 vertices", tetA, L.X1X2, L.cell('E14', 'V2', 'V3'), L.f2,
     common_point(L.X1X2, tetA[0], [tetA[1], tetA[2]], [col(*(V(tetA, 4) - V(tetA, 1)))])),
    ("Sec 4  star", tetA, L.X1X2, L.cell('E12', 'E13', 'E14'), L.f4,
     common_point(L.X1X2, tetA[0], [], [col(*(V(tetA, k) - V(tetA, 1))) for k in (2, 3, 4)])),
    ("Sec 9  adjacent edges + vertex", tetC, L.X1X2, L.cell('E12', 'E24', 'V3'), L.f9,
     common_point(L.X1X2, tetC[1], [tetC[2]], [col(*(V(tetC, 1) - V(tetC, 2))), col(*(V(tetC, 4) - V(tetC, 2)))])),
    ("Sec 10 path V4-V1-V2-V3", tetC, L.SYM, L.cell('E14', 'E12', 'E23'), L.f10,
     path(L.SYM, tetC[3], tetC[0], tetC[1], tetC[2])),
    ("Sec 12.1 face + vertex", tetF, L.SADDLE, L.cell('F123', 'V4'), L.f121,
     common_point(L.SADDLE, tetF[0], [tetF[3]], [np.column_stack([V(tetF, 2) - V(tetF, 1), V(tetF, 3) - V(tetF, 1)])])),
    ("Sec 12.2 face + edge (P=(-3,0,0))", p5, L.SADDLE, L.cell('F123', 'E45'), L.f122,
     common_point(L.SADDLE, (-3, 0, 0), [], [np.array([[1., 0], [0, 1], [0, 0]]), col(2, 0, 1)])),
    ("Sec 12.3 two faces (reduction)", p5, L.SADDLE, L.cell('F123', 'F345'), L.f123,
     two_faces_reduction(L.SADDLE, p5[2], np.array([1., 1, 0]), col(1, 0, 0), col(0, -2, 1))),
    ("11.1 star of -f at V4", tetA, L.SADDLE.neg(), L.cell('E14', 'E24', 'E34'), lambda x: -L.cav2(x),
     common_point(L.SADDLE.neg(), tetA[3], [], [col(*(V(tetA, k) - V(tetA, 4))) for k in (1, 2, 3)])),
    ("11.1 adjacent of -f at V4 + V1", tetA, L.SADDLE.neg(), L.cell('E24', 'E34', 'V1'), lambda x: -L.cav3(x),
     common_point(L.SADDLE.neg(), tetA[3], [tetA[0]], [col(*(V(tetA, k) - V(tetA, 4))) for k in (2, 3)])),
]

if __name__ == '__main__':
    rng = np.random.default_rng(7)
    print(f"{'case':38s} {'pts':>4s} {'|lemma-LP|':>11s} {'|lemma-catalog|':>16s}")
    for name, dom, f, cl, cat, lem in checks:
        case = (name, '', dom, f, 1, [(cl, lem)])
        (_, n, err, _), = L.run_case(case, 25, rng)
        poly = L.Polytope(dom)
        pts = poly.sample(rng, 4000)
        env = L.Envelope(poly, f)
        d = 0.0
        # compare with catalog formula at the same kind of points
        k = 0
        for x in pts:
            v, act = env.solve(x)
            if act == cl:
                d = max(d, abs(lem(x) - cat(x)))
                k += 1
                if k == 25:
                    break
        print(f"{name:38s} {n:4d} {err:11.1e} {d:16.1e}")
