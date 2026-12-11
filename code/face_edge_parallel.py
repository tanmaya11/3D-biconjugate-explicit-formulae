"""Face + edge with the edge parallel to the plane of the face (Section 12.2):
  f**(x) = f(x) + 1/2 (1-lam)/lam * Q(w_perp),
  lam = n.(x-R)/n.(P-R)  (weight of the face),  w = x - R,
  w_perp = w - (d^T Q w / d^T Q d) d   (Q-orthogonal to the edge direction d).
Checked against the LP on a designed example and on a random-direction example."""
import numpy as np
import lp_check as L

def formula(f, P, n, R, d):
    P, n, R, d = [np.asarray(v, float) for v in (P, n, R, d)]
    Q = 2 * f.A
    def F(x):
        x = np.asarray(x, float)
        lam = n @ (x - R) / (n @ (P - R))
        w = x - R
        wp = w - (d @ Q @ w) / (d @ Q @ d) * d
        return f(x) + 0.5 * (1 - lam) / lam * (wp @ Q @ wp)
    return F

g = L.Quadratic(np.diag([1., 1, -1]))
rng = np.random.default_rng(2)
# Example: bottom triangle, top edge along x1 at height 3
V = [(-2, -1.5, 0), (2, -1.5, 0), (0, 2, 0), (-0.5, 0, 3), (0.5, 0, 3)]
cl = L.cell('F123', 'E45')
for name, F in [("general formula", formula(g, V[0], (0, 0, 1), V[3], (1, 0, 0))),
                ("x1^2 + 3x2^2/(3-x3) - 3x3", lambda x: x[0]**2 + 3*x[1]**2/(3 - x[2]) - 3*x[2])]:
    (_, k, err, tried), = L.run_case(('ex', '', V, g, 1, [(cl, F)]), 30, rng)
    print(f"{name:28s} points {k:3d} (of {tried} tried)  max error {err:.1e}")
# A less symmetric example: tilted quadratic, edge direction not along an axis
A = np.array([[1.0, 0.2, 0.1], [0.2, 0.7, -0.1], [0.1, -0.1, -1.0]])
f2 = L.Quadratic(A, (0.3, -0.2, 0.1))
V2 = [(-2.2, -1.4, 0), (2.1, -1.6, 0.2), (0.1, 2.3, -0.1), (-0.6, 0.1, 3.0)]
P0 = np.array(V2[0]); nrm = np.cross(np.subtract(V2[1], V2[0]), np.subtract(V2[2], V2[0]))
dd = np.cross(nrm, (0.3, 1.0, 0)); dd = dd / np.linalg.norm(dd)            # a direction in the face plane
V2.append(tuple(np.array(V2[3]) + 1.2 * dd))
(_, k, err, tried), = L.run_case(('ex2', '', V2, f2, 1, [(L.cell('F123', 'E45'), formula(f2, P0, nrm, V2[3], np.array(V2[4]) - np.array(V2[3])))]), 30, rng)
print(f"{'tilted example':28s} points {k:3d} (of {tried} tried)  max error {err:.1e}")
