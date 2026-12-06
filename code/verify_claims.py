"""Numerical checks of the theoretical statements and values quoted in the revised paper.

Run:  python verify_claims.py      (needs numpy, scipy and dtcf_lib.py in the same folder)
"""
import sys, math, itertools, pathlib
import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dtcf_lib as L

def orthant(C, d, alpha, u, K=None):
    """P[cap_{i in K} (alpha_i U_i > alpha_i u_i)] by inclusion-exclusion (Proposition "prop: DTCF and C")."""
    K = list(range(d)) if K is None else list(K)
    I = [i for i in K if alpha[i] == -1]; J = [i for i in K if alpha[i] == 1]
    tot = 0.0
    for r in range(len(J) + 1):
        for S in itertools.combinations(J, r):
            w = [1.0] * d
            for i in I + list(S): w[i] = u[i]
            tot += (-1) ** r * C(w)
    return tot
def dtcf(C, d, alpha, Jh, u): return orthant(C, d, alpha, u) / orthant(C, d, alpha, u, K=Jh)
def tpath(alpha, t): return [t if a == -1 else 1 - t for a in alpha]
def CG(a, b, th): return 0.0 if min(a, b) <= 0 else math.exp(-(((-math.log(a)) ** th + (-math.log(b)) ** th) ** (1 / th)))

def main():
    print("Example 1 (theta = 2), alpha = (1,-1,1), I_h = {1,2}, J_h = {3}")
    Ca = lambda u: u[1] * CG(u[0], u[2], 2.0)
    Cb = lambda u: max(CG(u[0], u[2], 2.0) - CG(u[0], 1 - u[1], 2.0), 0.0)
    a = (1, -1, 1)
    for t in (1e-3, 1e-6):
        print(f"  t={t:g}: alpha-diagonal (a) {dtcf(Ca,3,a,[2],tpath(a,t)):.6f} (b) {dtcf(Cb,3,a,[2],tpath(a,t)):.6f}"
              f" | main diagonal, t -> 1: (a) {dtcf(Ca,3,a,[2],[1-t]*3):.6f} (b) {dtcf(Cb,3,a,[2],[1-t]*3):.6f}"
              f" | 2-2^(1/2) = {2-2**0.5:.6f}")
    print("Example 2, alpha = (1,-1,-1): alpha-diagonal p + (1-p) t; main diagonal -> 1")
    CMa = lambda u: u[0] * min(u[1], u[2]); CMb = lambda u: max(u[0] + min(u[1], u[2]) - 1, 0.0)
    a = (1, -1, -1)
    for p in (0.0, 0.5, 1.0):
        Cp = lambda u, p=p: p * CMb(u) + (1 - p) * CMa(u)
        print(f"  p={p}: t=1e-4: alpha-diagonal {dtcf(Cp,3,a,[2],tpath(a,1e-4)):.6f}, main diagonal {dtcf(Cp,3,a,[2],[1e-4]*3):.6f}")
    print("Example 3, Clayton theta = 1, alpha = (-1,1,-1,-1), I_h = {1,2,3}, J_h = {4}")
    Ccl = lambda u: 0.0 if min(u) <= 0 else (sum(x ** -1.0 for x in u) - 3) ** -1.0
    a = (-1, 1, -1, -1)
    for t in (0.1, 1e-2, 1e-4):
        closed = 1 / (3 - 2 * t) - (1 - t) / (3 - 5 * t + 3 * t * t)
        print(f"  t={t:g}: numeric {dtcf(Ccl,4,a,[3],tpath(a,t)):.6e} closed form {closed:.6e} | main diagonal {dtcf(Ccl,4,a,[3],[t]*4):.6f} (1/12 = {1/12:.6f})")
    print("Strict Archimedean: lambda(t^alpha) <= |phi'(1-t)|/|phi'(t)| (mixed alpha, |J_h| = 1)")
    dphi = {"Clayton": lambda t, th: -t ** (-th - 1),
            "Gumbel": lambda t, th: -th * (-math.log(t)) ** (th - 1) / t,
            "Frank": lambda t, th: -th * math.exp(-th * t) / (-math.expm1(-th * t))}
    a = (-1, 1, -1, 1)
    for fam, th in (("Clayton", 2.672), ("Frank", 6.057), ("Gumbel", 2.377)):
        for t in (0.3, 0.1, 0.01):
            lam = float(L.dtcf_arch_path(fam, th, a, [3], np.array([t]))[0])
            bnd = abs(dphi[fam](1 - t, th)) / abs(dphi[fam](t, th))
            print(f"  {fam:7s} t={t:<5g} lambda={lam:.3e} bound={bnd:.3e} ok={lam <= bnd + 1e-15}")
    print("Limits quoted for Figures 2-3")
    th = 6.721; print(f"  Fig 2(c) Clayton 3^(-1/theta) = {3 ** (-1 / th):.4f}; Gumbel t^(3^(1/theta)-1) at t=0.001: {0.001 ** (3 ** (1 / 5.216) - 1):.4f}")
    th = 2.324; print(f"  Fig 2(d) Gumbel 3 - 3*2^(1/theta) + 3^(1/theta) = {3 - 3 * 2 ** (1 / th) + 3 ** (1 / th):.4f}")
    th = 4.437; print(f"  Fig 3(b) Clayton 4^(-1/theta) = {4 ** (-1 / th):.4f}")
    th = 1.566; print(f"  Fig 3(a) Gumbel 4 - 6*2^(1/theta) + 4*3^(1/theta) - 4^(1/theta) = {4 - 6 * 2 ** (1 / th) + 4 * 3 ** (1 / th) - 4 ** (1 / th):.4f}")
    for fam, th, a in (("Clayton", 6.721, (-1, -1, -1)), ("Gumbel", 2.324, (1, 1, 1)), ("Clayton", 4.437, (-1, -1, -1, -1)), ("Gumbel", 1.566, (1, 1, 1, 1))):
        print(f"    check {fam} {a}: DTCF at t = 1e-7: {float(L.dtcf_arch_path(fam, th, a, [len(a) - 1], np.array([1e-7]))[0]):.4f}")
    print("d = 2: eps and eta in terms of the four directional coefficients (mixture aM + bW + cPi)")
    for (wa, wb, wc) in ((0.5, 0.5, 0.0), (0.2, 0.3, 0.5)):
        C = lambda u: wa * min(u) + wb * max(u[0] + u[1] - 1, 0) + wc * u[0] * u[1]
        t = 1e-7
        lam = {b: dtcf(C, 2, b, [1], tpath(b, t)) for b in ((-1, -1), (1, 1), (1, -1), (-1, 1))}
        Cbar = 1 - 2 * t + C([t, t])
        epsL = C([t, t]) / (1 - Cbar)
        etaL = (1 - Cbar - (C([t, 1 - t]) + C([1 - t, t]) - C([t, t]))) / (1 - C([1 - t, 1 - t]))
        print(f"  ({wa},{wb},{wc}): eps_L {epsL:.5f} vs {lam[(-1,-1)]/(2-lam[(-1,-1)]):.5f}; eta_L {etaL:.5f} vs {(lam[(1,-1)]+lam[(-1,1)])/(2-lam[(1,1)]):.5f}")
    print("Student t copula (nu = 4)")
    nu = 4
    lam2 = lambda r: 2 * stats.t.cdf(-math.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1)
    print(f"  d=2, rho=0.5: vertices 0,1: {lam2(0.5):.4f}; mixed vertices: {lam2(-0.5):.4f}; rho=0: {lam2(0.0):.4f}")
    xg, wg = np.polynomial.legendre.leggauss(80)
    def lam3(R):
        r1, r2, r12 = R[0][2], R[1][2], R[0][1]
        rho = (r12 - r1 * r2) / math.sqrt((1 - r1 ** 2) * (1 - r2 ** 2))
        c1, c2 = math.sqrt((nu + 1) / (1 - r1 ** 2)), math.sqrt((nu + 1) / (1 - r2 ** 2))
        mvt = stats.multivariate_t(loc=[0, 0], shape=[[1, rho], [rho, 1]], df=nu + 1)
        w = 0.5 * (xg + 1)
        return sum(0.5 * wi * mvt.cdf([c1 * (r1 - x ** (1 / nu)), c2 * (r2 - x ** (1 / nu))], maxpts=400000, random_state=1)
                   for x, wi in zip(w, wg))
    R = np.full((3, 3), 0.5); np.fill_diagonal(R, 1.0)
    for a in ((-1, -1, -1), (-1, -1, 1)):
        D = np.diag(a)
        print(f"  d=3, R_ij = 0.5, vertex of alpha={a}: lambda^(12|3) = {lam3(D @ R @ D):.4f}")
    print(f"  d=3, R = I: every vertex {lam3(np.eye(3)):.4f}")

if __name__ == "__main__":
    main()
