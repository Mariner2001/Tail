"""Directional tail conditional function (DTCF) along the alpha-diagonal t -> t^alpha.

t^alpha has coordinates t where alpha_i = -1 and 1 - t where alpha_i = +1, so every marginal
event {alpha_i U_i > alpha_i t^alpha_i} has probability t and t -> 0 approaches the vertex of
[0,1]^d selected by alpha.
"""
import math
import numpy as np
from scipy import optimize

FAMILIES = ("Clayton", "Frank", "Gumbel")

# ---------------------------------------------------------------- Archimedean theory
def gens(family, th):
    """generator phi and its inverse psi (paper's parametrisation)."""
    if family == "Clayton":
        phi = lambda t: (np.power(t, -th) - 1.0) / th
        psi = lambda s: np.power(1.0 + th * s, -1.0 / th)
    elif family == "Gumbel":
        phi = lambda t: np.power(-np.log(t), th)
        psi = lambda s: np.exp(-np.power(s, 1.0 / th))
    elif family == "Frank":
        phi = lambda t: np.log1p(-np.exp(-th)) - np.log1p(-np.exp(-th * t))
        psi = lambda s: -np.log(-np.expm1(-s) + np.exp(-s - th)) / th
    else:
        raise ValueError(family)
    return phi, psi

def orthant_arch(family, th, nI, nJ, a, b):
    """P[U_i < a on nI coordinates and U_j > b on nJ coordinates], exchangeable Archimedean copula."""
    phi, psi = gens(family, th)
    tot = 0.0
    for i in range(nJ + 1):
        val = 1.0 if (nI == 0 and i == 0) else psi(nI * phi(a) + i * phi(b))
        tot = tot + (-1) ** i * math.comb(nJ, i) * val
    return tot

def beta_dir(family, th, alpha):
    """partial directional Blomqvist beta (Definition def:betagen of the paper)."""
    d = len(alpha); nI = sum(a == -1 for a in alpha); nJ = d - nI
    return (2 ** d * orthant_arch(family, th, nI, nJ, 0.5, 0.5) - 1) / (2 ** (d - 1) - 1)

BOUNDS = {"Clayton": (1e-6, 100.0), "Gumbel": (1.0 + 1e-9, 100.0), "Frank": (1e-6, 150.0)}
def calibrate(family, alpha, target):
    lo, hi = BOUNDS[family]
    return optimize.brentq(lambda th: beta_dir(family, th, alpha) - target, lo, hi, xtol=1e-12)

def dtcf_arch_path(family, th, alpha, Jh, t):
    """lambda_alpha^{I_h|J_h}(t^alpha) for an exchangeable Archimedean copula (Jh: 0-based indices)."""
    t = np.asarray(t, float)
    nI = sum(a == -1 for a in alpha); nJ = len(alpha) - nI
    hI = sum(alpha[i] == -1 for i in Jh); hJ = len(Jh) - hI
    return orthant_arch(family, th, nI, nJ, t, 1 - t) / orthant_arch(family, th, hI, hJ, t, 1 - t)

# ---------------------------------------------------------------- Marshall-Olkin samplers
def r_posstable(a, size, rng):
    """positive stable S with E[exp(-sS)] = exp(-s^a), 0 < a <= 1 (Chambers-Mallows-Stuck / Kanter)."""
    if a >= 1.0:
        return np.ones(size)
    u = rng.uniform(0.0, np.pi, size); w = rng.exponential(1.0, size)
    return np.sin(a * u) / np.sin(u) ** (1.0 / a) * (np.sin((1.0 - a) * u) / w) ** ((1.0 - a) / a)

def r_arch(family, th, n, d, rng):
    """n draws from the d-dimensional Archimedean copula (Marshall-Olkin frailty algorithm)."""
    e = rng.exponential(1.0, (n, d))
    if family == "Clayton":
        v = rng.gamma(1.0 / th, 1.0, (n, 1))
        return (1.0 + e / v) ** (-1.0 / th)                      # LT of Gamma(1/th, 1)
    if family == "Gumbel":
        v = r_posstable(1.0 / th, (n, 1), rng)
        return np.exp(-(e / v) ** (1.0 / th))
    if family == "Frank":
        p = -np.expm1(-th)
        v = rng.logseries(p, (n, 1)).astype(float)
        x = e / v
        return -np.log(np.exp(-th) - p * np.expm1(-x)) / th     # -(1/th) log(1 - p e^{-x}), stable
    raise ValueError(family)

def r_gumbel2(th, n, rng):
    return r_arch("Gumbel", th, n, 2, rng)

def r_example1(th, n, rng, version):
    """(U1,U3) Gumbel(th); version 'a': U2 independent, version 'b': U2 = 1 - U3."""
    g = r_gumbel2(th, n, rng)
    u2 = rng.uniform(size=n) if version == "a" else 1.0 - g[:, 1]
    return np.column_stack([g[:, 0], u2, g[:, 1]])

def r_example2(p, n, rng):
    """mixture p*C^(b) + (1-p)*C^(a): C^(b) copula of (1-U,U,U), C^(a) = u1*M(u2,u3)."""
    u = rng.uniform(size=n); b = rng.uniform(size=n) < p
    u1 = np.where(b, 1.0 - u, rng.uniform(size=n))
    return np.column_stack([u1, u, u])

# ---------------------------------------------------------------- rank-based estimator (equation eq:est)
def alpha_tail_scores(X, alpha):
    """W_ij = R_ij/(n+1) if alpha_i = -1 and (n+1-R_ij)/(n+1) if alpha_i = +1, so that the event
    alpha_i R_ij/(n+1) > alpha_i t^alpha_i of estimator eq:est is W_ij < t."""
    n = X.shape[0]
    R = X.argsort(0).argsort(0) + 1
    a = np.asarray(alpha)
    return np.where(a == -1, R, n + 1 - R) / (n + 1.0)

def dtcf_hat_path(X, alpha, Jh, tgrid):
    """estimator eq:est evaluated at t^alpha for every t in tgrid; NaN where the denominator is 0."""
    W = alpha_tail_scores(X, alpha)
    allw = np.sort(W.max(1)); jhw = np.sort(W[:, list(Jh)].max(1))
    num = np.searchsorted(allw, tgrid, side="left")      # #{j : W_ij < t for all i}
    den = np.searchsorted(jhw, tgrid, side="left")       # #{j : W_ij < t for i in J_h}
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1), np.nan), num, den
