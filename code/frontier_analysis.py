"""Reliability frontiers, Sobol indices and tail importance from a fitted surrogate.

All functions work on a surrogate of ln Kp*(Kd) whose features are built by
``features(U, rvs)``; ``rvs`` lists the random variables in the order of the
columns of U (standard normal space).
"""
import numpy as np
from scipy.stats import norm


def feat_z(U, rvs):
    """Per-variable coordinate: ln(x/x_nom) for lognormal, x/x_nom - 1 otherwise."""
    cols = []
    for i, rv in enumerate(rvs):
        f = rv.x_factor(U[:, i])
        cols.append(np.log(f) if rv.dist == "lognormal" else f - 1.0)
    return np.column_stack(cols)


def features(U, rvs):
    Z = feat_z(U, rvs)
    n = Z.shape[1]
    cols = [np.ones(len(Z))] + [Z[:, i] for i in range(n)]
    for i in range(n):
        for j in range(i, n):
            cols.append(Z[:, i] * Z[:, j])
    return np.column_stack(cols)


def fit(U, K, rvs):
    X = features(U, rvs)
    coef = np.full((X.shape[1], K.shape[1]), np.nan)
    for j in range(K.shape[1]):
        ok = np.isfinite(K[:, j])
        if ok.sum() > X.shape[1] + 5:
            coef[:, j], *_ = np.linalg.lstsq(X[ok], np.log(K[ok, j]), rcond=None)
    return coef


def predict_log(coef, U, rvs):
    return features(U, rvs) @ coef


def sample(coef, rvs, n, seed=7, chunk=200000, return_u=False):
    rng = np.random.default_rng(seed)
    Y, Us = [], []
    for k in range(0, n, chunk):
        U = rng.standard_normal((min(chunk, n - k), len(rvs)))
        Y.append(predict_log(coef, U, rvs))
        if return_u:
            Us.append(U.astype(np.float32))
    Y = np.vstack(Y)
    return (Y, np.vstack(Us)) if return_u else Y


def frontier(Ylog, betas):
    """Kp at the target reliability index: quantile of Kp* at Phi(-beta)."""
    return np.exp(np.array([np.quantile(Ylog, norm.cdf(-b), axis=0) for b in betas]))


def pf_at(Ylog, kp, j):
    """Failure probability of the gain Kp on row j: Pr[Kp* <= Kp]."""
    return float(np.mean(Ylog[:, j] <= np.log(kp)))


def tail_alpha(Ylog, U, beta):
    """Normalised conditional mean of u in the failure tail at the beta frontier (one row per Kd)."""
    q = np.quantile(Ylog, norm.cdf(-beta), axis=0)
    A = np.zeros((Ylog.shape[1], U.shape[1]))
    for j in range(Ylog.shape[1]):
        m = U[Ylog[:, j] <= q[j]].mean(axis=0)
        A[j] = m / np.linalg.norm(m)
    return A


def sobol_first(coef, rvs, n=100000, seed=3):
    """First-order Sobol indices of ln Kp* per row (Saltelli 2010 estimator)."""
    rng = np.random.default_rng(seed)
    d = len(rvs)
    A = rng.standard_normal((n, d))
    B = rng.standard_normal((n, d))
    yA = predict_log(coef, A, rvs)
    yB = predict_log(coef, B, rvs)
    mu = np.mean(np.vstack([yA, yB]), axis=0)      # centring removes the large mean of ln Kp*
    yA, yB = yA - mu, yB - mu
    var = np.var(np.vstack([yA, yB]), axis=0)
    S = np.zeros((d, coef.shape[1]))
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        yABi = predict_log(coef, ABi, rvs) - mu
        S[i] = np.mean(yB * (yABi - yA), axis=0) / var
    return S
