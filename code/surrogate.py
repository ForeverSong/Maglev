"""Quadratic response surface of the boundary position Kp*(Kd) in the vehicle-level variables.

Because failure on a Kd row is the event Kp >= Kp*(Kd, X), the failure
probability of a gain point is the distribution function of the random boundary
position,  P_f(Kp, Kd) = Pr[Kp*(Kd, X) <= Kp],  and the reliability frontier for
a target beta is its quantile at Phi(-beta).  Kp* is evaluated with the Hill
classifier on a space-filling design, fitted row by row with a full quadratic
polynomial in the relative deviations of the variables, and the distribution of
Kp* is then sampled from the fit.
"""
import os, sys
import numpy as np
from scipy.stats import norm, qmc

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import reliability as rl


def design(n, rvs=rl.VEHICLE, umax=4.0, seed=1):
    """Latin-hypercube design in standard normal space, |u| <= umax per coordinate."""
    s = qmc.LatinHypercube(d=len(rvs), seed=seed).random(n)
    lo, hi = norm.cdf(-umax), norm.cdf(umax)
    return norm.ppf(lo + (hi - lo) * s)


def features(U, rvs=rl.VEHICLE):
    """Relative deviations z_i = x_i/x_nom - 1 and their quadratic terms."""
    Z = np.column_stack([rv.x_factor(U[:, i]) - 1.0 for i, rv in enumerate(rvs)])
    cols = [np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])]
    for i in range(Z.shape[1]):
        for j in range(i, Z.shape[1]):
            cols.append(Z[:, i] * Z[:, j])
    return np.column_stack(cols)


def evaluate(tab, U, kd_values, rvs=rl.VEHICLE):
    K = np.zeros((len(U), len(kd_values)))
    F = np.zeros_like(K)
    for s, u in enumerate(U):
        K[s], F[s] = rl.boundary(tab, rl.vehicle_params(u, rvs=rvs), kd_values)
    return K, F


def fit(U, K, rvs=rl.VEHICLE):
    X = features(U, rvs)
    coef = np.full((X.shape[1], K.shape[1]), np.nan)
    for j in range(K.shape[1]):
        ok = np.isfinite(K[:, j])
        if ok.sum() > X.shape[1] + 5:
            coef[:, j], *_ = np.linalg.lstsq(X[ok], np.log(K[ok, j]), rcond=None)
    return coef


def predict(coef, U, rvs=rl.VEHICLE):
    return np.exp(features(U, rvs) @ coef)


def sample_boundary(coef, n, seed=7, rvs=rl.VEHICLE, chunk=500000):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(0, n, chunk):
        out.append(predict(coef, rng.standard_normal((min(chunk, n - k), len(rvs))), rvs))
    return np.vstack(out)


def frontier(samples, betas):
    """Quantiles of the boundary position at Phi(-beta), one row per beta."""
    return np.array([np.nanquantile(samples, norm.cdf(-b), axis=0) for b in betas])
