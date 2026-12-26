"""Sensitivity of the pooled frontiers to the assumed scatter of the guideway-level variables,
by importance reweighting of the existing guideway samples (no new compliance tables).

Usage:  python sensitivity_reweight.py <results dir>
Input:  <results>/frontier_double_loop_v080.npz, frontier_vehicle_v080.npz
Output: <results>/sensitivity_reweight_v080.npz and a printed table.

The guideway samples were drawn from the distributions of the random-variable table.  For another coefficient of variation
of one variable, each sample g is given the weight w_g = f_new(x_g) / f_old(x_g) (ratio of the densities of
its factor), and the pooled distribution function becomes  F(x) = sum_g w_g F_g(x) / sum_g w_g,  with the
conditional distribution functions F_g reconstructed from their quantiles as in bootstrap_double_loop.py.
The effective sample size (sum w)^2 / sum w^2 is reported; a wider distribution than the sampled one
quickly loses effective samples, so only moderate increases are evaluated this way.

Also printed: the frontier that meets beta for 95 % of the guideways (5 % quantile over the guideway
samples of the conditional frontier).
"""
import sys, os, math
import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import reliability as rl

CASES = [("ks", c) for c in (0.15, 0.20, 0.25, 0.30)] + [("zeta", c) for c in (0.20, 0.30, 0.40, 0.50)] + \
        [("rhoA", c) for c in (0.03, 0.04, 0.05, 0.06)]


def log_density(rv, cov, x):
    """Log density of the factor x for the distribution family of rv with coefficient of variation cov."""
    if rv.dist == "lognormal":
        s = math.sqrt(math.log(1.0 + cov ** 2))
        return norm.logpdf((np.log(x) + 0.5 * s * s) / s) - np.log(s * x)
    if rv.dist == "normal":
        return norm.logpdf((x - 1.0) / cov) - np.log(cov)
    raise ValueError(rv.dist)


def weighted_quantiles(cond, bet, w, j, targets):
    lx = np.log(cond[:, :, j])
    grid = np.linspace(lx.min() - 0.3, lx.max(), 1500)
    F = np.empty((len(w), len(grid)))
    for i in range(len(w)):
        xs, bs = lx[i][::-1], bet[::-1]
        b = np.interp(grid, xs, bs)
        lo = grid < xs[0]
        b[lo] = bs[0] + (bs[1] - bs[0]) / (xs[1] - xs[0]) * (grid[lo] - xs[0])
        hi = grid > xs[-1]
        b[hi] = bs[-1] - (grid[hi] - xs[-1]) / max(xs[-1] - xs[-2], 1e-9) * (bs[-2] - bs[-1])
        F[i] = norm.cdf(-b)
    Fp = (w[:, None] * F).sum(axis=0) / w.sum()
    return np.exp(np.interp(norm.cdf(-np.asarray(targets)), Fp, grid))


def main(tmp):
    D = np.load(results.path(tmp, "frontier_double_loop_v080"))
    V = np.load(results.path(tmp, "frontier_vehicle_v080"))
    cond, bet, KDF = D["cond"], np.asarray(D["betas"], float), D["KDF"]
    ok = D["valid"].astype(bool) & V["valid"].astype(bool)
    rows = np.where(ok)[0]
    nom = np.exp(V["coef"][0])
    names = [rv.name for rv in rl.GUIDEWAY]
    out = dict(KDF=KDF[rows])
    print("variable  CoV   ESS   margin beta=2 (median, range)   margin beta=3 (median, range)")
    for name, cov in CASES:
        k = names.index(name)
        rv = rl.GUIDEWAY[k]
        x = D["factors"][:, k]
        w = np.exp(log_density(rv, cov, x) - log_density(rv, rv.cov, x))
        ess = w.sum() ** 2 / (w ** 2).sum()
        q = np.array([weighted_quantiles(cond, bet, w, j, [2.0, 3.0]) for j in rows])
        m = 1.0 - q / nom[rows, None]
        out["%s_%.2f" % (name, cov)] = q
        print("%-8s %.2f  %4.0f   %4.1f%% (%4.1f-%4.1f)            %4.1f%% (%4.1f-%4.1f)" % (
            name, cov, ess, 100 * np.median(m[:, 0]), 100 * m[:, 0].min(), 100 * m[:, 0].max(),
            100 * np.median(m[:, 1]), 100 * m[:, 1].min(), 100 * m[:, 1].max()))
    # frontier that meets beta for 95 % of the guideways
    betas = list(D["betas"])
    for b in (2.0, 3.0, 4.0):
        c = cond[:, betas.index(b), :][:, rows]
        q05 = np.quantile(c, 0.05, axis=0)
        m = 1.0 - q05 / nom[rows]
        out["conf95_beta%d" % b] = q05
        print("beta=%g for 95%% of the guideways: margin %.1f-%.1f%% (median %.1f%%)" % (b, 100 * m.min(), 100 * m.max(), 100 * np.median(m)))
        mm = 1.0 - np.median(c, axis=0) / nom[rows]
        print("   median guideway: margin %.1f-%.1f%% (median %.1f%%)" % (100 * mm.min(), 100 * mm.max(), 100 * np.median(mm)))
    np.savez(results.path(tmp, "sensitivity_reweight_v080"), **out)


if __name__ == "__main__":
    main(sys.argv[1])
