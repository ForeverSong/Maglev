"""Sampling uncertainty of the pooled frontiers of the double loop, by bootstrap over the guideway samples.

Usage:  python bootstrap_double_loop.py <results dir> [n_boot] [seed]
Input:  <results>/frontier_double_loop_v080.npz (analyse_double_loop.py), which holds for every guideway
        sample g the conditional quantiles of Kp* at Phi(-beta), beta = 0..4.
Output: <results>/double_loop_bootstrap_v080.npz with rows, rec (pooled beta = 2, 3 frontiers reconstructed
        from the conditional quantiles), lo, hi (5 % and 95 % bootstrap quantiles), half_width (relative).

The pooled distribution function is the mean of the conditional ones, F(x) = mean_g F_g(x). Each F_g is
reconstructed in its lower tail from the five conditional quantiles by interpolating beta_g against ln x
(linear extrapolation outside), F_g = Phi(-beta_g). The pooled quantile is then found by inverting F. The
guideway samples are resampled with replacement and the pooled quantiles recomputed.
"""
import sys, os
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
from scipy.stats import norm


def pooled_from(cond, bet, idx, j, targets):
    lx = np.log(cond[idx, :, j])
    grid = np.linspace(lx.min() - 0.3, lx.max(), 1500)
    F = np.empty((len(idx), len(grid)))
    for i in range(len(idx)):
        xs, bs = lx[i][::-1], bet[::-1]
        b = np.interp(grid, xs, bs)
        lo = grid < xs[0]
        b[lo] = bs[0] + (bs[1] - bs[0]) / (xs[1] - xs[0]) * (grid[lo] - xs[0])
        hi = grid > xs[-1]
        b[hi] = bs[-1] - (grid[hi] - xs[-1]) / max(xs[-1] - xs[-2], 1e-9) * (bs[-2] - bs[-1])
        F[i] = norm.cdf(-b)
    return np.exp(np.interp(norm.cdf(-np.asarray(targets)), F.mean(axis=0), grid))


def main(tmp, n_boot=300, seed=1):
    D = np.load(results.path(tmp, "frontier_double_loop_v080"))
    cond, bet, KDF = D["cond"], np.asarray(D["betas"], float), D["KDF"]
    rows = np.where(D["valid"].astype(bool))[0]
    G = cond.shape[0]
    targets = [2.0, 3.0]
    rec = np.array([pooled_from(cond, bet, np.arange(G), j, targets) for j in rows])
    rs = np.random.default_rng(seed)
    boot = np.empty((n_boot, len(rows), len(targets)))
    for b in range(n_boot):
        idx = rs.integers(0, G, G)
        boot[b] = np.array([pooled_from(cond, bet, idx, j, targets) for j in rows])
    lo, hi = np.quantile(boot, [0.05, 0.95], axis=0)
    hw = (hi - lo) / 2 / rec
    np.savez(results.path(tmp, "double_loop_bootstrap_v080"), KDF=KDF[rows], targets=targets, rec=rec, lo=lo, hi=hi,
             half_width=hw, n_boot=n_boot, n_guideway=G)
    i3 = targets.index(3.0)
    d = rec[:, i3] / D["pooled"][list(D["betas"]).index(3.0), rows] - 1
    print("%d guideway samples, %d bootstrap replicates" % (G, n_boot))
    print("reconstructed vs direct pooled beta=3 frontier: %+.2f%% .. %+.2f%%" % (100 * d.min(), 100 * d.max()))
    print("90%% half-width of the beta=3 frontier: median %.1f%%, max %.1f%%" % (100 * np.median(hw[:, i3]), 100 * hw[:, i3].max()))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 300, int(a[3]) if len(a) > 3 else 1)
