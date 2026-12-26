"""Summarise the double-loop results (run_double_loop.py).

Usage:  python analyse_double_loop.py <results dir> [tag]
Input:  <results>/double_loop[_tag]/g_*.npz
Output: <results>/frontier_double_loop_v080[_tag].npz with
  KDF, valid               rows and the rows on which the vehicle-level surrogate is accurate
                           (held-out error < 1 % for at least 95 % of the guideway samples)
  betas, pooled            frontiers with all variables pooled (quantiles of the pooled samples)
  cond                     conditional frontiers, shape (n_guideway, n_beta, n_rows)
  factors                  guideway factors of each outer sample (ks, EI, rhoA, zeta, V)
  epistemic_share          Var_g(E[ln Kp* | g]) / Var(ln Kp*) per row
  switch_share             fraction of outer samples with a mechanism switch on the row
  smooth                   pooled frontiers from the regression-smoothed estimator (see below),
                           shape (n_beta, n_rows)
  share_vars, share        first-order variance shares of ln Kp* (guideway variables from the
                           linear model, "vehicle" = remaining vehicle-level variance)
  r2                       R^2 of the conditional mean of ln Kp* on the ln guideway factors

Regression-smoothed estimator: with few guideway samples the pooled beta = 3 quantile depends on
the few samples in the tail of the guideway distribution. The conditional mean of ln Kp* is
nearly linear in the ln guideway factors (R^2 about 0.97), so it is regressed on them, the
guideway factors are resampled from their distributions, and a vehicle-level residual drawn from
the pool of all guideway samples is added. This assumes that the shape of the vehicle-level
scatter does not depend on the guideway sample.
"""
import sys, os, glob
import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import reliability as rl


def smoothed(keep, lnF, betas, gw, n=2_000_000, seed=5):
    """Pooled frontiers and variance shares from the linear model of the conditional mean."""
    mu = keep.mean(axis=1)
    res = keep - mu[:, None, :]
    X = np.c_[np.ones(len(lnF)), lnF]
    B = np.linalg.lstsq(X, mu, rcond=None)[0]
    r2 = 1 - ((mu - X @ B) ** 2).sum(0) / ((mu - mu.mean(0)) ** 2).sum(0)
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, len(gw)))
    lnFs = np.column_stack([np.log(rv.x_factor(U[:, k])) for k, rv in enumerate(gw)])
    gi = rng.integers(0, keep.shape[0], n)
    vi = rng.integers(0, keep.shape[1], n)
    q = norm.cdf(-np.asarray(betas))
    out = np.empty((len(betas), keep.shape[2]))
    for j in range(keep.shape[2]):
        y = np.c_[np.ones(n), lnFs] @ B[:, j] + res[gi, vi, j]
        out[:, j] = np.exp(np.quantile(y, q))
    cov = np.cov(lnFs[:200000].T)
    vg = (np.c_[np.ones(200000), lnFs[:200000]] @ B).var(axis=0)
    vr = res.reshape(-1, keep.shape[2]).var(axis=0)
    share = np.array([B[1 + k] ** 2 * cov[k, k] / (vg + vr) for k in range(len(gw))] + [vr / (vg + vr)])
    return out, share, r2


def main(tmp, tag=""):
    suffix = "_" + tag if tag else ""
    files = sorted(glob.glob(os.path.join(tmp, "double_loop" + suffix, "g_*.npz")))
    if not files:
        raise SystemExit("no results in %s" % os.path.join(tmp, "double_loop" + suffix))
    D = [np.load(f) for f in files]
    mhw = np.array([float(d["m_half_width"]) if "m_half_width" in d.files else 0.135 for d in D])
    if np.ptp(mhw) > 1e-9:
        raise SystemExit("the folder mixes vehicle mass models: %s" % sorted(set(np.round(mhw, 5))))
    print("vehicle mass model in these results: uniform, half width %.5f" % mhw[0])
    spec = str(D[0]["cov_spec"]) if "cov_spec" in D[0].files else ""
    from run_double_loop import guideway_rvs
    gw = guideway_rvs(spec)
    KDF, betas = D[0]["KDF"], list(D[0]["betas"])
    cond = np.stack([d["frontier"] for d in D])
    err = np.stack([d["err"] for d in D])
    switch = np.stack([d["switch"] for d in D])
    keep_g = np.stack([d["keep"].astype(float) for d in D])
    keep = keep_g.reshape(-1, keep_g.shape[2])
    factors = np.stack([d["factors"] for d in D])
    valid = (np.mean(err < 0.01, axis=0) >= 0.95)
    pooled = np.exp(np.array([np.quantile(keep, norm.cdf(-b), axis=0) for b in betas]))
    means = keep_g.mean(axis=1)
    epi = means.var(axis=0) / keep.var(axis=0)
    smooth, share, r2 = smoothed(keep_g, np.log(factors), betas, gw)
    share_vars = np.array([rv.name for rv in rl.GUIDEWAY] + ["vehicle"])
    np.savez(os.path.join(tmp, "frontier_double_loop_v080%s.npz" % suffix), KDF=KDF, valid=valid, betas=betas, pooled=pooled,
             cond=cond, factors=factors, epistemic_share=epi, switch_share=switch.mean(axis=0),
             err_p95=np.quantile(err, 0.95, axis=0), n_guideway=len(D), smooth=smooth, share=share,
             share_vars=share_vars, r2=r2, m_half_width=mhw[0])
    i3 = betas.index(3.0)
    print("%d guideway samples; rows with accurate vehicle surrogate: %d of %d" % (len(D), valid.sum(), len(KDF)))
    print("R2 of conditional mean on ln guideway factors (valid rows): median %.3f, min %.3f"
          % (np.median(r2[valid]), r2[valid].min()))
    for k in (2.5e5, 3.2e5, 5.0e5, 5.8e5):
        j = int(np.argmin(abs(KDF - k)))
        q = np.quantile(cond[:, i3, j], [0.05, 0.5, 0.95])
        print("Kd=%.3g: pooled beta3 %.2fe6 (smoothed %.2fe6) | conditional beta3 5/50/95%% %.2f/%.2f/%.2fe6 | "
              "guideway share %.2f | valid %s" % (KDF[j], pooled[i3, j] / 1e6, smooth[i3, j] / 1e6, q[0] / 1e6,
                                                   q[1] / 1e6, q[2] / 1e6, 1 - share[-1, j], valid[j]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
