"""Summarise run_double_loop_direct.py: pooled failure probability on the rows without surrogate.

Usage:  python analyse_double_loop_direct.py <results dir> [n_bootstrap] [tag]
Input:  <results>/double_loop_direct[_tag]/g_*.npz, <results>/gamma_table_v080.npz (for the nominal boundary)
Output: <results>/frontier_double_loop_direct_v080[_tag].npz with
  rows, Kp            Kd rows and the Kp grid of the direct simulation
  pf                  pooled failure probability pf[row, kp] (all guideway and vehicle samples)
  share_2t            share of the failures that involve a 2T exponent
  betas, frontier     grid frontier: largest grid Kp below the first grid point with Pf > Phi(-beta)
  frontier_interp     the same, interpolated linearly in ln Pf between the two grid points around the
                      first exceedance
  ci_lo, ci_hi        5 % and 95 % bootstrap quantiles of frontier_interp (resampling guideway samples)
  nominal             deterministic boundary of the nominal system on the rows (classifier)
  n_2t_guideways      number of guideway samples with 2T failures at the interpolated beta = 3 frontier
  factors_2t_mean     mean guideway factors (ks, EI, rhoA, zeta, V) of these samples
"""
import sys, os, glob
import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))


def first_exceedance(pf_row, thr, Kp, interp=True):
    bad = np.where(pf_row > thr)[0]
    if not len(bad):
        return Kp[-1]
    k = bad[0]
    if k == 0:
        return np.nan
    if not interp:
        return Kp[k - 1]
    a, b = pf_row[k - 1], pf_row[k]
    if a <= 0.0:
        return Kp[k - 1]
    t = (np.log(thr) - np.log(a)) / (np.log(b) - np.log(a))
    return Kp[k - 1] + np.clip(t, 0.0, 1.0) * (Kp[k] - Kp[k - 1])


def frontiers(nf, n, Kp, betas, interp=True):
    pf = nf / n
    return np.array([[first_exceedance(pf[r], norm.cdf(-b), Kp, interp) for r in range(pf.shape[0])] for b in betas])


def main(tmp, n_boot=1000, tag=""):
    suffix = "_" + tag if tag else ""
    files = sorted(glob.glob(os.path.join(tmp, "double_loop_direct" + suffix, "g_*.npz")))
    if not files:
        raise SystemExit("no results in %s" % os.path.join(tmp, "double_loop_direct" + suffix))
    D = [np.load(f) for f in files]
    mhw = np.array([float(d["m_half_width"]) if "m_half_width" in d.files else 0.135 for d in D])
    if np.ptp(mhw) > 1e-9:
        raise SystemExit("the folder mixes vehicle mass models: %s" % sorted(set(np.round(mhw, 5))))
    print("vehicle mass model in these results: uniform, half width %.5f" % mhw[0])
    rows, Kp = D[0]["rows"], D[0]["Kp"]
    nv = np.array([int(d["n_vehicle"]) for d in D])
    NF = np.stack([d["n_fail"].astype(float) for d in D])
    N2 = np.stack([d["n_2t"].astype(float) for d in D])
    fac = np.stack([d["factors"] for d in D])
    betas = [2.0, 3.0]
    pf = NF.sum(0) / nv.sum()
    grid = frontiers(NF.sum(0), nv.sum(), Kp, betas, interp=False)
    fint = frontiers(NF.sum(0), nv.sum(), Kp, betas)
    rng = np.random.default_rng(7)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(D), len(D))
        boot.append(frontiers(NF[i].sum(0), nv[i].sum(), Kp, betas))
    boot = np.array(boot)
    ci_lo, ci_hi = np.nanquantile(boot, 0.05, axis=0), np.nanquantile(boot, 0.95, axis=0)
    # nominal boundary on the rows
    import reliability as rl
    tab = dict(np.load(os.path.join(tmp, "gamma_table_v080.npz")))
    nominal, _ = rl.boundary(tab, rl.vehicle_params(np.zeros(len(rl.VEHICLE))), rows)
    # guideway samples that carry the 2T failures at the beta = 3 frontier
    n2g = np.zeros(len(rows), int)
    f2 = np.full((len(rows), fac.shape[1]), np.nan)
    for r in range(len(rows)):
        k = min(int(np.searchsorted(Kp, fint[1, r])), len(Kp) - 1)
        g2 = N2[:, r, k] > 0
        n2g[r] = g2.sum()
        if g2.any():
            f2[r] = fac[g2].mean(axis=0)
    np.savez(os.path.join(tmp, "frontier_double_loop_direct_v080%s.npz" % suffix), rows=rows, Kp=Kp, pf=pf, betas=betas,
             frontier=grid, frontier_interp=fint, ci_lo=ci_lo, ci_hi=ci_hi, nominal=nominal,
             share_2t=N2.sum(0) / np.maximum(NF.sum(0), 1), n_2t_guideways=n2g, factors_2t_mean=f2,
             n_guideway=len(D), n_total=int(nv.sum()), m_half_width=mhw[0])
    print("%d guideway samples, %d samples per row" % (len(D), nv.sum()))
    for r in range(len(rows)):
        m = 1.0 - fint[:, r] / nominal[r]
        print("Kd=%.3g: nominal %.3g | beta=2: %.3g (margin %.1f%%) | beta=3: %.3g (margin %.1f%%, 90%% interval of the "
              "frontier %.3g-%.3g) | guideways with 2T failures at the beta=3 frontier: %d"
              % (rows[r], nominal[r], fint[0, r], 100 * m[0], fint[1, r], 100 * m[1], ci_lo[1, r], ci_hi[1, r], n2g[r]))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000, sys.argv[3] if len(sys.argv) > 3 else "")
