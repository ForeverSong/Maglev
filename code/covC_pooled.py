"""Pooled beta = 3 margins and variance shares for another scatter of the electromagnet constant C, from the existing surrogates.

Usage (from the code folder):   python covC_pooled.py <results dir>
e.g.  python covC_pooled.py ../results                      (about 15 s, no classifier runs)

The coefficient of variation of C is 0.05 by assumption.  Here the vehicle-level surrogates of the 600 guideway samples of the two
double loops are resampled with C fixed and with CoV 0.05 and 0.10.  For 0.10 the surrogates are used outside the range of C
on which they were fitted (+-20 %).  The size of that error is measured on the nominal guideway, for which the margins with CoV
0.10 were computed with the classifier for every sample (vehicle_covC.py); a row counts as accurate if it is below one point.
Output: covC_pooled[_TAG].npz and .txt.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy.stats import norm  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import frontier_analysis as fa  # noqa: E402
import pooled_tail_mis as pt  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402

VEHICLE = {"v030": ("0p30", "frontier_vehicle_0p30"), "v080": ("0p80", "frontier_vehicle_v080"), "v125": ("1p25", "frontier_vehicle_1p25")}
FACTOR = {"fixed": 0.0, "0.05": 1.0, "0.10": 2.0}                                   # scale of the standard normal variable of C
N_S = 8000


def one(a):
    tmp, case = a
    tag, vf = VEHICLE[case]
    runs = [r for r in pt.RUNS if r[0] in ("", "tailIS")]
    packs = [np.load(results.path(tmp, "double_loop_pack", pt.sub_name(case, t))) for t, _ in runs]
    ref = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
    fv, cc = np.load(results.path(tmp, vf)), np.load(results.path(tmp, "vehicle_covC010"))
    kd, kdet = ref["KDF"], ref["kdet"]
    rows = np.array([int(np.argmin(abs(packs[0]["KDF"] - x))) for x in kd])
    # nominal guideway: extrapolated surrogate against the classifier
    U = np.random.default_rng(3).standard_normal((400_000, 4))
    U[:, 1] *= 2
    jv = np.array([int(np.argmin(abs(fv["KDF"] - x))) for x in kd])
    ext = 100 * (1 - np.exp(np.quantile(fa.predict_log(fv["coef"][:, jv], U, rl.VEHICLE), norm.cdf(-3), axis=0)) / fv["k_det"][jv])
    d = np.abs(cc["KDF_" + tag][:, None] - kd[None, :])
    veh10 = np.where(d.min(axis=0) < 1, cc["margin_" + tag][d.argmin(axis=0)], np.nan)
    veh05 = np.where(d.min(axis=0) < 1, cc["base_" + tag][d.argmin(axis=0)], np.nan)
    good = np.abs(ext - veh10) < 1.0
    # pooled distribution functions
    fac = np.vstack([p["factors"] for p in packs])
    w = pt.weights(fac, runs, np.concatenate([np.full(len(p["factors"]), i) for i, p in enumerate(packs)]))
    w = w / w.sum()
    x = np.linspace(np.log(0.03), np.log(1.6), 1800)
    F = {k: np.zeros((len(rows), len(x))) for k in FACTOR}
    mean, var = ({k: np.zeros((len(w), len(rows))) for k in FACTOR} for _ in range(2))
    i = 0
    for r, p in enumerate(packs):
        bad = np.isnan(p["K_fit"]).any(axis=1)
        for g in range(len(p["g"])):
            U = np.random.default_rng((9000, 19000)[r] + int(p["g"][g])).standard_normal((N_S, 4))
            for k, s in FACTOR.items():
                V = U.copy()
                V[:, 1] *= s
                Y = fa.predict_log(p["coef"][g][:, rows], V, rl.VEHICLE) - np.log(kdet)
                mean[k][i], var[k][i] = Y.mean(axis=0), Y.var(axis=0)
                Y.sort(axis=0)
                for j in range(len(rows)):
                    F[k][j] += w[i] * (1.0 if bad[g, rows[j]] else np.searchsorted(Y[:, j], x, side="right") / N_S)
            i += 1
    out = dict(KDF=kd, good=good, veh05=veh05, veh10=veh10, paper=100 * (1 - ref["est"][1] / kdet), ext_error=ext - veh10)
    for k in FACTOR:
        ok = np.isfinite(mean[k]).all(axis=1)
        ww = w[ok] / w[ok].sum()
        mu = (ww[:, None] * mean[k][ok]).sum(axis=0)
        vb, vw = (ww[:, None] * (mean[k][ok] - mu) ** 2).sum(axis=0), (ww[:, None] * var[k][ok]).sum(axis=0)
        out["m_" + k] = 100 * (1 - np.exp([np.interp(norm.cdf(-3), f, x) for f in F[k]]))
        out["share_" + k] = 100 * vb / (vb + vw)
    return case, out


def main(tmp):
    with Pool(3) as p:
        res = dict(p.map(one, [(tmp, c) for c in VEHICLE]))
    rg = lambda v: "%.1f-%.1f (median %.1f)" % (np.min(v), np.max(v), np.median(v))                  # noqa: E731
    L = []
    for c, d in res.items():
        g = d["good"]
        L.append("%s: %d rows, median pooled beta=3 margin %.1f (paper) and %.1f (here, CoV 0.05); extrapolation accurate on %d rows (error %.1f to %.1f points)"
                 % (c, len(g), np.median(d["paper"]), np.median(d["m_0.05"]), g.sum(), np.nanmin(d["ext_error"]), np.nanmax(d["ext_error"])))
        for lab, s in (("all rows", np.ones(len(g), bool)), ("accurate rows", g)):
            for k in FACTOR:
                dm = (d["m_" + k] - d["m_0.05"])[s]
                L.append("   %-14s C %-5s pooled margin %s, change %+.1f to %+.1f | guideway share of the variance %s" % (lab, k, rg(d["m_" + k][s]), dm.min(), dm.max(), rg(d["share_" + k][s])))
            v5, v10 = np.nanmedian(d["veh05"][s]), np.nanmedian(d["veh10"][s])
            L.append("   %-14s ratio of the medians pooled / vehicle level: CoV 0.05 %.1f / %.1f = %.1f; CoV 0.10 %.1f / %.1f = %.1f"
                     % (lab, np.median(d["m_0.05"][s]), v5, np.median(d["m_0.05"][s]) / v5, np.median(d["m_0.10"][s]), v10, np.median(d["m_0.10"][s]) / v10))
    np.savez(results.path(tmp, "covC_pooled"), **{"%s_%s" % (k, c): v for c, d in res.items() for k, v in d.items()})
    with open(results.path(tmp, "covC_pooled").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
