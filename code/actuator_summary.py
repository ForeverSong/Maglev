"""Derived figures quoted in Section 6.7 and Supplement S8 from actuator_<case>[_TAG].npz and the double loops of run_actuator.py.

Usage (from the code folder):   python actuator_summary.py <results dir>          (seconds)
Printed: for the current command the pooled beta = 3 frontier (surrogate, or design points where the surrogate is not accurate) and the
nominal upper limit in units of the rigid-guideway limit Kd/tau, and the range of the guideway share; for all configurations the weight
of the guideway samples with no stable gain (nan) and with no upper end (inf) for some vehicle.  Output: actuator_summary[_TAG].txt.
"""
import glob
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import analyse_lowgain as al  # noqa: E402
import pooled_tail_mis as pm  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402
import run_actuator as ra  # noqa: E402


def main(tmp):
    L, shares = [], []
    for case in ("v030", "v080", "v125"):
        d = np.load(results.path(tmp, "actuator_" + case))
        col = {str(n): i for i, n in enumerate(d["columns"])}
        fac, which, hi = [], [], {c: [] for c in range(len(ra.CONFIGS))}
        for k, (tag, _) in enumerate(al.RUNS):
            for f in sorted(glob.glob(os.path.join(tmp, "_".join(x for x in ("actuator", results.TAG, case, tag) if x), "g_*.npz"))):
                with np.load(f) as z:
                    fac.append(z["factors"])
                    which.append(k)
                    for c in hi:
                        hi[c].append(z["hi_%d" % c])
        w = pm.weights(np.array(fac), al.RUNS, np.array(which))
        w = w / w.sum()
        for c, (kind, tau) in enumerate(ra.CONFIGS):
            t = d["tab_%s_%d" % (case, c)]
            h = np.array(hi[c])                                                              # (guideway, point, row)
            nan, inf = np.isnan(h).any(axis=1), np.isinf(h).any(axis=1)
            unit = ra.K0 * 1e-3 if kind == "current" else 1e5
            L.append("V/Vc %g, %s, lag %.1f ms" % (ra.CASES[case][0], kind, 1e3 * tau))
            L.append("   weight of guideways without stable gain for some vehicle, %%: %s" % " ".join("%.3g:%.2g" % (kd / unit, 100 * w[nan[:, j]].sum()) for j, kd in enumerate(t[0])))
            L.append("   weight of guideways without upper end for some vehicle, %%:    %s" % " ".join("%.3g:%.2g" % (kd / unit, 100 * w[inf[:, j]].sum()) for j, kd in enumerate(t[0])))
            if kind == "current":
                rigid = t[0] / tau
                shares.append(t[col["share"]])
                m = np.where(t[col["good"]] > 0, t[col["m_all"]], t[col["m_direct"]])
                fr = t[col["hi"]] * (1 - m / 100)
                L.append("   nominal upper limit / rigid limit: %s" % " ".join("%.0f ms:%.2f" % (kd / unit, x) for kd, x in zip(t[0], t[col["hi"]] / rigid)))
                L.append("   pooled beta=3 frontier / rigid limit: %s | smallest %.2f" % (" ".join("%.0f ms:%.2f" % (kd / unit, x) for kd, x in zip(t[0], fr / rigid)), (fr / rigid).min()))
                L.append("   guideway share: %.2f to %.2f" % (t[col["share"]].min(), t[col["share"]].max()))
    s = np.concatenate(shares)
    L.append("current command, all rows: guideway share %.2f to %.2f, median %.2f, above one half on %d of %d rows" % (s.min(), s.max(), np.median(s), (s > 0.5).sum(), len(s)))
    f = {rv.name: rv.x_factor(np.random.default_rng(1 + i).standard_normal(4_000_000)) for i, rv in enumerate(rl.VEHICLE)}
    x = np.sqrt(f["M"] / f["C"])                                                             # lower end of the stable interval, sqrt(M g / C)
    L.append("current command, lower end: beta = 2 and 3 frontiers %.1f %% and %.1f %% above the nominal value" % tuple(100 * (np.quantile(x, pm.norm.cdf([2.0, 3.0])) - 1)))
    text = "\n".join(L)
    with open(results.path(tmp, "actuator_summary").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
