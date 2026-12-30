"""Which scatter of the guideway properties makes both levels equally important?  All three speeds, 600 guideway samples per speed.

Usage (from the code folder):   python joint_cov.py <results dir> [n_boot]                 No classifier runs, less than a minute.

The coefficients of variation of ks, zeta and rho A of Table 2 are multiplied by a common factor s (EI and V keep theirs), and the
guideway samples of the two combined double loops are reweighted as in cov_sensitivity_mis.py.  For every s, on the rows of
pooled_tail_mis.py: median beta = 3 margin with all variables, vehicle level only on the same rows, and the median share of the
guideway level in the variance of ln Kp*.  Printed as well: a joint low-scatter case (CoV 0.15, 0.20 and 0.03) and the factor s at
which the guideway share is one half and at which the margin with all variables is twice that of the vehicle level.  Small s move the
weights to few samples: the effective sample size is printed, and cases below 60 are left out.
Output: joint_cov[_TAG].npz and .txt.
"""
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import pooled_tail_mis as pt  # noqa: E402
import results  # noqa: E402
import summarize_results as sr  # noqa: E402
from cov_sensitivity_mis import BASE, Pool  # noqa: E402

S = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)
LOW = {"ks": 0.15, "zeta": 0.20, "rhoA": 0.03}


def load(tmp, case):
    runs = [r for r in pt.RUNS if r[0] in ("", "tailIS")]
    f = [np.load(results.path(tmp, "frontier_double_loop_v080", pt.sub_name(case, t))) for t, _ in runs]
    p = [np.load(results.path(tmp, "double_loop_pack", pt.sub_name(case, t))) for t, _ in runs]
    which = np.concatenate([np.full(len(d["factors"]), i) for i, d in enumerate(f)])
    fac = np.vstack([d["factors"] for d in f])
    cond = np.concatenate([d["cond"] for d in f], axis=0)
    nodes = np.concatenate([np.isnan(d["K_fit"]).any(axis=1) for d in p], axis=0)
    return dict(KDF=f[0]["KDF"], fac=fac, which=which, cond=np.where(nodes[:, None, :], np.nan, cond),
                err=np.concatenate([d["err"] for d in p], axis=0), w=pt.weights(fac, runs, which))


class PoolN(Pool):
    """As Pool, with samples without a stable gain counted as failed at every gain."""

    def __init__(self, D, rows):
        self.D, self.rows, self.g, self.F = D, rows, [], []
        for j in rows:
            lq = np.log(D["cond"][:, :, j])
            g = np.linspace(np.nanmin(lq) - 0.3, np.nanmax(lq), 1500)
            self.g.append(g)
            self.F.append(pt.cdfs(lq, g))


def shares(cond, w):
    """Share of the guideway level in the variance of ln Kp* per row; conditional mean and variance from the quantiles at beta = 0, 1."""
    lq = np.log(cond)
    ok = np.isfinite(lq[:, 0])
    w = w[:, None] * ok
    mu, s = np.where(ok, lq[:, 0], 0.0), np.where(ok, lq[:, 0] - lq[:, 1], 0.0)
    m = (w * mu).sum(axis=0) / w.sum(axis=0)
    vb, vw = (w * (mu - m) ** 2).sum(axis=0) / w.sum(axis=0), (w * s ** 2).sum(axis=0) / w.sum(axis=0)
    return vb / (vb + vw)


def cross(s, y, level):
    """Largest s at which y passes the level (linear interpolation), nan if it does not."""
    s, y = np.asarray(s), np.asarray(y)
    i = np.where((y[:-1] - level) * (y[1:] - level) <= 0)[0]
    return s[i[-1]] + (level - y[i[-1]]) * (s[i[-1] + 1] - s[i[-1]]) / (y[i[-1] + 1] - y[i[-1]]) if len(i) else np.nan


def main(tmp, n_boot=200):
    L, save = [], {}
    for case, (vtag, v, _) in pt.CASES.items():
        D = load(tmp, case)
        ref = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
        rows = np.array([int(np.argmin(abs(D["KDF"] - x))) for x in ref["KDF"]])
        f, kdet, _, _ = sr.vehicle(tmp, vtag)
        jv = [int(np.argmin(abs(f["KDF"] - x))) for x in ref["KDF"]]
        veh = 100 * (1 - f["frontier"][3][jv] / ref["kdet"])
        A, k = PoolN(D, rows), ref["kdet"]
        ld = pt.logdens(D["fac"], {})
        rs = np.random.default_rng(7)
        C = np.array([np.concatenate([np.bincount(rs.integers(0, n, n), minlength=n) for n in np.bincount(D["which"])]) for _ in range(n_boot)])
        L.append("V/Vc = %g, %d rows, vehicle level only: median beta=3 margin %.1f" % (v, len(rows), np.median(veh)))
        cases = [("s = %.1f" % s, {n: c * s for n, c in BASE.items()}) for s in S] + [("low scatter", LOW)]
        tab = []
        for name, over in cases:
            w = D["w"] * np.exp(pt.logdens(D["fac"], over) - ld)
            ess = w.sum() ** 2 / (w ** 2).sum()
            q = 100 * (1 - A.q(w)[0][1] / k)
            b = np.median(100 * (1 - A.q(C * w)[:, 1] / k), axis=1)
            sh = shares(D["cond"][:, :, rows], w)
            tab.append((np.median(q), *np.quantile(b, [0.05, 0.95]), np.median(sh), ess))
            L.append("   %-11s ks %.3f zeta %.2f rhoA %.3f: ESS %3.0f%s, median margin %.1f [%.1f, %.1f], range %.1f-%.1f, ratio of the medians %.2f, guideway share median %.2f (%.2f-%.2f)"
                     % (name, over["ks"], over["zeta"], over["rhoA"], ess, " (too few)" if ess < 60 else "", *tab[-1][:3], q.min(), q.max(), np.median(q) / np.median(veh), np.median(sh), sh.min(), sh.max()))
        tab = np.array(tab)
        ok = tab[:len(S), 4] >= 60
        s = np.array(S)[ok]
        L.append("   guideway share 0.5 at s = %.2f; margin twice the vehicle-level one at s = %.2f (nan: not reached for s >= %.1f)"
                 % (cross(s, tab[:len(S)][ok, 3], 0.5), cross(s, tab[:len(S)][ok, 0], 2 * np.median(veh)), s.min()))
        save[case], save["veh_" + case] = tab, veh
    np.savez(results.path(tmp, "joint_cov"), s=S, **save)
    with open(results.path(tmp, "joint_cov").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200)
