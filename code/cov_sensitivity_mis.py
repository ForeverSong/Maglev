"""Sensitivity of the pooled frontiers at V/Vc = 0.8 to the assumed coefficients of variation of ks, zeta and rho A,
from the 600 guideway samples of the two combined double loops (baseline and tailIS).

Usage (from the code folder):  python cov_sensitivity_mis.py <results dir> [n_boot]
e.g.  python cov_sensitivity_mis.py ../results 300
No classifier runs.  About one minute.

Each guideway sample receives the weight p_c(theta) / mixture density, with p_c the density of Table 3 in which one
coefficient of variation is replaced by c (balance heuristic of pooled_tail_mis.py; the widened loop was drawn with
CoV 0.45, 0.70 and 0.10 for ks, zeta and rho A, so that all values of c used here lie within the sampled range).
Rows: those of the baseline estimate on which at least 95 % of the target distribution, measured with these weights, falls
on samples whose surrogate has a held-out error below 1 %.  The baseline is taken on the same rows.
Change against the baseline: paired, i.e. both estimates from the same (re)samples; 90 % bootstrap interval of the change of
the median.  Check: the same estimate with the three further loops (ks035, zeta060, rhoA010) added, 1200 samples.
Output: cov_sensitivity_mis_v080[_TAG].npz and .txt.
"""
import sys, os
import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import summarize_results as sr
import pooled_tail_mis as pt

COVS = {"ks": (0.15, 0.20, 0.25, 0.30, 0.35), "zeta": (0.20, 0.30, 0.40, 0.50, 0.60), "rhoA": (0.03, 0.04, 0.05, 0.06, 0.08, 0.10)}
BASE = {"ks": 0.25, "zeta": 0.40, "rhoA": 0.05}
P = norm.cdf([-2.0, -3.0])


def load(tmp, tags):
    runs = [r for r in pt.RUNS if r[0] in tags]
    data = [np.load(results.path(tmp, "frontier_double_loop_v080", t)) for t, _ in runs]
    pack = [np.load(results.path(tmp, "double_loop_pack", t)) for t, _ in runs]
    which = np.concatenate([np.full(len(d["factors"]), i) for i, d in enumerate(data)])
    fac = np.vstack([d["factors"] for d in data])
    return dict(runs=runs, KDF=data[0]["KDF"], fac=fac, which=which, cond=np.concatenate([d["cond"] for d in data], axis=0),
                err=np.concatenate([p["err"] for p in pack], axis=0), w=pt.weights(fac, runs, which))


class Pool:
    def __init__(self, D, rows):
        self.D, self.rows = D, rows
        self.g, self.F = [], []
        for j in rows:
            lq = np.log(D["cond"][:, :, j])
            assert np.isfinite(lq).all()
            g = np.linspace(lq.min() - 0.3, lq.max(), 1500)
            self.g.append(g); self.F.append(pt.cdfs(lq, g))

    def q(self, W):
        """Pooled frontiers (len(W), 2, rows) for the rows of weights in W (m, n)."""
        W = np.atleast_2d(W)
        W = W / W.sum(axis=1, keepdims=True)
        out = np.empty((len(W), 2, len(self.rows)))
        for r, (g, F) in enumerate(zip(self.g, self.F)):
            for m, Fp in enumerate(W @ F):
                out[m, :, r] = np.exp(np.interp(P, Fp, g))
        return out

    def share(self, w, q3):
        s = []
        for r, (g, F) in enumerate(zip(self.g, self.F)):
            c = w * F[:, min(np.searchsorted(g, np.log(q3[r])), len(g) - 1)]
            s.append(c.max() / c.sum())
        return np.array(s)


def main(tmp, n_boot=300):
    D2, D5 = load(tmp, ("", "tailIS")), load(tmp, [t for t, _ in pt.RUNS])
    ref = np.load(results.path(tmp, "pooled_tail_mis_v080", "baseline_tailIS"))
    rows = np.array([int(np.argmin(abs(D2["KDF"] - x))) for x in ref["KDF"]])
    k, kd = ref["kdet"], ref["KDF"] / 1e5
    up = kd >= 4.75
    A, B = Pool(D2, rows), Pool(D5, rows)
    base2, base5 = A.q(D2["w"])[0], B.q(D5["w"])[0]
    L = ["pooled frontiers for other coefficients of variation, V/Vc = 0.8, result set '%s', %d guideway samples" % (results.TAG, len(D2["w"])),
         "check: baseline against pooled_tail_mis, largest relative difference %.1e" % np.abs(base2 / ref["est"] - 1).max()]
    rs = np.random.default_rng(11)
    C = np.array([np.concatenate([np.bincount(rs.integers(0, n, n), minlength=n) for n in np.bincount(D2["which"])]) for _ in range(n_boot)])
    boot0 = A.q(C * D2["w"])
    out = dict(KDF=ref["KDF"], kdet=k, base=base2)
    ld2, ld5 = pt.logdens(D2["fac"], {}), pt.logdens(D5["fac"], {})
    for nm, covs in COVS.items():
        for c in covs:
            w2 = D2["w"] * np.exp(pt.logdens(D2["fac"], {nm: c}) - ld2)
            w5 = D5["w"] * np.exp(pt.logdens(D5["fac"], {nm: c}) - ld5)
            ok = (w2[:, None] * (D2["err"][:, rows] < 0.01)).sum(axis=0) / w2.sum() >= 0.95
            q2, q5 = A.q(w2)[0], B.q(w5)[0]
            bt = A.q(C * w2)
            m, m0, m5, m50 = [100 * (1 - x / k) for x in (q2, base2, q5, base5)]
            med = lambda x, s: np.median(x[..., s], axis=-1)
            d_b = med(100 * (1 - bt / k), ok) - med(100 * (1 - boot0 / k), ok)
            m_b = med(100 * (1 - bt / k), ok)
            sh = A.share(w2, q2[1])
            ess = w2.sum() ** 2 / (w2 ** 2).sum()
            tag = "%-4s %.2f%s" % (nm, c, "*" if abs(c - BASE[nm]) < 1e-9 else " ")
            L.append("%s ESS %3.0f, rows %d (left out: %s); largest single-sample share at beta=3 median %.2f, max %.2f"
                     % (tag, ess, ok.sum(), ", ".join("%.1f" % x for x in kd[~ok]) or "none", np.median(sh[ok]), sh[ok].max()))
            for i, b in enumerate((2, 3)):
                dr = (m - m0)[i][ok]
                L.append("%s beta=%d: median margin %.1f [%.1f, %.1f], range %.1f-%.1f; baseline on the same rows %.1f; change of the median %+.1f [%+.1f, %+.1f]; "
                         "change per row %+.1f to %+.1f (median %+.1f), largest at Kd %.1f; Kd<=3.9: %.1f from %.1f, upper branch: %.1f from %.1f"
                         % (tag, b, med(m, ok)[i], *np.quantile(m_b[:, i], [0.05, 0.95]), m[i][ok].min(), m[i][ok].max(), med(m0, ok)[i],
                            med(m, ok)[i] - med(m0, ok)[i], *np.quantile(d_b[:, i], [0.05, 0.95]), dr.min(), dr.max(), np.median(dr), kd[ok][np.argmax(np.abs(dr))],
                            med(m, ok & ~up)[i], med(m0, ok & ~up)[i], med(m, ok & up)[i], med(m0, ok & up)[i]))
            L.append("%s with the three further loops (1200 samples): beta=2 %.1f from %.1f, beta=3 %.1f from %.1f" % (
                tag, med(m5, ok)[0], med(m50, ok)[0], med(m5, ok)[1], med(m50, ok)[1]))
            out["m_%s_%.2f" % (nm, c)] = m / 100
            out["ok_%s_%.2f" % (nm, c)] = ok
            out["ess_%s_%.2f" % (nm, c)] = ess
            out["med_%s_%.2f" % (nm, c)] = np.array([med(m, ok), np.quantile(m_b, 0.05, axis=0), np.quantile(m_b, 0.95, axis=0), med(m0, ok)])
    np.savez(results.path(tmp, "cov_sensitivity_mis_v080"), **out)
    with open(results.path(tmp, "cov_sensitivity_mis_v080").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300)
