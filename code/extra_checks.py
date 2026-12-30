"""Numbers quoted from the conditional-tail and two-mass runs that need no classifier (about a minute).

Usage (from the code folder):   python extra_checks.py <results dir>

1. tail    shape of the distributions of C and of the gap: the stored samples of conditional_tail.py are reweighted from normal to lognormal
           distributions with the same mean and coefficient of variation; margins of the nominal guideway and of the 95 % frontier
   fixed   index attained on the nominal guideway with a fixed relative margin (Table tab:margin), from the classifier samples
2. margin  rows on which a uniform margin of 30 or 40 % below the nominal boundary meets the target on 95 % of the guideways
3. twomass share of the guideway level in the variance of ln hi without surrogates: the 48 design points per guideway sample are a
           Latin-hypercube sample of the vehicle level (|u| <= 4), so that mean and variance per guideway follow directly from them
Output: extra_checks[_TAG].txt, and extra_checks[_TAG].npz with the indices of 'fixed' per row (drawn in Fig. S2)
"""
import glob
import os
import sys

import numpy as np
from scipy.stats import norm

here =os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import analyse_lowgain as al  # noqa: E402
import conditional_tail as ct  # noqa: E402
import pooled_tail_mis as pm  # noqa: E402
import results  # noqa: E402
import run_twomass as rt  # noqa: E402

COV = {1: 0.05, 3: 0.02}                                                              # columns of U: C and gap


def lognormal_factor(U, cols):
    """Density of the lognormal over that of the normal distribution with the same mean and CoV, at x = 1 + CoV u."""
    f = np.zeros(len(U))
    for c in cols:
        v = COV[c]
        s2, x = np.log1p(v * v), 1.0 + v * U[:, c]
        f += -0.5 * (np.log(x) + 0.5 * s2) ** 2 / s2 - np.log(x) - 0.5 * np.log(s2) + 0.5 * U[:, c] ** 2 + np.log(v)
    return np.exp(f)


def main(tmp):
    L, B, fixed = [], ct.BETAS.tolist(), {"margins": np.array([0.05, 0.10, 0.15, 0.20])}
    d = os.path.join(tmp, "conditional_tail_" + results.TAG)
    ref = np.load(results.path(tmp, "conditional_tail"))
    show = [B.index(b) for b in (3.0, 5.6)]
    shapes = (("normal", ()), ("C lognormal", (1,)), ("C and gap lognormal", (1, 3)))
    for case in ct.CASES:
        F = [np.load(f) for f in sorted(glob.glob(os.path.join(d, "nominal_%s_*.npz" % case)))]
        U, K = (np.concatenate([f[q] for f in F]) for q in ("U", "K"))
        for name, cols in shapes:
            m = 100 * (1 - ct.quantiles(U, K, lognormal_factor(U, cols)) / ref["nom_kdet_" + case])
            L.append("tail %s nominal guideway, %-20s" % (case, name + ":") + "; ".join("beta %.1f %.1f-%.1f (median %.1f)" % (B[i], m[i].min(), m[i].max(), np.median(m[i])) for i in show))
        w0, k0 = np.exp(ct.ln_weight(U)) / len(U), ref["nom_kdet_" + case]
        fixed["rows_" + case], fixed["beta_" + case] = ref["nom_rows_" + case], []
        for u in (5, 10, 15, 20):
            b = -norm.ppf([(w0 * ~(K[:, j] > (1 - u / 100) * k0[j])).sum() for j in range(len(k0))])       # nan (no boundary) counts as failure
            fixed["beta_" + case].append(b)
            L.append("fixed %s nominal guideway, margin %d %%: smallest beta %.2f; beta >= 3 on %d of %d rows (%.0f %%), > 4.56 on %.0f %%, >= 5.6 on %.0f %%"
                     % (case, u, b.min(), (b >= 3).sum(), len(b), 100 * (b >= 3).mean(), 100 * (b > 4.56).mean(), 100 * (b >= 5.6).mean()))
        D, need = ct.selection(tmp, case)
        n, nr = len(D["w"]), len(D["KDF"])
        same = [int(np.argmin(np.abs(ref["nom_rows_" + case] - x))) for x in D["KDF"]]
        L.append("tail %s nominal guideway on the %d rows of the pooled frontiers: " % (case, nr)
                 + "; ".join("beta %.1f %.1f-%.1f (median %.1f)" % (B[i], x.min(), x.max(), np.median(x)) for i, x in ((i, ref["nom_margin_" + case][i][same]) for i in (0, 1, 2, B.index(5.6)))))
        Q =np.full((len(shapes), len(B), n, nr), np.inf)
        for f in sorted(glob.glob(os.path.join(d, "g_%s_*.npz" % case))):
            with np.load(f) as z:
                i, U, K = int(z["index"]), z["U"], z["K"]
                j = [int(np.argmin(np.abs(D["KDF"] - r))) for r in z["rows"]]
            for s, (_, cols) in enumerate(shapes):
                Q[s][:, i, j] = ct.quantiles(U, K, lognormal_factor(U, cols))
        for s, (name, _) in enumerate(shapes):
            m = np.array([100 * (1 - np.array([ct.wq(Q[s][b, :, j], D["w"], 0.05) for j in range(nr)]) / D["k"]) for b in show])
            L.append("tail %s 95 %% of guideways, %-20s" % (case, name + ":") + "; ".join("beta %.1f %.1f-%.1f (median %.1f)" % (B[i], x.min(), x.max(), np.median(x)) for i, x in zip(show, m)))
            if s == 0:
                assert np.allclose(m, ref["c95_margin_" + case][show])
        m = ref["c95_margin_" + case]
        L.append("margin %s, %d rows: " % (case, nr) + "; ".join("%d %% meets beta %.1f on %d rows" % (u, B[i], (m[i] <= u).sum()) for u in (30, 40) for i in show)
                 + "; increase from beta 3 to 5.6 per row %.1f-%.1f points (median %.1f)" % ((m[show[1]] - m[show[0]]).min(), (m[show[1]] - m[show[0]]).max(), np.median(m[show[1]] - m[show[0]])))
    t, share_all = np.load(results.path(tmp, "twomass")), []
    for case in rt.CASES:
        data, which = [], []
        for k, (tag, _) in enumerate(al.RUNS):
            files = sorted(glob.glob(os.path.join(tmp, "_".join(x for x in ("twomass", results.TAG, case, tag) if x), "g_*.npz")))
            data += [dict(np.load(f)) for f in files]
            which += [k] * len(files)
        w = pm.weights(np.array([x["factors"] for x in data]), al.RUNS, np.array(which))
        for c in range(4):
            y = np.array([x["hi_%d" % c][1:49] for x in data])                                       # (sample, point, row)
            ok = np.isfinite(y).all(axis=1)
            y = np.log(np.where(np.isfinite(y), y, 1.0))
            mean, var = y.mean(axis=1), y.var(axis=1, ddof=1)
            sh = np.empty(y.shape[2])
            for j in range(len(sh)):
                v, o = w * ok[:, j], ok[:, j]
                mu = (v * mean[:, j])[o].sum() / v.sum()
                vw = (v * var[:, j]).sum() / v.sum()
                vb = (v * (mean[:, j] - mu) ** 2).sum() / v.sum() - vw / 48.0                          # without the sampling variance of the means
                sh[j] = max(vb, 0.0) / (max(vb, 0.0) + vw)
            s = t["tab_%s_%d" % (case, c)]
            L.append("twomass %s configuration %d: guideway share without surrogates %.2f-%.2f (median %.2f), above one half on %d of %d rows; with surrogates %.2f-%.2f (median %.2f); direct pooled beta=3 margin %.1f-%.1f (median %.1f)"
                     % (case, c, sh.min(), sh.max(), np.median(sh), (sh > 0.5).sum(), len(sh), s[8].min(), s[8].max(), np.median(s[8]), s[11].min(), s[11].max(), np.median(s[11])))
            if c < 3:
                share_all.append(np.array([s[0], sh, s[11], s[2] / t["tab_%s_3" % case][2]]))
    a = np.concatenate(share_all, axis=1)
    L.append("twomass all %d rows with suspension: share without surrogates median %.2f, above one half on %d; nominal upper end %.2f-%.2f of that of the single mass"
             % (a.shape[1], np.median(a[1]), (a[1] > 0.5).sum(), a[3].min(), a[3].max()))
    np.savez(results.path(tmp, "extra_checks"), **fixed)
    with open(results.path(tmp, "extra_checks")[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
