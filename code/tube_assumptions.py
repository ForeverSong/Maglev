"""Steel tube on 41 values of Kd: how the margins depend on the assumed scatter and on what is held fixed within a year (Sections 4, 6.1, 6.2 and 6.8, Supplement S11).
No classifier runs: stored samples of tube_dense.py and results of tube_dense_report.py and tube_settle_report.py.

Usage (from the code folder):   python tube_assumptions.py <results dir> [n_processes]      about a minute with 6 processes -> tube_assumptions_<TAG>.npz and .txt

(1) scatter   Coefficients of variation of E and rho of 0.05 or 0.03 and of C of 0.05 or 0.10, by importance weights.  C is sampled with three times its
              standard deviation (conditional_tail.SCALE), so that 0.10 lies inside the sampled range; margins for beta = 3 and shares of the guideway level.
(2) C fixed   The electromagnet constant C is the same for all runs of a year on a line instead of independent from run to run.  The probability per run at a
              given C is estimated from the N_C vehicles nearest in C, moved to it with their local slope of ln Kp*; with C averaged run by run the same
              estimate has to return the stored one, which is the check.
(3) rows      Row-by-row differences behind the medians: targets for a year, settling against stability, gains over the limit of a rigid tube.
(4) ratio     Variance between the guideways explained out of sample by functions of single variables, and with a function of E/rho added.
"""
import glob
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy.stats import norm  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import conditional_tail as ct  # noqa: E402
import tube_dense as de  # noqa: E402
import tube_dense_report as dr  # noqa: E402
import tube_design as td  # noqa: E402
import tube_steel as st  # noqa: E402

N_C, N_CN = 128, 512                                                    # vehicles nearest in C: random guideway, nominal guideway
TC = np.linspace(-4.5, 4.5, 19)                                         # abscissae for C in standard deviations
PC = norm.pdf(TC) / norm.pdf(TC).sum()
LQ, P3 = np.log(td.Q), norm.cdf(-3.0)
CASES = ((0.05, 0.05), (0.05, 0.10), (0.03, 0.05), (0.03, 0.10))        # CoV of E and rho, CoV of C
row, med = dr.row, dr.med
year = lambda P: -np.expm1(st.RUNS_YEAR * np.log1p(-np.minimum(P, 1 - 1e-15)))
marg = lambda p, y: 100 * (1 - td.front(p, y))


def ln_weight(U, cov_c=0.05, skip_c=False):
    """conditional_tail.ln_weight for another CoV of C, or for the other three variables only."""
    s, r = ct.SCALE, cov_c / 0.05
    x = -0.5 * U ** 2 + 0.5 * (U / s) ** 2 + np.log(s)
    x[:, 1] = 0.0 if skip_c else -0.5 * (U[:, 1] / r) ** 2 - np.log(r) + 0.5 * (U[:, 1] / s[1]) ** 2 + np.log(s[1])
    return x.sum(axis=1)


def given_c(a):
    """Probability per run averaged over C, and probability of an unstable run in a year with C fixed, (gain, row), for one guideway."""
    U, K, nom, m = a
    K, w = np.log(np.maximum(K, 1.0)), np.exp(ln_weight(U, skip_c=True))
    P, Y = np.zeros((len(LQ), len(nom))), np.zeros((len(LQ), len(nom)))
    for c, p in zip(TC, PC):
        i = np.argsort(abs(U[:, 1] - c))[:m]
        u, k, v = U[i, 1] - c, K[i], w[i] / w[i].sum()
        x = u - v @ u
        k = k - u[:, None] * ((v * x) @ k / max((v * x) @ x, 1e-9))[None, :]
        o = np.argsort(k, axis=0)
        for j in range(len(nom)):
            F = np.append(0.0, np.cumsum(v[o[:, j]]))[np.searchsorted(k[o[:, j], j], LQ + np.log(nom[j]))]
            P[:, j] += p * F
            Y[:, j] += p * year(F)
    return P, Y


def cv_r2(fac, w, Y):
    """Ten-fold R2 of additive piecewise-linear functions of the five variables, and with a function of E/rho added."""
    x, e = np.log(fac), np.log(fac[:, 1] / fac[:, 2])
    x, e = (x - x.mean(0)) / x.std(0), (e - e.mean()) / e.std()
    hat = lambda z, k: np.column_stack([z] + [np.maximum(z - q, 0) for q in np.quantile(z, np.linspace(0, 1, k + 2)[1:-1])])
    add = np.hstack([hat(x[:, i], 5) for i in range(5)])
    out, g = [], w / w.sum()
    for X in (add, np.hstack([add, hat(e, 9)])):
        P = np.empty_like(Y)
        for f in np.array_split(np.random.default_rng(1).permutation(len(x)), 10):
            t = np.setdiff1d(np.arange(len(x)), f)
            u = w[t] / w[t].sum()
            mx, my = u @ X[t], u @ Y[t]
            A = (X[t] - mx) * np.sqrt(u)[:, None]
            P[f] = (X[f] - mx) @ np.linalg.solve(A.T @ A + 3e-3 * np.eye(X.shape[1]), A.T @ ((Y[t] - my) * np.sqrt(u)[:, None])) + my
        out.append(1 - (g @ (Y - P) ** 2) / (g @ (Y - g @ Y) ** 2))
    return np.array(out)


def main(tmp, nproc=6):
    import analyse_tube_shell as at
    import pooled_tail_mis as pm
    import results
    from run_lowgain import low_priority
    t0, L, save = time.time(), [], {}
    fac, w = at.load(tmp, st.H)[2:]
    w = w / w.sum()
    d, (rows, ten) = de.folder(tmp), de.rows41()
    D = [np.load(f) for f in sorted(glob.glob(os.path.join(d, "g_*.npz"))) if ".part" not in f]
    assert len(D) == len(fac) and np.allclose([x["factors"] for x in D], fac)
    U, K = np.array([x["U"] for x in D]), np.array([np.where(np.isnan(x["K"]), 0.0, x["K"]) for x in D])
    F = [np.load(f) for f in sorted(glob.glob(os.path.join(d, "nominal_*.npz"))) if ".part" not in f]
    Un, Kn = np.concatenate([x["U"] for x in F]), np.concatenate([x["K"] for x in F])
    with np.load(os.path.join(tmp, "tube_dense_nominal.npz")) as z:
        nom, rigid = z["nom"], z["rigid"]
    s = np.load(results.path(tmp, "tube_dense"))
    n, j0 = len(rows), int(np.argmin(abs(rows - td.KD0)))
    m = lambda x: 100 * (1 - x / nom)
    at_ = lambda A, g: np.array([np.interp(1 - g[j] / 100, td.Q, A[:, j]) for j in range(n)])
    base = pm.logdens(fac, {})
    lk = np.log(np.minimum(np.maximum(K, 1.0), 10 * nom))
    L.append("Kd (1e4 V s/m): " + row(rows / 1e4, "%.3g"))
    with Pool(nproc, initializer=low_priority) as pool:
        # --- (1) scatter
        L.append("(1) scatter of E, rho and C; beta = 3")
        for ce, cc in CASES:
            g = w * np.exp(pm.logdens(fac, {"EI": ce, "rhoA": ce}) - base)
            g /= g.sum()
            v = np.array([np.exp(ln_weight(u, cc)) / len(u) for u in U])
            vn = np.exp(ln_weight(Un, cc)) / len(Un)
            rng, C = np.random.default_rng(12), [g]
            which = at.load(tmp, st.H)[1]
            for _ in range(dr.N_BOOT):
                i = np.concatenate([rng.choice(np.where(which == k)[0], (which == k).sum()) for k in (0, 1)])
                C.append(np.bincount(i, minlength=len(g)) * g)
            q = np.array(pool.map(dr.pooled_boot, [(K[:, :, j], v, np.array(C)) for j in range(n)], chunksize=1)).T
            veh = m(np.array([dr.pooled_boot((Kn[None, :, j], vn[None], np.ones((1, 1))))[0] for j in range(n)]))
            pool3, bm = m(q[0]), np.median(m(q[1:]), axis=1)
            u = v / v.sum(axis=1, keepdims=True)
            mu = np.einsum("gv,gvr->gr", u, lk)
            s2 = np.einsum("gv,gvr->gr", u, (lk - mu[:, None]) ** 2)
            b = g @ (mu - g @ mu) ** 2
            sh = 100 * b / (b + g @ s2)
            L.append("   E, rho %.2f, C %.2f (effective guideways %.0f): vehicle %s; random line %s, 90 %% interval of the median %.1f-%.1f; larger on %d of %d rows, difference %s | share of the guideway level %.0f-%.0f (median %.0f), above one half on %d rows"
                     % (ce, cc, 1 / (g ** 2).sum(), med(veh), med(pool3), *np.quantile(bm, [0.05, 0.95]), (pool3 > veh).sum(), n, med(pool3 - veh), sh.min(), sh.max(), np.median(sh), (sh > 50).sum()))
            L.append("      per row: vehicle %s | random line %s | share %s" % (row(veh), row(pool3), row(sh, "%.0f")))
            L.append("      example: vehicle %.1f, random line %.1f, share %.0f" % (veh[j0], pool3[j0], sh[j0]))
            key = "%02.0f_%02.0f" % (100 * ce, 100 * cc)
            save.update({"veh_" + key: veh, "pooled_" + key: pool3, "share_" + key: sh})

        # --- (2) C fixed for a line and a year
        r = pool.map(given_c, [(U[i], K[i], nom, N_C) for i in range(len(K))] + [(Un, Kn, nom, N_CN)], chunksize=4)
        P, Y = np.array([x[0] for x in r]), np.array([x[1] for x in r])
        a = {"independent": np.tensordot(w, year(P[:-1]), 1), "fixed": np.tensordot(w, Y[:-1], 1)}
        b = {"independent": year(P[-1]), "fixed": Y[-1]}
        L.append("(2) C independent from run to run or fixed for a year on a line; annual target 1e-3; stored: vehicle %.1f, random line %.1f, example %.1f and %.1f" % (np.median(s["veh_year"][2]), np.median(s["year_margins"][2]), s["veh_year"][2][j0], s["year_margins"][2][j0]))
        for k in a:
            x, y = marg(b[k], 1e-3), marg(a[k], 1e-3)
            t = at_(a[k], x)
            L.append("   %-11s vehicle %s; random line %s; larger on %d rows; probability in a year at the gain of the vehicle alone %.2g-%.2g (median %.3f) | example: %.1f and %.1f, probability %.3f"
                     % (k, med(x), med(y), (y > x).sum(), t.min(), t.max(), np.median(t), x[j0], y[j0], t[j0]))
            L.append("      per row: vehicle %s | random line %s | probability %s" % (row(x), row(y), row(t, "%.2g")))
            save.update({"c_%s_veh" % k: x, "c_%s_line" % k: y, "c_%s_prob" % k: t})
        L.append("   check, independent minus stored: vehicle %s | random line %s" % (row(save["c_independent_veh"] - s["veh_year"][2], "%+.1f"), row(save["c_independent_line"] - s["year_margins"][2], "%+.1f")))
        t = at_(a["fixed"], s["veh_year"][2])
        L.append("   probability in a year with C fixed at the stored gain of the vehicle alone (independent runs): median %.3f, example %.3f" % (np.median(t), t[j0]))

    # --- (3) rows behind the medians
    ym = s["year_margins"]
    e = ym[2] - ym[1]
    L.append("(3) from 1e-2 to 1e-3 in a year: %.1f-%.1f points (median %.1f), below 4 on %d rows | per row %s" % (e.min(), e.max(), np.median(e), (e < 4).sum(), row(e)))
    z = np.load(results.path(tmp, "tube_settle"))
    x, y = 100 * (1 - z["0_1_up"] / z["0_1_lim"]), s["pooled"]
    xv, yv = 100 * (1 - z["0_1_veh"] / z["0_1_lim"]), s["veh"][list(s["betas"]).index(3.0)]
    L.append("   settling, below its nominal limit, against stability, below the boundary: random line %s and %s; difference %.1f to %+.1f points, median of its size %.1f, within 5 points on %d rows; vehicle %s and %s, difference %.1f to %+.1f"
             % (med(x), med(y), (x - y).min(), (x - y).max(), np.median(abs(x - y)), (abs(x - y) < 5).sum(), med(xv), med(yv), (xv - yv).min(), (xv - yv).max()))
    L.append("   settling per row %s | stability per row %s | example %.1f and %.1f | random line above the vehicle on %d rows" % (row(x), row(y), x[j0], y[j0], (x > xv).sum()))
    f = lambda a: np.sort(a[1:] / a[:-1])[::-1][:4]
    L.append("   largest ratios of neighbouring rows: stability boundary %s, nominal limit of the settling %s, its pooled frontier %s" % tuple(row(f(a), "%.2f") for a in (nom, z["0_1_lim"], z["0_1_up"])))
    g = nom * (1 - ym[2] / 100) / rigid
    L.append("   gain for 1e-3 in a year over the limit of a rigid tube %.1f-%.0f (median %.1f), per row %s | example: limit %.3g V/m, ratio %.1f" % (g.min(), g.max(), np.median(g), row(g), rigid[j0], g[j0]))
    save.update(settle_line=x, settle_vehicle=xv, over_rigid=g)

    # --- (4) variance explained by single variables and by E/rho
    v = np.array([np.exp(ct.ln_weight(u)) for u in U])
    v /= v.sum(axis=1, keepdims=True)
    r = 100 * cv_r2(fac, w, np.einsum("gv,gvr->gr", v, lk))
    k = (rows > 0.68e4) & (rows < 1.3e4) | (rows > 1.95e4)
    L.append("(4) variance between the guideways explained out of sample (%%): single variables %s | with a function of E/rho %s" % (row(r[0], "%.0f"), row(r[1], "%.0f")))
    L.append("   rows Kd 0.7-1.25 and 2.0-3.0e4: single variables %.0f-%.0f (median %.0f), with E/rho %.0f-%.0f (median %.0f)" % (r[0][k].min(), r[0][k].max(), np.median(r[0][k]), r[1][k].min(), r[1][k].max(), np.median(r[1][k])))
    save.update(rows=rows, r2=r)
    L.append("%.0f s" % (time.time() - t0))
    print("\n".join(L))
    out = results.path(tmp, "tube_assumptions")
    np.savez(out, **save)
    with open(out[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
