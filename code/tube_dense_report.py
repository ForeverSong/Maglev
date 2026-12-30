"""Evaluation of tube_dense.py: margins, shares and annual targets of the steel tube on 41 values of Kd (Sections 6.1 and 6.2, Fig. 1, Fig. 5, Tables 3 and 4, Supplement S11).

Usage (from the code folder):   python tube_dense_report.py <results dir> nominal              nominal boundary on the 41 rows and on a fine grid -> tube_dense_nominal.npz (2 min)
                                python tube_dense_report.py <results dir> report [n_processes]  -> tube_dense_<TAG>.npz and .txt (about a minute with 6 processes)
                                append partial to use the finished samples only (test of this script)

The estimates are those of tube_loss.py (pooled frontier, frontier met for 95 % of the guideways, shares) and tube_design.py (annual targets, vehicle only,
fixed margins, scatter of the steel) with the same weights.  Medians are taken over the rows, which are 5-7 % apart in Kd; the same medians over every second
row and over the ten rows show how far they depend on the choice of the rows.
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
import tube_dense as de  # noqa: E402
import tube_design as td  # noqa: E402
import tube_lines as tl  # noqa: E402
import tube_steel as st  # noqa: E402

P3, N_BOOT = norm.cdf(-3.0), 200
STEEL = (("0.05, 0.05 (Table 2)", {}), ("E, rho 0.03", {"EI": 0.03, "rhoA": 0.03}))
med = lambda x: "%.1f-%.1f (median %.1f)" % (np.min(x), np.max(x), np.median(x))
row = lambda x, f="%.1f": " ".join(f % y for y in x)


def nominal(tmp):
    """Nominal boundary by the adaptive quadrature with the tolerance of check_tube_steel_nominal.py."""
    import tube_quad as tq
    import tube_shell as ts
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell%d" % st.H
    import run_tube as rt
    p, (rows, _) = st.steel(), de.rows41()
    ten, *s = rt.setting(tl.CF, ts.tube(h=1e-3 * st.H).M)
    tab = tq.build(p, rt.SPEED, tm.fractions(rt.SPEED, p.L, (tm.CONFIGS[1],))[0], N=rt.N_SHELL[tl.CF], tol=2e-4)
    fine = np.unique(np.concatenate([rows, np.geomspace(rows[0], rows[-1], 161)]))
    lo, hi, om, _ = tm.windows(p, tab, fine, *s)
    i = np.searchsorted(fine, rows)
    G = np.zeros_like(tab["H"])
    rigid = tm.windows(p, dict(tab, H=G), rows, *s)[1]
    np.savez(os.path.join(tmp, "tube_dense_nominal.npz"), rows=rows, nom=hi[i], low=lo[i], fine=fine, nom_fine=hi, rigid=rigid)
    with np.load(os.path.join(tmp, "tube_steel_nominal.npz")) as d:
        print("ten rows over tube_steel_nominal.npz minus 1:", np.abs(hi[i][de.rows41()[1]] / d["nom_1000"] - 1).max())
    print("nominal (1e5):", row(hi[i] / 1e5, "%.3g"), "| rigid over nominal: %.3f-%.3f" % ((rigid / hi[i]).min(), (rigid / hi[i]).max()))


def conditional(a):
    """Conditional frontiers of guideway samples at the indices of conditional_tail.BETAS."""
    import conditional_tail as ct
    return [ct.quantiles(u, k) for u, k in zip(*a)]


def pooled_boot(a):
    """Pooled quantile at Phi(-3) of one row for the counts C (bootstrap, guideway) of the guideways, and for the reweighted guideways."""
    k, v, w = a                                                         # (guideway, vehicle), weights of the vehicles, (case, guideway)
    o = np.argsort(k, axis=None)
    g, x, u = o // k.shape[1], k.ravel()[o], v.ravel()[o]
    n = int(0.25 * len(x))                                              # the quantile lies far below the first quarter
    out = np.empty(len(w))
    for i, c in enumerate(w):
        s = np.cumsum(c[g[:n]] * u[:n])
        out[i] = x[min(np.searchsorted(s, P3 * c.sum()), n - 1)]
    return out


def main(tmp, nproc=6, partial=False):
    import analyse_tube_shell as at
    import conditional_tail as ct
    import pooled_tail_mis as pm
    import results
    import tube_loss as tls
    from run_lowgain import low_priority
    t0, L, save = time.time(), [], {}
    which, fac, w = at.load(tmp, st.H)[1:]
    d, (rows, ten) = de.folder(tmp), de.rows41()
    files = [f for f in sorted(glob.glob(os.path.join(d, "g_*.npz"))) if ".part" not in f]
    idx = np.array([int(os.path.basename(f)[2:6]) for f in files])
    if not partial:
        assert np.array_equal(idx, np.arange(len(fac)))
    D = []
    for f in files:
        with np.load(f) as z:
            D.append({k: z[k] for k in ("factors", "U", "K", "bad")})
    which, fac, w = which[idx], fac[idx], w[idx] / w[idx].sum()
    assert np.allclose([x["factors"] for x in D], fac)
    F = []
    for f in sorted(glob.glob(os.path.join(d, "nominal_*.npz"))):
        if ".part" not in f:
            with np.load(f) as z:
                F.append((z["U"], z["K"]))
    Un, Kn = (np.concatenate(x) for x in zip(*F))
    K = np.array([np.where(np.isnan(x["K"]), 0.0, x["K"]) for x in D])
    v = np.array([np.exp(ct.ln_weight(x["U"])) / len(x["U"]) for x in D])
    with np.load(os.path.join(tmp, "tube_dense_nominal.npz")) as z:
        nom = z["nom"]
        assert np.allclose(z["rows"], rows)
        rigid = z["rigid"] / nom
    B, n = list(ct.BETAS), len(rows)
    b3, b56 = B.index(3.0), B.index(5.6)
    m = lambda x: 100 * (1 - x / nom)
    veh = m(ct.quantiles(Un, Kn))
    rng = np.random.default_rng(12)
    C = [w]
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(np.where(which == k)[0], (which == k).sum()) for k in (0, 1)])
        C.append(np.bincount(i, minlength=len(w)) * w)
    base = pm.logdens(fac, {})
    C += [w * np.exp(pm.logdens(fac, over) - base) for _, over in STEEL]
    C = np.array(C)
    with Pool(nproc, initializer=low_priority) as pool:
        q = np.array(pool.map(pooled_boot, [(K[:, :, j], v, C) for j in range(n)], chunksize=1)).T            # (case, row)
        Q = np.array(sum(pool.map(conditional, [([D[i]["U"] for i in p], [D[i]["K"] for i in p]) for p in np.array_split(np.arange(len(D)), 24) if len(p)]), []))
        vn = v / v.sum(axis=1, keepdims=True)
        P = np.concatenate(pool.map(td.cdf, [(K[i], vn[i], nom) for i in np.array_split(np.arange(len(K)), 24) if len(i)]))
    pool3, bm, steel3 = m(q[0]), m(q[1:N_BOOT + 1]), m(q[N_BOOT + 1:])
    c95 = np.array([[ct.wq(Q[:, b, j], w, 0.05) for j in range(n)] for b in range(len(B))])
    c95 = 100 * (1 - c95 / nom)
    sh, first = tls.share(K, v, w, nom, fac)
    rest = 1 - np.clip(first, 0, None).sum(axis=0)                      # of the variance between the guideways

    A = -np.expm1(st.RUNS_YEAR * np.log1p(-P))
    a, run = np.tensordot(w, A, 1), np.tensordot(w, P, 1)
    ym = 100 * (1 - np.array([td.front(a, y) for y in td.TARGETS]))
    yb = np.empty((N_BOOT, len(td.TARGETS), n))
    for i in range(N_BOOT):
        c = C[1 + i]
        pb = np.tensordot(c / c.sum(), A, 1)
        yb[i] = [100 * (1 - td.front(pb, y)) for y in td.TARGETS]
    k3 = td.TARGETS.index(1e-3)
    at_ = lambda p, g: np.array([np.interp(g[j] if np.ndim(g) else g, td.Q, p[:, j]) for j in range(n)])
    VB = np.array(B, float)
    vy = np.array([[np.interp(-norm.ppf(-np.expm1(np.log1p(-y) / st.RUNS_YEAR)), VB, veh[:, j]) for j in range(n)] for y in td.TARGETS])
    true = np.array([at_(a, 1 - x / 100) for x in vy])
    ystd = np.array([100 * (1 - td.front(np.tensordot(c / c.sum(), A, 1), 1e-3)) for c in C[N_BOOT + 1:]])

    iv = lambda x: "%.1f-%.1f" % tuple(np.quantile(np.median(x, axis=1), [0.05, 0.95]))
    sub = lambda x: "every second row %.1f and %.1f, ten rows %.1f" % (np.median(x[::2]), np.median(x[1::2]), np.median(x[ten]))
    L += ["steel tube, loss factor, suspension and lag 0.2 ms: %d rows, %d guideway samples with %d vehicles, %d on the nominal guideway; row reference other than 1: %d; vehicles without a stable gain or gap: %d"
          % (n, len(D), K.shape[1], len(Un), sum(int(x["bad"]) for x in D), int((K == 0).any(axis=2).sum())),
          "Kd (1e4 V s/m): " + row(rows / 1e4, "%.3g"),
          "nominal boundary (1e5): " + row(nom / 1e5, "%.3g") + " | falls from one row to the next on %d of %d steps; rigid tube over nominal %.3f-%.3f" % ((np.diff(nom) < 0).sum(), n - 1, rigid.min(), rigid.max())]
    for name, x, e in (("vehicle level, beta = 3", veh[b3], ""), ("vehicle level, beta = 5.6", veh[b56], ""), ("vehicle level, annual 1e-3", vy[k3], ""),
                       ("pooled, beta = 3", pool3, "90 %% interval of the median %s; " % iv(bm)), ("95 % of the guideways, beta = 3", c95[b3], ""), ("95 % of the guideways, beta = 5.6", c95[b56], "")):
        L.append("%s: %s; %s%s | per row %s" % (name, med(x), e, sub(x), row(x)))
    L.append("   pooled above the vehicle level on %d of %d rows, by %s points" % ((pool3 > veh[b3]).sum(), n, med(pool3 - veh[b3])))
    for i, y in enumerate(td.TARGETS):
        L.append("annual frontier %.0e: %s; 90 %% interval of the median %s; %s | per row %s" % (y, med(ym[i]), iv(yb[:, i]), sub(ym[i]), row(ym[i])))
        L.append("   only the vehicle counted: margin %s; probability in a year on a random line %.2g-%.2g, median %.3f (%s) | per row %s"
                 % (med(vy[i]), true[i].min(), true[i].max(), np.median(true[i]), "every second row %.3f and %.3f, ten rows %.3f" % tuple(np.median(x) for x in (true[i][::2], true[i][1::2], true[i][ten])), row(true[i], "%.2g")))
    L.append("   annual 1e-3 above that of the vehicle alone on %d of %d rows" % ((ym[k3] > vy[k3]).sum(), n))
    for name, x in (("pooled beta = 3", pool3), ("95 %, beta = 3", c95[b3]), ("95 %, beta = 5.6", c95[b56])):
        y = at_(a, 1 - x / 100)
        L.append("probability in a year on the frontier %s: %.2g-%.2g, median %.3g; per run beta %.2f-%.2f | per row %s" % (name, y.min(), y.max(), np.median(y), -norm.ppf(at_(run, 1 - x / 100)).max(), -norm.ppf(at_(run, 1 - x / 100)).min(), row(y, "%.2g")))
    L.append("share of the guideway level: %.0f-%.0f %% (median %.0f), above one half on %d of %d rows, from Kd = %.3g on without exception | per row %s"
             % (100 * sh.min(), 100 * sh.max(), 100 * np.median(sh), (sh > 0.5).sum(), n, rows[np.flatnonzero(sh <= 0.5)[-1] + 1] if (sh <= 0.5).any() else rows[0], row(100 * sh, "%.0f")))
    L.append("   first-order shares within it (%%): %s" % "; ".join("%s %.1f-%.1f: %s" % (g, 100 * f.min(), 100 * f.max(), row(100 * f, "%.0f")) for g, f in zip(at.GW, first)))
    L.append("   leading variable: %s" % " ".join(at.GW[int(i)] for i in first.argmax(axis=0)))
    L.append("   interactions, share of the total variance (%%): %s" % row(100 * sh * np.clip(rest, 0, None), "%.0f"))
    L.append("fixed margin on every row")
    for g in td.MARGINS:
        y, r = at_(a, 1 - g), at_(run, 1 - g)
        L.append("   %.0f %%: at least beta = 3 on %d of %d rows, annual 1e-3 on %d; probability in a year up to %.2g, median %.2g | beta per row %s" % (100 * g, (r <= P3).sum(), n, (y <= 1e-3).sum(), y.max(), np.median(y), row(-norm.ppf(r), "%.1f")))
    for i, (name, _) in enumerate(STEEL):
        c = C[N_BOOT + 1 + i]
        L.append("CoV of E and rho %s: effective guideways %.0f | pooled beta = 3 %s; %s; above the vehicle level on %d rows | annual 1e-3 %s; %s; above that of the vehicle alone on %d rows"
                 % (name, c.sum() ** 2 / (c ** 2).sum(), med(steel3[i]), sub(steel3[i]), (steel3[i] > veh[b3]).sum(), med(ystd[i]), sub(ystd[i]), (ystd[i] > vy[k3]).sum()))
    # --- the example of Section 6.2 (Table 4) and the weight of single guideways on the annual frontier
    j0 = int(np.argmin(abs(rows - td.KD0)))
    x = [int(np.searchsorted(td.Q, 1 - y / 100)) for y in ym[k3]]
    t = np.array([w * A[:, i, j] for j, i in enumerate(x)])
    L.append("largest share of one guideway in the probability in a year on the frontier for 1e-3: %.2f-%.2f" % ((t.max(axis=1) / t.sum(axis=1)).min(), (t.max(axis=1) / t.sum(axis=1)).max()))
    L.append("example: Kd %.3g V s/m, nominal boundary Kp* = %.4g V/m; annual 1e-3 90 %% interval %.1f-%.1f; with E, rho 0.03 %.1f" % (rows[j0], nom[j0], *np.quantile(yb[:, k3, j0], [0.05, 0.95]), ystd[1][j0]))
    table = []
    for name, y in (("nominal boundary", 0.0), ("beta = 3, vehicle only", veh[b3][j0]), ("annual 1e-3, vehicle only", vy[k3][j0]), ("fixed 20 %", 20.0), ("beta = 3, random line", pool3[j0]),
                    ("beta = 5.6 on 95 % of the lines", c95[b56][j0]), ("annual 1e-3, random line", ym[k3][j0])):
        g = 1 - y / 100
        i = min(int(np.searchsorted(td.Q, g)), len(td.Q) - 1)
        table.append((y, g * nom[j0], -norm.ppf(np.interp(g, td.Q, run[:, j0])), np.interp(g, td.Q, a[:, j0]), w @ (A[:, i, j0] > 1e-3)))
        L.append("   %-32s margin %5.1f %%, Kp %.3g V/m, beta %.2f per run, in a year %.2g; share of the lines above 1e-3 in a year %.3f" % (name, *table[-1]))
    if len(D) == len(at.load(tmp, st.H)[2]):                            # ten rows against the stored results of the ten-row samples
        with np.load(results.path(tmp, "tube_loss")) as o, np.load(results.path(tmp, "tube_design")) as g:
            for name, x, y in (("nominal boundary (%)", 100 * nom[ten] / o["nom_loss"], np.full(10, 100.0)), ("vehicle beta = 3", veh[b3][ten], o["veh_loss"][b3]), ("pooled beta = 3", pool3[ten], o["m_all_loss"]),
                               ("95 %, 3", c95[b3][ten], o["c95_loss"][b3]), ("95 %, 5.6", c95[b56][ten], o["c95_loss"][b56]), ("share (%)", 100 * sh[ten], 100 * o["share_loss"]),
                               ("annual 1e-3", ym[k3][ten], g["year_margins"][k3]), ("vehicle, annual 1e-3", vy[k3][ten], g["veh_year"][k3])):
                L.append("check, ten rows minus tube_loss.py and tube_design.py, %s: largest %.2f points | %s" % (name, np.abs(x - y).max(), row(x - y, "%+.2f")))
    L.append("%.0f s" % (time.time() - t0))
    print("\n".join(L))
    if True:
        out = results.path(tmp, "tube_dense") if not partial else os.path.join(d, "report_partial.npz")
        np.savez(out, rows=rows, ten=ten, nom=nom, rigid=rigid, betas=np.array(B), veh=veh, pooled=pool3, boot=bm, c95=c95, share=sh, first=first, variables=np.array(at.GW), year_targets=np.array(td.TARGETS),
                 year_margins=ym, year_boot=yb, veh_year=vy, veh_true=true, q=td.Q, year=a, run=run, steel3=steel3, steel_year=ystd, example=np.array(table))
        with open(out[:-4] + ".txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    s = [x for x in sys.argv if x != "partial"]
    if len(s) < 3:
        raise SystemExit(__doc__)
    if s[2] == "nominal":
        nominal(s[1])
    else:
        main(s[1], int(s[3]) if len(s) > 3 else 6, "partial" in sys.argv)
