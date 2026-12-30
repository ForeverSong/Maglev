"""Design of one pair of gains for the steel tube from stored samples (Sections 6.1 and 6.2, Fig. 1, Fig. 5, Table 4, Supplement S11): annual targets, fixed margins, scatter of
the steel, and the numbers of the example at KD0.  No classifier runs: samples of tube_loss.py and tube_steel.py.

Usage (from the code folder):   python tube_design.py <results dir>        about half a minute with 6 processes -> tube_design_<TAG>.npz and .txt
"""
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

KD0 = 1.4e4                                                             # V s/m, row of the example
TARGETS = (1e-1, 1e-2, 1e-3, 1e-4)                                      # probability of an unstable run on a random line in a year
MARGINS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
STEEL = (("0.05, 0.05 (Table 2)", {}), ("E 0.03", {"EI": 0.03}), ("rho 0.03", {"rhoA": 0.03}), ("E, rho 0.03", {"EI": 0.03, "rhoA": 0.03}), ("E 0.03, rho 0.02", {"EI": 0.03, "rhoA": 0.02}))
Q = np.geomspace(0.25, 1.6, 1200)                                       # gains over the nominal boundary
N_BOOT = 200
row = lambda x, f="%.1f": " ".join(f % y for y in x)


def cdf(a):
    """Probability per run (guideway, gain, row) at the gains Q nom for the boundaries K (guideway, vehicle, row) with the weights v of the vehicles."""
    K, v, nom = a
    P = np.empty((len(K), len(Q), len(nom)))
    for i in range(len(K)):
        for j in range(len(nom)):
            o = np.argsort(K[i, :, j])
            c = np.append(0.0, np.cumsum(v[i][o]))
            P[i, :, j] = np.minimum(c[np.searchsorted(K[i, o, j], Q * nom[j])], 1 - 1e-15)
    return P


def front(p, y):
    """Largest gain Q per row with the probability p (gain, row) up to y."""
    return np.array([Q[max(int(np.argmax(p[:, j] > y)) - 1, 0)] if (p[:, j] > y).any() else Q[-1] for j in range(p.shape[1])])


def main(tmp, nproc=6):
    import analyse_lowgain as al
    import pooled_tail_mis as pm
    import results
    import tube_lines as tl
    import tube_steel as st
    import tube_steel_report as r
    from run_lowgain import low_priority
    t0, L, save = time.time(), [], {}
    K, v, which, fac, w, rows = r.loss_samples(tmp)
    v = v / v.sum(axis=1, keepdims=True)
    with np.load(results.path(tmp, "tube_loss")) as d, np.load(results.path(tmp, "tube_steel")) as s:
        nom, B = d["nom_loss"], list(d["betas"])
        veh, c95, m_all = d["veh_loss"][B.index(3.0)], d["c95_loss"][B.index(5.6)], d["m_all_loss"]
        VB, VM = np.array(B, float), np.array(d["veh_loss"], float)
        prior, F = s["prior"], s["F_dfx"]
    D, _ = tl.read(tl.folder(tmp, "steel_pool", st.H))
    Kp = np.array([np.where(np.isnan(x["K"]), 0.0, x["K"]) for x in D])
    U = np.array([x["U"] for x in D])
    vp = np.exp(-0.5 * (U ** 2).sum(axis=2) * (1 - 1 / tl.SIGMA ** 2))
    vp /= vp.sum(axis=1, keepdims=True)
    fp = np.vstack([[x["factors"] for x in D], fac])
    W = pm.weights(fp, [al.RUNS[0], al.RUNS[1], ("pool", tl.OVER)], np.concatenate([np.full(len(D), 2), which]))
    n32 = Kp.shape[1]
    with Pool(nproc, initializer=low_priority) as pool:
        P = np.concatenate(pool.map(cdf, [(K[i], v[i], nom) for i in np.array_split(np.arange(len(K)), 24)]))
        v32 = v[:, :n32] / v[:, :n32].sum(axis=1, keepdims=True)
        P32 = np.concatenate(pool.map(cdf, [(K[i][:, :n32], v32[i], nom) for i in np.array_split(np.arange(len(K)), 12)]))
        PP = np.concatenate(pool.map(cdf, [(Kp[i], vp[i], nom) for i in np.array_split(np.arange(len(Kp)), 24)]))
    year = lambda P: -np.expm1(st.RUNS_YEAR * np.log1p(-P))
    A, A32, AP = year(P), year(P32), year(PP)
    j0 = int(np.argmin(abs(rows - KD0)))
    med = lambda m: "%.1f-%.1f (median %.1f)" % (m.min(), m.max(), np.median(m))

    # --- annual targets
    a, wn = np.tensordot(w, A, 1), W / W.sum()
    a32, ap = np.tensordot(w, A32, 1), np.tensordot(wn, np.concatenate([AP, A32]), 1)
    rng, boot = np.random.default_rng(12), []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(np.where(which == m)[0], (which == m).sum()) for m in (0, 1)])
        c = np.bincount(i, minlength=len(w)) * w
        p = np.tensordot(c / c.sum(), A, 1)
        boot.append([front(p, y) for y in TARGETS])
    boot = 100 * (1 - np.array(boot))
    L.append("frontier for a target of the probability that a random line has an unstable run among %.0e in a year; 400 guideways with %d vehicles" % (st.RUNS_YEAR, K.shape[1]))
    ym = []
    for n, y in enumerate(TARGETS):
        f = front(a, y)
        m = 100 * (1 - f)
        ym.append(m)
        x = [int(np.searchsorted(Q, z)) for z in f]
        t = np.array([w * A[:, x[j], j] for j in range(len(rows))])
        lo, hi = np.quantile(np.median(boot[:, n], axis=1), [0.05, 0.95])
        L.append("   %.0e (beta %.1f): margin %s, 90 %% interval of the median %.1f-%.1f, per row %s | row of the example %.1f (%.1f-%.1f) | largest share of one guideway in it %s"
                 % (y, -norm.ppf(y), med(m), lo, hi, row(m), m[j0], *np.quantile(boot[:, n, j0], [0.05, 0.95]), row(t.max(axis=1) / t.sum(axis=1), "%.2f")))
        m1, m2 = 100 * (1 - front(a32, y)), 100 * (1 - front(ap, y))
        L.append("            check with %d further guideways, %d vehicles on every guideway: margin %s, per row %s | the 400 guideways alone with %d vehicles: %s, per row %s | difference per row %s"
                 % (len(D), n32, med(m2), row(m2), n32, med(m1), row(m1), row(m2 - m1)))
    ym = np.array(ym)
    save.update(year_targets=np.array(TARGETS), year_margins=ym, year_boot=boot)

    # --- the same target if only the vehicle is counted (nominal guideway, margins of tube_loss.py per index)
    vy = []
    for y in TARGETS:
        b = -norm.ppf(-np.expm1(np.log1p(-y) / st.RUNS_YEAR))
        vy.append([np.interp(b, VB, VM[:, j]) for j in range(len(rows))])
        x = np.array([np.interp(1 - vy[-1][j] / 100, Q, a[:, j]) for j in range(len(rows))])
        L.append("   only the vehicle counted, %.0e (beta %.2f per run): margin %s, per row %s | probability in a year on a random line %s, median %.2f"
                 % (y, b, med(np.array(vy[-1])), row(vy[-1]), row(x, "%.2g"), np.median(x)))
        save["veh_year_true_%.0e" % y] = x
    vy = np.array(vy)
    save.update(veh_year=vy, veh_betas=VB, veh_margins=VM)

    # --- fixed margins
    run = np.tensordot(w, P, 1)
    at = lambda p, q: np.array([np.interp(q[j] if np.ndim(q) else q, Q, p[:, j]) for j in range(len(rows))])
    L.append("a fixed margin on every row")
    for m in MARGINS:
        L.append("   %.0f %%: beta per run %s, at least 3 on %d of %d rows | probability in a year %s %%" % (100 * m, row(-norm.ppf(at(run, 1 - m)), "%.2f"), (at(run, 1 - m) <= r.P3).sum(), len(rows), row(100 * at(a, 1 - m), "%.2g")))
    save.update(fixed=np.array(MARGINS), fixed_run=np.array([at(run, 1 - m) for m in MARGINS]), fixed_year=np.array([at(a, 1 - m) for m in MARGINS]))

    # --- scatter of the steel
    x = np.concatenate([Kp.reshape(-1, len(rows)), K.reshape(-1, len(rows))])
    g = np.concatenate([np.repeat(np.arange(len(D)), n32), np.repeat(len(D) + np.arange(len(K)), K.shape[1])])
    vv, od = np.concatenate([vp.ravel(), v.ravel()]), np.argsort(x, axis=0)

    def pooled(u):
        m = []
        for j in range(len(rows)):
            c = np.cumsum(u[g[od[:, j]]] * vv[od[:, j]])
            m.append(100 * (1 - x[od[min(np.searchsorted(c, r.P3 * c[-1]), len(x) - 1), j], j] / nom[j]))
        return np.array(m)

    base, base4 = pm.logdens(fp, {}), pm.logdens(fac, {})
    L.append("coefficients of variation of E and rho; pooled beta = 3 from all %d guideways, annual target 1e-3 from the 400; vehicle level %s, per row %s" % (len(fp), med(veh), row(veh)))
    for n, (name, over) in enumerate(STEEL):
        u, u4 = W * np.exp(pm.logdens(fp, over) - base), w * np.exp(pm.logdens(fac, over) - base4)
        m, y = pooled(u), 100 * (1 - front(np.tensordot(u4 / u4.sum(), A, 1), 1e-3))
        L.append("   %-22s effective guideways %4.0f, %3.0f | beta = 3: %s, per row %s, above the vehicle level on %d rows | annual 1e-3: %s, per row %s"
                 % (name, u.sum() ** 2 / (u ** 2).sum(), u4.sum() ** 2 / (u4 ** 2).sum(), med(m), row(m), (m > veh).sum(), med(y), row(y)))
        save["steel_%d" % n], save["steel_year_%d" % n] = m, y

    # --- the example
    test = 100 * (1 - np.median(F, axis=0) / nom)
    L.append("example: Kd %.3g V s/m, nominal boundary Kp* = %.4g V/m" % (rows[j0], nom[j0]))
    for name, m in (("deterministic boundary", 0.0), ("beta = 3, vehicle only", veh[j0]), ("beta = 3, all variables", m_all[j0]), ("beta = 5.6 on 95 % of the lines", c95[j0]),
                    ("annual 1e-3, vehicle only", vy[2, j0]), ("annual 1e-2", ym[1, j0]), ("annual 1e-3", ym[2, j0]), ("annual 1e-4", ym[3, j0]), ("fixed 10 %", 10.0), ("fixed 20 %", 20.0)):
        q = 1 - m / 100
        i = min(int(np.searchsorted(Q, q)), len(Q) - 1)
        L.append("   %-32s margin %5.1f %%, Kp %.3g V/m: probability per run %.2g (beta %.2f), in a year on a random line %.2g; share of the lines with an annual probability above 1e-3 %.3f, above 0.5 %.3f"
                 % (name, m, q * nom[j0], np.interp(q, Q, run[:, j0]), -norm.ppf(np.interp(q, Q, run[:, j0])), np.interp(q, Q, a[:, j0]), w @ (A[:, i, j0] > 1e-3), w @ (A[:, i, j0] > 0.5)))
    L.append("   commissioning test: beta = 3 margin before %.1f, median line %.1f %%; gain on average %+.1f %%, 5-95 %% of the lines %+.0f to %+.0f %%; lower on %.0f %% of the lines"
             % (100 * (1 - prior[j0] / nom[j0]), test[j0], 100 * (F[:, j0].mean() / prior[j0] - 1), *(100 * (np.quantile(F[:, j0], [0.05, 0.95]) / prior[j0] - 1)), 100 * (F[:, j0] < prior[j0]).mean()))
    save.update(rows=rows, nom=nom, q=Q, run=run, year=a, j0=j0, veh=veh, m_all=m_all, c95=c95, test=test, F0=F[:, j0], prior0=prior[j0])
    L.append("%.0f s" % (time.time() - t0))
    print("\n".join(L))
    out = results.path(tmp, "tube_design")
    np.savez(out, **save)
    with open(out[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
