"""Reliability at small derivative gains (Kd = 0.3-2.0e4 V s/m) from the double loops of run_lowgain.py.

Usage (from the code folder):   python analyse_lowgain.py <results dir>
e.g.  python analyse_lowgain.py ../results                                     (about one minute)
      python analyse_lowgain.py ../results fe 14      FE Floquet check of the two guideway samples with the largest
      contribution to the pooled failure probability on three rows per speed (nominal vehicle): upper end of the window, and rho inside it

At these gains the stable window lies between the divergence boundary and a Hopf-type boundary, and both ends matter: a gain Kp fails
if Kp < lo or Kp > hi.  As in run_double_loop.py, ln lo and ln hi are represented for every guideway sample by quadratic functions of
the four vehicle-level variables, fitted on 48 design points and checked on 12 others.  The two loops are combined with the
weights of pooled_tail_mis.py.  Printed per speed and row:
  window       nominal system, Kp in 1e4 V/m
  margins      distance of the beta = 3 frontier (Phi(-3) quantile of hi) below the nominal upper end, in %: vehicle level only
               (nominal guideway) and all variables pooled with a 90 % bootstrap interval over the guideway samples; and distance
               of the frontier of the lower end (1 - Phi(-3) quantile of lo) above the nominal lower end
  share        share of the guideway-level variables in the variance of ln hi
  best         largest reliability index on the row and the gain at which it is reached (all variables; vehicle level), up to 4.5
A guideway sample for which some design point has no stable gain or no upper end on a row counts as failed at every gain there; the
printed weights of such samples, and of those without a stable gain for the nominal vehicle, show whether this matters.  If they
exceed Phi(-3), the row has no beta = 3 frontier (nan).  Mode fe also evaluates rho at eight gains for the samples of the largest
weight that have no stable gain for the nominal vehicle.
Output: lowgain[_TAG].npz and .txt; mode fe: lowgain_fe[_TAG].txt.
"""
import glob
import os
import sys
import time

import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import frontier_analysis as fa  # noqa: E402
import pooled_tail_mis as pm  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402
import run_lowgain as lg  # noqa: E402
import surrogate as sg  # noqa: E402

TABLES = {"v030": os.path.join("tables", "speed_0p30.npz"), "v080": "gamma_table_v080.npz", "v125": os.path.join("tables", "speed_1p25.npz")}
RUNS = [r for r in pm.RUNS if r[0] in ("", "tailIS")]
N_S, N_NOM, P3 = 10_000, 1_000_000, norm.cdf(-3.0)


def fitted(U, K, n_fit):
    """Coefficients of ln K (rows as columns) from the first n_fit points and the largest held-out error per row."""
    c = fa.fit(U[:n_fit], K[:n_fit], rl.VEHICLE)
    return c, np.abs(np.exp(fa.predict_log(c, U[n_fit:], rl.VEHICLE)) / K[n_fit:] - 1).max(axis=0)


def first_order(c, n=200_000):
    """First-order shares of the vehicle-level variables in the variance of ln hi per row: R^2 of a cubic in each variable alone."""
    U = np.random.default_rng(6).standard_normal((n, 4))
    Y = fa.predict_log(c, U, rl.VEHICLE)
    Y = Y - Y.mean(axis=0)
    out = np.empty((4, Y.shape[1]))
    for i in range(4):
        X = np.vander(norm.cdf(U[:, i]) if rl.VEHICLE[i].name in ("M", "R") else U[:, i], 4)
        out[i] = 1 - ((Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]) ** 2).sum(axis=0) / (Y ** 2).sum(axis=0)
    return out


def cdf(y, x):
    return np.searchsorted(np.sort(y), x) / len(y)


def summary(Fl, Fh, x, w):
    """Frontiers of the lower and upper end and the best index from the weighted distribution functions."""
    L, H = (w[:, None] * Fl).sum(axis=0) / w.sum(), (w[:, None] * Fh).sum(axis=0) / w.sum()
    pf = 1.0 - L + H                                                   # P(lo > Kp) + P(hi < Kp); the two events exclude each other
    i = int(np.argmin(pf))
    up = np.nan if H[0] > P3 else np.exp(np.interp(P3, H, x))
    return np.exp(np.interp(1 - P3, L, x)), up, min(-norm.ppf(max(pf[i], 1e-12)), 4.5), np.exp(x[i])


def rigid(rows, n=2_000_000):
    """Check without surrogates: beta = 3 margins and best index for a rigid guideway, both ends in closed form."""
    from karel_hill import KarelParameters
    p, U = KarelParameters(), np.random.default_rng(11).standard_normal((n, 4))
    f = {v.name: v.x_factor(U[:, i]) for i, v in enumerate(rl.VEHICLE)}
    lo, lo0 = p.R * f["R"] * np.sqrt(p.M * f["M"] * p.g / (p.C * f["C"])), p.R * np.sqrt(p.M * p.g / p.C)
    out = ["rigid guideway, closed form: beta=3 frontier of the lower end %.1f %% above" % (100 * (np.quantile(lo, 1 - P3) / lo0 - 1))]
    for kd in rows:
        hi, hi0 = lo + p.R * f["R"] * p.gap * f["gap"] * kd / (2 * p.C * f["C"]), lo0 + p.R * p.gap * kd / (2 * p.C)
        x = np.linspace(lo0, hi0, 400)
        pf = 1 - cdf(lo, x) + cdf(hi, x)
        out.append("   Kd=%.1fe4: upper end %.2fe4, beta=3 margin %.1f %%, best beta %.2f" % (kd / 1e4, hi0 / 1e4, 100 * (1 - np.quantile(hi, P3) / hi0), min(-norm.ppf(max(pf.min(), 1e-12)), 4.5)))
    return out


def fe(a):
    case, kd, share, f, lo, hi = a
    from dataclasses import replace
    import fe_floquet as ff
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    fac = dict(zip([rv.name for rv in rl.GUIDEWAY], f))
    pp = rl.vehicle_params(np.zeros(4), p0=replace(p0, **{k: getattr(p0, k) * x for k, x in fac.items() if k != "V"}))
    v, n = lg.CASES[case][0], 320 if case == "v030" else 160
    m, S, _ = ff.make_model(M=pp.M, R=pp.R, C=pp.C, gap=pp.gap, EI=pp.EI, rhoA=pp.rhoA, ks=pp.ks, zeta=pp.zeta, speed_ratio=v * fac["V"],
                            speed_reference_vc=p0.Vc, elements_per_span=4, sponge=40.0, sponge_start=0.5)
    if lo is None:
        k = np.geomspace(1.05, 40.0, 8) * pp.R * np.sqrt(pp.M * pp.g / pp.C)
        return k, np.array([ff.spectral_radius(m, S, x, kd, n) for x in k])
    rel = (0.97, 1.0, 1.03)
    lr = np.log([ff.spectral_radius(m, S, r * hi, kd, n) for r in rel])
    k = next((rel[i] - lr[i] * (rel[i + 1] - rel[i]) / (lr[i + 1] - lr[i]) for i in (0, 1) if lr[i] <= 0 < lr[i + 1]), np.nan)
    return k, ff.spectral_radius(m, S, np.sqrt(lo * hi), kd, n)


def main_fe(tmp, nproc=14):
    from multiprocessing import Pool
    d = np.load(results.path(tmp, "lowgain"))
    jobs = [(c, r[0], r[1], r[4:], r[2], r[3]) for c in TABLES if "top_" + c in d.files for r in d["top_" + c]]
    n_up = len(jobs)
    jobs += [(c, r[0], r[1], r[2:], None, None) for c in TABLES if "none_" + c in d.files for r in d["none_" + c]]
    with Pool(nproc, initializer=lg.low_priority) as p:
        res = p.map(fe, jobs, chunksize=1)
    L = ["%s Kd=%.1fe4, no stable gain for the nominal vehicle, weight %.1e, ks %.2f rhoA %.2f zeta %.2f: FE rho at Kp = %s e4: %s"
         % (j[0], j[1] / 1e4, j[2], j[3][0], j[3][2], j[3][3], " ".join("%.2f" % (x / 1e4) for x in r[0]), " ".join("%.4f" % x for x in r[1]))
         for j, r in zip(jobs[n_up:], res[n_up:])]
    jobs, res = jobs[:n_up], res[:n_up]
    for c in TABLES:
        s = [(j, r) for j, r in zip(jobs, res) if j[0] == c]
        if s:
            k = np.array([r[0] for _, r in s])
            L.append("%s: %d combinations of row and governing guideway sample: FE upper end against classifier %+.2f to %+.2f %%, not bracketed %d; largest rho inside the window %.4f"
                     % (c, len(s), 100 * (np.nanmin(k) - 1), 100 * (np.nanmax(k) - 1), np.isnan(k).sum(), max(r[1] for _, r in s)))
            L += ["   Kd=%.1fe4 share %.2f ks %.2f rhoA %.2f zeta %.2f: window %.2f-%.2fe4, FE %+.2f %%, rho inside %.4f"
                  % (j[1] / 1e4, j[2], j[3][0], j[3][2], j[3][3], j[4] / 1e4, j[5] / 1e4, 100 * (r[0] - 1), r[1]) for j, r in s]
    with open(results.path(tmp, "lowgain_fe").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def main(tmp, n_boot=300):
    t0, L, save = time.time(), [], {}
    rows = lg.ROWS
    for case in TABLES:
        data, which = [], []
        for k, (tag, _) in enumerate(RUNS):
            files = sorted(glob.glob(os.path.join(tmp, "_".join(x for x in ("lowgain", results.TAG, case, tag) if x), "g_*.npz")))
            data += [np.load(f) for f in files]
            which += [k] * len(files)
        if not data:
            continue
        which = np.array(which)
        fac = np.array([d["factors"] for d in data])
        w = pm.weights(fac, RUNS, which)
        lo, hi, n0 = (np.array([d[k] for d in data]) for k in ("lo", "hi", "n0"))
        frc = np.array([d["fr"] for d in data])
        nogain, noend = np.isnan(lo), np.isinf(hi)
        L.append("%s: %d + %d guideway samples, effective sample size %.0f; %d design points and rows: no stable gain %d (weighted share %.1e), no upper end %d, "
                 "row reference other than 1: %d; Omega*/omega1 at the upper end %.3f-%.3f"
                 % (case, (which == 0).sum(), (which == 1).sum(), w.sum() ** 2 / (w ** 2).sum(), lo.size, nogain.sum(),
                    (w[:, None, None] * nogain).sum() / (w.sum() * lo[0].size), noend.sum(), (n0 != 1).sum(), np.nanmin(frc), np.nanmax(frc)))
        # nominal guideway
        tab = dict(np.load(os.path.join(tmp, TABLES[case])))
        U = np.vstack([np.zeros((1, 4)), sg.design(48, umax=4.0, seed=999), sg.design(12, umax=3.0, seed=4999)])
        r = [lg.windows(rl.vehicle_params(u), tab, rows, lg.CASES[case][1]) for u in U]
        l0, h0 = np.array([x[0] for x in r]), np.array([x[1] for x in r])
        cl, el = fitted(U[1:], l0[1:], 48)
        ch, eh = fitted(U[1:], h0[1:], 48)
        Yl, Yh = fa.sample(cl, rl.VEHICLE, N_NOM, seed=3), fa.sample(ch, rl.VEHICLE, N_NOM, seed=3)
        x = [np.linspace(np.log(0.7 * l0[0, j]), np.log(1.6 * h0[0, j]), 3000) for j in range(len(rows))]
        veh = [summary(cdf(Yl[:, j], x[j])[None], cdf(Yh[:, j], x[j])[None], x[j], np.ones(1)) for j in range(len(rows))]
        # guideway samples
        Fl, Fh, mean, var, err = ([], [], [], [], [])
        for g, d in enumerate(data):
            bad = (nogain[g] | noend[g]).any(axis=0)
            A, B = np.where(bad, 1.0, lo[g]), np.where(bad, 1.0, hi[g])
            nf = int(d["n_fit"])
            a, ea = fitted(d["U"][1:], A[1:], nf)
            b, eb = fitted(d["U"][1:], B[1:], nf)
            y1, y2 = fa.sample(a, rl.VEHICLE, N_S, seed=9000 + g), fa.sample(b, rl.VEHICLE, N_S, seed=9000 + g)
            Fl.append([np.ones(3000) if bad[j] else cdf(y1[:, j], x[j]) for j in range(len(rows))])      # no stable gain: failed everywhere
            Fh.append([np.ones(3000) if bad[j] else cdf(y2[:, j], x[j]) for j in range(len(rows))])
            mean.append(np.where(bad, np.nan, y2.mean(axis=0)))
            var.append(np.where(bad, np.nan, y2.var(axis=0)))
            err.append(np.maximum(ea, eb))
        Fl, Fh, mean, var, err = (np.array(q) for q in (Fl, Fh, mean, var, err))
        good = (w[:, None] * (err < 0.01)).sum(axis=0) / w.sum()
        rs = np.random.default_rng(5)
        boot = [np.concatenate([rs.choice(np.where(which == k)[0], (which == k).sum()) for k in range(len(RUNS))]) for _ in range(n_boot)]
        out, top, none = np.full((len(rows), 12), np.nan), [], []
        for j, kd in enumerate(rows):
            est = summary(Fl[:, j], Fh[:, j], x[j], w)
            bs = np.array([summary(Fl[i, j], Fh[i, j], x[j], w[i])[1] for i in boot])
            bs = np.where(np.isnan(bs), 0.0, bs)                                                    # no frontier: margin of 100 %
            some, nom = (nogain | noend)[:, :, j].any(axis=1), nogain[:, 0, j]
            if some.any():
                L.append("   Kd=%.1fe4: no stable gain (or no upper end) for some vehicles on %d guideway samples, weight %.1e; for the nominal vehicle on %d, weight %.1e; their ks %.2f-%.2f, zeta %.2f-%.2f"
                         % (kd / 1e4, some.sum(), w[some].sum() / w.sum(), nom.sum(), w[nom].sum() / w.sum(), fac[some, 0].min(), fac[some, 0].max(), fac[some, 3].min(), fac[some, 3].max()))
                none += [np.r_[kd, w[i] / w.sum(), fac[i]] for i in np.where(nom)[0][np.argsort(-w[nom])][:3]]
            if kd in (5e3, 1e4, 2e4) and np.isfinite(est[1]):
                c = w * Fh[:, j, int(np.searchsorted(x[j], np.log(est[1])))]
                top += [np.r_[kd, c[i] / c.sum(), lo[i][0, j], hi[i][0, j], fac[i]] for i in np.argsort(-c)[:2]]
            ok = np.isfinite(mean[:, j])
            mu = np.average(mean[ok, j], weights=w[ok])
            vb, vw = np.average((mean[ok, j] - mu) ** 2, weights=w[ok]), np.average(var[ok, j], weights=w[ok])
            m = [100 * (1 - q / h0[0, j]) for q in (veh[j][1], est[1], np.quantile(bs, 0.95), np.quantile(bs, 0.05))]
            up = [100 * (q / l0[0, j] - 1) for q in (veh[j][0], est[0])]
            out[j] = (l0[0, j], h0[0, j], *m, *up, vb / (vb + vw), est[2], est[3], veh[j][2])
            L.append("   Kd=%.1fe4: window %.2f-%.2f | upper end, beta=3 margin: vehicle %.1f, all %.1f (%.1f-%.1f), ratio %.2f | lower end: vehicle %.1f, all %.1f | "
                     "guideway share %.2f | best beta %.2f at Kp %.2fe4 (vehicle level %.2f) | held-out error < 1 %% on %.1f %% of the distribution"
                     % (kd / 1e4, l0[0, j] / 1e4, h0[0, j] / 1e4, *m, m[1] / m[0], *up, out[j, 8], est[2], est[3] / 1e4, veh[j][2], 100 * good[j]))
        save[case], save["top_" + case] = out, np.array(top)
        if none:
            save["none_" + case] = np.array(none)
        save[case + "_err_nominal"] = np.array([el, eh])
        fo = first_order(ch)
        save["shares_vehicle_" + case] = fo
        L.append("   vehicle level only, first-order shares of the variance of ln hi: " + "; ".join("%s %.2f-%.2f" % (rv.name, fo[i].min(), fo[i].max()) for i, rv in enumerate(rl.VEHICLE)))
        L.append("   held-out error on the nominal guideway: lower end at most %.2f %%, upper end %.2f %%" % (100 * el.max(), 100 * eh.max()))
    L += rigid(rows)
    save["rows"], save["columns"] = rows, np.array("lo hi m_vehicle m_all m_all_lo m_all_hi up_vehicle up_all share beta_best kp_best beta_best_vehicle".split())
    np.savez(results.path(tmp, "lowgain"), **save)
    with open(results.path(tmp, "lowgain").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main_fe(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 14) if len(sys.argv) > 2 and sys.argv[2] == "fe" else main(sys.argv[1])
