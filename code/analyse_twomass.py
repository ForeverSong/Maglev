"""Reliability for a vehicle with secondary suspension, from the double loops of run_twomass.py.

Usage (from the code folder):   python analyse_twomass.py <results dir> [v030,v080,v125]          (about a minute)

Evaluation as in analyse_actuator.py: ln hi (upper end of the first stable interval) is represented for every guideway sample by a
quadratic function of the vehicle-level variables (48 design points, 12 held-out points), and the two loops are combined with the
weights of pooled_tail_mis.py.  Per configuration of two_mass.CONFIGS, and for the single mass on the same rows:
  nominal   upper end for the nominal system, its ratio to that of the single mass, and Omega*/omega1
  margins   distance of the beta = 3 frontier below the nominal upper end, in %: vehicle level only (nominal guideway), all variables
            pooled (90 % bootstrap interval over the guideway samples), and pooled without surrogates (design points used directly)
  share     share of the guideway level in the variance of ln hi
  valid     share of the guideway distribution on which the held-out error is below 1 %; rows below 95 % are marked x and left out of the
            medians of the surrogate results
Output: twomass[_TAG].npz and .txt.
"""
import glob
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import analyse_lowgain as al  # noqa: E402
import analyse_actuator as aa  # noqa: E402
import frontier_analysis as fa  # noqa: E402
import pooled_tail_mis as pm  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402
import run_twomass as rt  # noqa: E402
import surrogate as sg  # noqa: E402
import two_mass as tm  # noqa: E402

COLS = "Kd lo hi fr m_vehicle m_all m_all_lo m_all_hi share valid good m_direct m_direct_lo m_direct_hi".split()


def one(a):
    tmp, case, c, n_boot = a
    from karel_hill import KarelParameters
    data, which = [], []
    for k, (tag, _) in enumerate(al.RUNS):
        files = [f for f in sorted(glob.glob(os.path.join(tmp, "_".join(x for x in ("twomass", results.TAG, case, tag) if x), "g_*.npz"))) if ".part" not in f]
        for f in files:
            with np.load(f) as d:
                data.append((d["factors"], d["U"], d["hi_%d" % c], d["n0_%d" % c]))
        which += [k] * len(files)
    which, fac = np.array(which), np.array([d[0] for d in data])
    w = pm.weights(fac, al.RUNS, which)
    hi, n0 = np.array([d[2] for d in data]), np.array([d[3] for d in data])                          # (sample, point, row)
    speed, anchor, rows = rt.CASES[case]
    n, p0 = len(rows), KarelParameters()
    # nominal guideway
    single = c == len(tm.CONFIGS)
    if single:
        tab, dyn = dict(np.load(os.path.join(tmp, al.TABLES[case]))), None
    else:
        tab, masks = tm.table(p0, speed * p0.Vc)
        tab, dyn = tm.select(tab, masks[c]), tm.Dyn(tm.CONFIGS[c], p0.M)
    U = np.vstack([np.zeros((1, 4)), sg.design(48, umax=4.0, seed=999), sg.design(12, umax=3.0, seed=4999)])
    r = [tm.windows(rl.vehicle_params(u), tab, rows, anchor, dyn) for u in U]
    l0, h0, f0 = (np.array([x[i] for x in r]) for i in range(3))
    bad0 = ~np.isfinite(h0).all(axis=0)
    hh = np.where(bad0, 1.0, h0)
    ch, eh = al.fitted(U[1:], hh[1:], 48)
    veh = np.exp(np.quantile(fa.sample(ch, rl.VEHICLE, al.N_NOM, seed=3), al.P3, axis=0))
    m_v = np.where(bad0, np.nan, 100 * (1 - veh / hh[0]))
    # guideway samples
    bad = ~np.isfinite(hi).all(axis=1)
    top = np.where(np.isfinite(hi), hi, np.nan)
    x = [np.linspace(np.log(0.5 * np.nanmin(top[:, :, j])), np.log(1.5 * np.nanmax(top[:, :, j])), 6000) for j in range(n)]
    F, mean, var, err = np.ones((len(data), n, 6000)), np.full((len(data), n), np.nan), np.full((len(data), n), np.nan), np.empty((len(data), n))
    for g, d in enumerate(data):
        b, err[g] = al.fitted(d[1][1:], np.where(bad[g], 1.0, hi[g])[1:], 48)
        y = fa.sample(b, rl.VEHICLE, al.N_S, seed=9000 + g)
        for j in np.where(~bad[g])[0]:
            F[g, j] = al.cdf(y[:, j], x[j])
            mean[g, j], var[g, j] = y[:, j].mean(), y[:, j].var()
    err = np.where(bad, 0.0, err)
    valid = (w[:, None] * (err < 0.01)).sum(axis=0) / w.sum()
    rs = np.random.default_rng(5)
    boot = [np.concatenate([rs.choice(np.where(which == k)[0], (which == k).sum()) for k in range(len(al.RUNS)) if (which == k).any()]) for _ in range(n_boot)]
    W = np.vstack([w] + [w * np.bincount(i, minlength=len(w)) for i in boot])
    W = W / W.sum(axis=1, keepdims=True)
    nom = np.where(np.isfinite(h0[0]), h0[0], np.nan)
    est, bs, share, est_d, bs_d = np.full(n, np.nan), np.full((n_boot, n), np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full((n_boot, n), np.nan)
    for j in range(n):
        H = W @ F[:, j]
        est[j] = 100 * (1 - aa.upper(H[0], x[j]) / nom[j])
        bs[:, j] = [100 * (1 - np.nan_to_num(aa.upper(h, x[j])) / nom[j]) for h in H[1:]]
        ok = np.isfinite(mean[:, j])
        mu = np.average(mean[ok, j], weights=w[ok])
        vb, vw = np.average((mean[ok, j] - mu) ** 2, weights=w[ok]), np.average(var[ok, j], weights=w[ok])
        share[j] = vb / (vb + vw)
        v = np.where(np.isnan(hi[:, 1:49, j]), 0.0, hi[:, 1:49, j])
        xd = np.unique(np.log(v[np.isfinite(v) & (v > 0)]))
        with np.errstate(divide="ignore"):
            Fd = np.array([np.searchsorted(np.sort(np.log(z)), xd, side="right") for z in v]) / 48
        H = W @ Fd
        est_d[j] = 100 * (1 - aa.quantile(H[0], xd) / nom[j])
        bs_d[:, j] = [100 * (1 - np.nan_to_num(aa.quantile(h, xd)) / nom[j]) for h in H[1:]]
    good = (valid >= 0.95) & (eh < 0.01) & np.isfinite(est)
    name = "single mass" if single else "frame share %.2f, cabin %.2f Hz, damping ratio %.2f" % tuple(tm.CONFIGS[c])
    L = ["%s, V/Vc = %g, %s: %d + %d guideway samples, row reference other than 1: %d of %d" % (case, speed, name, (which == 0).sum(), (which == 1).sum(), (n0 != 1).sum(), n0.size)]
    lo, up = np.quantile(bs, [0.05, 0.95], axis=0)
    lod, upd = np.nanquantile(bs_d, [0.05, 0.95], axis=0)
    for j in range(n):
        L.append("   %sKd=%.1fe5: nominal %.3e (Omega*/omega1 %.2f) | beta=3 margin: vehicle %.1f, all %.1f (%.1f-%.1f), direct %.1f (%.1f-%.1f) | guideway share %.2f | valid %.1f %%, error on the nominal guideway %.2f %%%s"
                 % ("" if good[j] else "x ", rows[j] / 1e5, h0[0, j], f0[0, j], m_v[j], est[j], lo[j], up[j], est_d[j], lod[j], upd[j], share[j], 100 * valid[j], 100 * eh[j],
                    "" if not bad[:, j].any() else "; no stable gain or no upper end for some vehicles: %d samples, weight %.1e" % (bad[:, j].sum(), w[bad[:, j]].sum() / w.sum())))
    if good.any():
        b = np.quantile(np.median(bs[:, good], axis=1), [0.05, 0.95])
        L.append("   medians over the %d valid rows: vehicle %.1f, all %.1f [%.1f, %.1f], share %.2f" % (good.sum(), np.median(m_v[good]), np.median(est[good]), *b, np.median(share[good])))
    b = np.nanquantile(np.nanmedian(bs_d, axis=1), [0.05, 0.95])
    L.append("   medians over all %d rows: direct %.1f [%.1f, %.1f], share %.2f (range %.2f-%.2f; above one half on %d rows)"
             % (n, np.nanmedian(est_d), *b, np.nanmedian(share), np.nanmin(share), np.nanmax(share), (share > 0.5).sum()))
    return L, {"tab_%s_%d" % (case, c): np.array([rows, l0[0], h0[0], f0[0], m_v, est, lo, up, share, valid, good, est_d, lod, upd])}


def main(tmp, cases=("v030", "v080", "v125"), n_boot=300, nproc=12):
    from multiprocessing import Pool
    t0, nc = time.time(), len(tm.CONFIGS) + 1
    jobs = [(tmp, case, c, n_boot) for case in cases for c in range(nc)]
    with Pool(min(len(jobs), nproc)) as p:
        res = p.map(one, jobs, chunksize=1)
    save = {k: v for _, s in res for k, v in s.items()}
    text = [y for r, _ in res for y in r]
    for case in cases:
        s = save["tab_%s_%d" % (case, nc - 1)]
        for c in range(nc - 1):
            t = save["tab_%s_%d" % (case, c)]
            both = (t[10] > 0) & (s[10] > 0)
            text.append("%s configuration %d: nominal upper end %.2f-%.2f of that of the single mass (median %.2f); on the %d rows valid for both, medians two-mass | single: vehicle %.1f | %.1f, all %.1f | %.1f, share %.2f | %.2f"
                        % (case, c, (t[2] / s[2]).min(), (t[2] / s[2]).max(), np.median(t[2] / s[2]), both.sum(), *(z for i in (4, 5, 8) for z in ((np.median(t[i][both]), np.median(s[i][both])) if both.any() else (np.nan, np.nan)))))
    path = results.path(tmp, "twomass")
    np.savez(path, configs=np.array(tm.CONFIGS), columns=np.array(COLS), **save)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(text) + "\n")
    print("\n".join(text))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else ("v030", "v080", "v125"))
