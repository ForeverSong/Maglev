"""Reliability with a lagging actuator, from the double loops of run_actuator.py.

Usage (from the code folder):   python analyse_actuator.py <results dir> [v080,v030,v125]          (about a minute for all)

As in analyse_lowgain.py: ln hi (upper end of the first stable interval) is represented for every guideway sample by a quadratic function
of the vehicle-level variables, fitted on 48 design points and checked on 12 others, and the two loops are combined with the weights of
pooled_tail_mis.py.  Printed per configuration (PD voltage with an amplifier lag; PD current command with a loop lag) and row:
  nominal     stable interval of the nominal system (current command: in units of the nominal I0/gap) and Omega*/omega1 at the upper end
  margins     distance of the beta = 3 frontier below the nominal upper end, in %: vehicle level only (nominal guideway), and all
              variables pooled with a 90 % bootstrap interval over the guideway samples
  share       share of the guideway level in the variance of ln hi
  direct      pooled margin without surrogates: the 48 design points are a Latin-hypercube sample of the vehicle level (|u| <= 4) and are
              used directly, so that jumps of the limit between branches are kept; no upper end counts as no failure
  valid       share of the guideway distribution on which the held-out error of the surrogate is below 1 %; rows below 95 % are marked x and
              left out of the medians; there the direct estimate applies
For the voltage control the margins and shares without lag on the same rows (pooled_tail_mis.py, joint_cov.py) are given for comparison.
A guideway sample for which some design point has no stable gain or no upper end counts as failed at every gain; the weight of
these samples is printed if there are any.
Output: actuator_<case>[_TAG].npz and .txt.
"""
import glob
import os
import sys
import time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import analyse_lowgain as al  # noqa: E402
import frontier_analysis as fa  # noqa: E402
import joint_cov as jc  # noqa: E402
import pooled_tail_mis as pm  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402
import run_actuator as ra  # noqa: E402
import surrogate as sg  # noqa: E402

P3 = al.P3
LEVELS = (2.0, 3.0, 5.0, 10.0)                          # gains of the current command, in units of I0/gap, at which Pf is printed


def upper(H, x):
    """Gain at which the pooled distribution function H (on the points x of ln Kp) reaches Phi(-3)."""
    return np.nan if H[0] > P3 else np.exp(np.interp(P3, H, x))


def quantile(H, x):
    """The same for a step function H: largest point at which it is still at most Phi(-3)."""
    k = np.searchsorted(H, P3, side="right")
    return np.nan if k == 0 else np.exp(x[min(k, len(x) - 1)])


def one(a):
    """Everything for one speed and one configuration."""
    tmp, case, c, n_boot = a
    kind, tau = ra.CONFIGS[c]
    data, which = [], []
    for k, (tag, _) in enumerate(al.RUNS):
        files = sorted(glob.glob(os.path.join(tmp, "_".join(x for x in ("actuator", results.TAG, case, tag) if x), "g_*.npz")))
        for f in files:
            with np.load(f) as d:
                data.append({q: d[q] for q in ("factors", "U", "n_fit", "rows", "rows_current")} | {q: d["%s_%d" % (q, c)] for q in ("lo", "hi", "fr", "n0")})
        which += [k] * len(files)
    which = np.array(which)
    fac = np.array([d["factors"] for d in data])
    w = pm.weights(fac, al.RUNS, which)
    rows = data[0]["rows_current" if kind == "current" else "rows"]
    hi, lo, n0 = (np.array([d[q] for d in data]) for q in ("hi", "lo", "n0"))
    speed, anchor, _ = ra.CASES[case]
    if kind == "current":
        anchor = 20e-3 * ra.K0
    # nominal guideway
    tab = dict(np.load(os.path.join(tmp, al.TABLES[case])))
    U = np.vstack([np.zeros((1, 4)), sg.design(48, umax=4.0, seed=999), sg.design(12, umax=3.0, seed=4999)])
    r = [ra.windows(rl.vehicle_params(u), tab, rows, anchor, tau, kind) for u in U]
    l0, h0, f0 = (np.array([x[i] for x in r]) for i in range(3))
    bad0 = ~np.isfinite(h0).all(axis=0)
    hh = np.where(bad0, 1.0, h0)
    ch, eh = al.fitted(U[1:], hh[1:], 48)
    veh = np.exp(np.quantile(fa.sample(ch, rl.VEHICLE, al.N_NOM, seed=3), P3, axis=0))
    m_v = np.where(bad0, np.nan, 100 * (1 - veh / hh[0]))
    vs = al.first_order(ch, 50_000)
    # guideway samples
    n = len(rows)
    bad = ~np.isfinite(hi).all(axis=1)                                                              # (sample, row)
    top, low = np.where(np.isfinite(hi), hi, np.nan), np.nanmin(np.where(np.isfinite(hi), hi, np.nan), axis=(0, 1))
    x = [np.linspace(np.log(0.5 * low[j]), np.log(1.5 * np.nanmax(top[:, :, j])), 6000) for j in range(n)]
    F, mean, var, err = np.ones((len(data), n, 6000)), np.full((len(data), n), np.nan), np.full((len(data), n), np.nan), np.empty((len(data), n))
    for g, d in enumerate(data):
        nf = int(d["n_fit"])
        b, err[g] = al.fitted(d["U"][1:], np.where(bad[g], 1.0, hi[g])[1:], nf)
        y = fa.sample(b, rl.VEHICLE, al.N_S, seed=9000 + g)
        for j in np.where(~bad[g])[0]:
            F[g, j] = al.cdf(y[:, j], x[j])
            mean[g, j], var[g, j] = y[:, j].mean(), y[:, j].var()
    err = np.where(bad, 0.0, err)                                                                    # counted as failed, no surrogate used
    valid = (w[:, None] * (err < 0.01)).sum(axis=0) / w.sum()
    rs = np.random.default_rng(5)
    boot = [np.concatenate([rs.choice(np.where(which == k)[0], (which == k).sum()) for k in range(len(al.RUNS)) if (which == k).any()]) for _ in range(n_boot)]
    W = np.vstack([w] + [w * np.bincount(i, minlength=len(w)) for i in boot])                       # first row: all samples; then the bootstrap samples
    W = W / W.sum(axis=1, keepdims=True)
    nom = np.where(np.isfinite(h0[0]), h0[0], np.nan)
    est, bs, share = np.full(n, np.nan), np.full((n_boot, n), np.nan), np.full(n, np.nan)
    # direct estimate: conditional distribution functions from the design points
    nf = int(data[0]["n_fit"])
    xd = [np.unique(np.log(hi[:, 1:nf + 1, j][np.isfinite(hi[:, 1:nf + 1, j])])) for j in range(n)]
    est_d, bs_d, pf_d = np.full(n, np.nan), np.full((n_boot, n), np.nan), np.full((len(LEVELS), n), np.nan)
    for j in range(n):
        v = np.where(np.isnan(hi[:, 1:nf + 1, j]), 0.0, hi[:, 1:nf + 1, j])
        with np.errstate(divide="ignore"):
            lv = np.sort(np.log(v), axis=1)
        Fd = np.array([np.searchsorted(z, xd[j], side="right") for z in lv]) / nf
        H = W @ Fd
        est_d[j] = 100 * (1 - quantile(H[0], xd[j]) / nom[j])
        bs_d[:, j] = [100 * (1 - np.nan_to_num(quantile(h, xd[j])) / nom[j]) for h in H[1:]]
        pf_d[:, j] = [(w * (v < y * (ra.K0 if kind == "current" else np.nan)).mean(axis=1)).sum() / w.sum() for y in LEVELS]
    for j in range(n):
        H = W @ F[:, j]
        est[j] = 100 * (1 - upper(H[0], x[j]) / nom[j])
        bs[:, j] = [100 * (1 - np.nan_to_num(upper(h, x[j])) / nom[j]) for h in H[1:]]
        ok = np.isfinite(mean[:, j])
        mu = np.average(mean[ok, j], weights=w[ok])
        vb, vw = np.average((mean[ok, j] - mu) ** 2, weights=w[ok]), np.average(var[ok, j], weights=w[ok])
        share[j] = vb / (vb + vw)
    good = (valid >= 0.95) & (eh < 0.01) & np.isfinite(est)
    unit = ra.K0 if kind == "current" else 1.0
    q = [pm.norm.cdf(z) for z in (-1.645, 0.0, 1.645)]
    # spread of the nominal-vehicle limit over the guideways: 5, 50 and 95 % quantiles in units of the nominal value
    spread = np.full((3, n), np.nan)
    for j in range(n):
        v = np.where(np.isfinite(hi[:, 0, j]), hi[:, 0, j], np.where(np.isinf(hi[:, 0, j]), np.inf, 0.0))
        o = np.argsort(v)
        cw = np.cumsum(w[o]) / w.sum()
        spread[:, j] = v[o][np.searchsorted(cw, q)] / nom[j]
    L = ["%s, V/Vc = %g, %s, lag %.1f ms: %d + %d guideway samples, row reference other than 1: %d"
         % (case, speed, {"lag": "PD voltage", "current": "PD current command"}[kind], 1e3 * tau, (which == 0).sum(), (which == 1).sum(), (n0 != 1).sum())]
    for j in range(n):
        name = "Kd=%.0f ms I0/gap (rigid limit %.1f)" % (1e3 * rows[j] / ra.K0, rows[j] / tau / ra.K0) if kind == "current" else "Kd=%.1fe5" % (rows[j] / 1e5)
        L.append("   %s%s: nominal %.4g-%.4g (Omega*/omega1 %.2f) | beta=3 margin: vehicle %.1f, all %.1f (%.1f-%.1f) | direct %.1f (%.1f-%.1f) | guideway share %.2f | limit over the guideways 5/50/95 %%: %.2f/%.2f/%.2f of nominal | valid %.1f %%, error on the nominal guideway %.2f %%%s"
                 % ("" if good[j] else "x ", name, l0[0, j] / unit, h0[0, j] / unit, f0[0, j], m_v[j], est[j], *np.quantile(bs[:, j], [0.05, 0.95]), est_d[j], *np.nanquantile(bs_d[:, j], [0.05, 0.95]), share[j], *spread[:, j],
                    100 * valid[j], 100 * eh[j], "" if not bad[:, j].any() else "; no stable gain or no upper end for some vehicles: %d samples, weight %.1e" % (bad[:, j].sum(), w[bad[:, j]].sum() / w.sum())))
    if kind == "current":
        L.append("   direct failure probability at Kp = %s I0/gap, per row: %s" % ("/".join("%g" % y for y in LEVELS), "; ".join("%.0f ms " % (1e3 * rows[j] / ra.K0) + "/".join("%.1e" % y for y in pf_d[:, j]) for j in range(n))))
    ref = None
    if kind == "lag":
        D = jc.load(tmp, case)
        p = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
        jr = [int(np.argmin(abs(p["KDF"] - k))) for k in rows]
        assert np.allclose(p["KDF"][jr], rows)
        jd = [int(np.argmin(abs(D["KDF"] - k))) for k in rows]
        f, _, _, _ = jc.sr.vehicle(tmp, pm.CASES[case][0])
        jv = [int(np.argmin(abs(f["KDF"] - k))) for k in rows]
        ref = np.array([100 * (1 - f["frontier"][3][jv] / p["kdet"][jr]), 100 * (1 - p["est"][1][jr] / p["kdet"][jr]), jc.shares(D["cond"][:, :, jd], D["w"]), p["kdet"][jr]])
        L.append("   boundary against no lag, change in %%: %s" % " ".join("%.1f" % z for z in 100 * (h0[0] / ref[3] - 1)))
        L.append("   without lag, same rows: vehicle %s | all %s | share %s" % tuple(" ".join(s % z for z in y) for s, y in zip(("%.1f", "%.1f", "%.2f"), ref)))
    if good.any():
        z = [np.median(y[good]) for y in (m_v, est, share)]
        b = np.quantile(np.median(bs[:, good], axis=1), [0.05, 0.95])
        L.append("   medians over the %d valid rows: vehicle %.1f, all %.1f [%.1f, %.1f], share %.2f%s"
                 % (good.sum(), z[0], z[1], *b, z[2], "" if ref is None else "; without lag %.1f, %.1f, %.2f" % tuple(np.median(y[good]) for y in ref[:3])))
    L.append("   vehicle level, first-order shares of the variance of ln hi: " + "; ".join("%s %s" % (rv.name, " ".join("%.2f" % z for z in vs[i])) for i, rv in enumerate(rl.VEHICLE)))
    key = "%s_%d" % (case, c)
    save = {"tab_" + key: np.array([rows, l0[0], h0[0], f0[0], m_v, est, *np.quantile(bs, [0.05, 0.95], axis=0), share, valid, good, est_d, *np.nanquantile(bs_d, [0.05, 0.95], axis=0)]), "spread_" + key: spread, "pf_" + key: pf_d}
    if ref is not None:
        save["ref_" + key] = ref
    return L, save


def main(tmp, cases=("v080", "v030", "v125"), n_boot=300):
    from multiprocessing import Pool
    t0 = time.time()
    jobs = [(tmp, case, c, n_boot) for case in cases for c in range(len(ra.CONFIGS))]
    with Pool(min(len(jobs), 12)) as p:
        res = p.map(one, jobs, chunksize=1)
    for case in cases:
        part = [r for r, job in zip(res, jobs) if job[1] == case]
        save = {k: v for _, s in part for k, v in s.items()}
        path = results.path(tmp, "actuator_" + case)
        np.savez(path, configs=np.array(["%s %g" % c for c in ra.CONFIGS]),
                 columns=np.array("Kd lo hi fr m_vehicle m_all m_all_lo m_all_hi share valid good m_direct m_direct_lo m_direct_hi".split()), **save)
        text = "\n".join(y for r, _ in part for y in r)
        with open(path.replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(text)
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else ("v080", "v030", "v125"))
