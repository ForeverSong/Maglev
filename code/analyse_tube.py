"""Reliability for the tube guideway at 1000 km/h, from the double loops of run_tube.py, and the critical frequency behind the difference to the
reference guideway.

Usage (from the code folder):   python analyse_tube.py <results dir> [n_processes]          (about 1.5 min)

1. Per configuration of run_tube.CONFIGS and row, with the evaluation of analyse_twomass.py: nominal upper end, beta = 3 margins (vehicle level
   only, all variables pooled with 90 % bootstrap interval, pooled without surrogates, 95 % of the guideways) and guideway share.
2. Elasticities e = d ln Kp* / d ln x of the nominal boundary (central differences, 1 %) for the tube and for the reference guideway, the
   first-order standard deviations of ln Kp* of the two levels, and the frequency of the largest harmonic of the magnet displacement at the
   boundary relative to the cut-off frequency sqrt(ks / (L rhoA)) of the supported beam.
3. Nominal boundary for the tube at 200-1000 km/h.
Output: tube[_TAG].npz and .txt; with RESS_TUBE=vacuum tubevac[_TAG] (pre-stress due to the vacuum; without the reference guideway).
"""
import glob
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import analyse_actuator as aa  # noqa: E402
import analyse_lowgain as al  # noqa: E402
import frontier_analysis as fa  # noqa: E402
import pooled_tail_mis as pm  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402
import run_tube as rt  # noqa: E402
import surrogate as sg  # noqa: E402

NAMES = ("single mass, ideal voltage", "suspension, amplifier lag 0.2 ms", "suspension, current command 1 ms")
H = 0.01
SD = {rv.name: float(np.std(np.log(rv.x_factor(np.random.default_rng(1).standard_normal(400_000))))) for rv in tuple(rl.GUIDEWAY) + tuple(rl.VEHICLE)}
GW, VEH = [rv.name for rv in rl.GUIDEWAY], [rv.name for rv in rl.VEHICLE]
CASES = {"tube": None, "v030": (0.3, np.array([1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.4, 3.0, 4.0]) * 1e5, 2.0e5), "v080": (0.8, np.array([1.0, 1.4, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]) * 1e5, 2.4e5),
         "v125": (1.25, np.array([1.0, 1.3, 1.6, 2.2, 2.8, 3.5, 4.0]) * 1e5, 2.2e5)}

if rt.NAME != "tube":
    CASES = {"tube": None}


def loops(a):
    """Reliability of configuration c."""
    tmp, c, n_boot = a
    import gamma_fast as gf
    import two_mass as tm
    data, which = [], []
    for k, (tag, _) in enumerate(al.RUNS):
        files = [f for f in sorted(glob.glob(os.path.join(tmp, "_".join(x for x in (rt.NAME, results.TAG, tag) if x), "g_*.npz"))) if ".part" not in f]
        for f in files:
            with np.load(f) as d:
                data.append((d["factors"], d["U"], d["hi_%d" % c], d["n0_%d" % c]))
        which += [k] * len(files)
    which, fac = np.array(which), np.array([d[0] for d in data])
    w, hi, n0 = pm.weights(fac, al.RUNS, which), np.array([d[2] for d in data]), np.array([d[3] for d in data])
    p0 = gf.tube()
    s = rt.setting(c, p0.M)
    rows, n = s[0], len(s[0])
    tab = rt.table(p0, rt.SPEED)
    U = np.vstack([np.zeros((1, 4)), sg.design(48, umax=4.0, seed=999), sg.design(12, umax=3.0, seed=4999)])
    r = [tm.windows(rl.vehicle_params(u, p0=p0), tab, *s) for u in U]
    l0, h0, f0 = (np.array([x[i] for x in r]) for i in range(3))
    ch, eh = al.fitted(U[1:], h0[1:], 48)
    m_v = 100 * (1 - np.exp(np.quantile(fa.sample(ch, rl.VEHICLE, al.N_NOM, seed=3), al.P3, axis=0)) / h0[0])
    bad = ~np.isfinite(hi).all(axis=1)
    top = np.where(np.isfinite(hi), hi, np.nan)
    x = [np.linspace(np.log(0.5 * np.nanmin(top[:, :, j])), np.log(1.5 * np.nanmax(top[:, :, j])), 6000) for j in range(n)]
    F, mean, var, q3, err = np.ones((len(data), n, 6000)), np.full((len(data), n), np.nan), np.full((len(data), n), np.nan), np.full((len(data), n), -np.inf), np.empty((len(data), n))
    for g, d in enumerate(data):
        b, err[g] = al.fitted(d[1][1:], np.where(bad[g], 1.0, hi[g])[1:], 48)
        y = fa.sample(b, rl.VEHICLE, al.N_S, seed=9000 + g)
        for j in np.where(~bad[g])[0]:
            F[g, j] = al.cdf(y[:, j], x[j])
            mean[g, j], var[g, j], q3[g, j] = y[:, j].mean(), y[:, j].var(), np.quantile(y[:, j], al.P3)
    valid = (w[:, None] * (np.where(bad, 0.0, err) < 0.01)).sum(axis=0) / w.sum()
    rs = np.random.default_rng(5)
    boot = [np.concatenate([rs.choice(np.where(which == k)[0], (which == k).sum()) for k in np.unique(which)]) for _ in range(n_boot)]
    W = np.vstack([w] + [w * np.bincount(i, minlength=len(w)) for i in boot])
    W = W / W.sum(axis=1, keepdims=True)
    out = {k: np.full(n, np.nan) for k in "m_all lo up m_dir lod upd m_95 share".split()}
    for j in range(n):
        m = lambda z: 100 * (1 - np.asarray(z) / h0[0, j])
        q = m([np.nan_to_num(aa.upper(h, x[j])) for h in W @ F[:, j]])
        out["m_all"][j], (out["lo"][j], out["up"][j]) = q[0], np.quantile(q[1:], [0.05, 0.95])
        v = np.where(np.isnan(hi[:, 1:49, j]), 0.0, hi[:, 1:49, j])
        xd = np.unique(np.log(v[np.isfinite(v) & (v > 0)]))
        with np.errstate(divide="ignore"):
            Fd = np.array([np.searchsorted(np.sort(np.log(z)), xd, side="right") for z in v]) / 48
        q = m([np.nan_to_num(aa.quantile(h, xd)) for h in W @ Fd])
        out["m_dir"][j], (out["lod"][j], out["upd"][j]) = q[0], np.quantile(q[1:], [0.05, 0.95])
        o = np.argsort(q3[:, j])
        out["m_95"][j] = m(np.exp(q3[o, j][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.05)]))
        ok = np.isfinite(mean[:, j])
        mu = np.average(mean[ok, j], weights=w[ok])
        vb, vw = np.average((mean[ok, j] - mu) ** 2, weights=w[ok]), np.average(var[ok, j], weights=w[ok])
        out["share"][j] = vb / (vb + vw)
    good = (valid >= 0.95) & (eh < 0.01)
    L = ["tube, %s: %d + %d guideway samples, row reference other than 1: %d of %d" % (NAMES[c], (which == 0).sum(), (which == 1).sum(), (n0 != 1).sum(), n0.size)]
    for j in range(n):
        L.append("   %sKd=%.4g: nominal %.3e (Omega*/omega1 %.2f) | beta=3 margin: vehicle %.1f, all %.1f (%.1f-%.1f), direct %.1f (%.1f-%.1f), 95 %% of the guideways %.1f | guideway share %.2f | valid %.1f %%, error on the nominal guideway %.2f %%%s"
                 % ("" if good[j] else "x ", rows[j], h0[0, j], f0[0, j], m_v[j], *(out[k][j] for k in "m_all lo up m_dir lod upd m_95 share".split()), 100 * valid[j], 100 * eh[j],
                    "" if not bad[:, j].any() else "; no stable gain or no upper end for some vehicles: %d samples, weight %.1e" % (bad[:, j].sum(), w[bad[:, j]].sum() / w.sum())))
    L.append("   medians over the %d valid rows: vehicle %.1f, all %.1f, 95 %% of the guideways %.1f, share %.2f; over all %d rows: direct %.1f (range %.1f-%.1f), share %.2f (range %.2f-%.2f)"
             % (good.sum(), *(np.median(z[good]) if good.any() else np.nan for z in (m_v, out["m_all"], out["m_95"], out["share"])), n, np.median(out["m_dir"]), out["m_dir"].min(), out["m_dir"].max(), np.median(out["share"]), out["share"].min(), out["share"].max()))
    return L, {"%s_%d" % (k, c): v for k, v in dict(rows=rows, nom=h0[0], lower=l0[0], fr=f0[0], m_veh=m_v, valid=valid, good=good, **out).items()}


def dominant(p, tab, kd, kp, fr, dyn, tau, kind):
    """Frequency (rad/s) of the largest harmonic of the magnet displacement at the boundary."""
    import actuator as ac
    i, om1 = int(np.argmin(np.abs(tab["frac"] - fr))), 2.0 * np.pi * float(tab["V"]) / p.L
    EA3, A1, _, P, R4, S4, T = ac.matrices(p, float(tab["V"]), tab["frac"][[i]] * om1, tab["H"][[i]], tab["cp"], int(tab["N"]), int(tab["cp_order"]), int(tab["gamma_order"]), tau, kind, dyn)
    ev, vec = np.linalg.eig(np.linalg.solve(R4[0], EA3[0] @ np.linalg.solve(A1, P[0] - A1 @ np.linalg.solve(EA3[0], kd * S4[0] + T[0]))))
    k = int(np.argmax(np.abs(vec[:, np.argmin(np.abs(ev - kp))]))) - int(tab["N"])
    return abs((tab["frac"][i] + k) * om1)


def elastic(a):
    """Upper ends for one guideway-level variable changed by s H; the unchanged guideway also carries the vehicle-level variables."""
    case, var, s = a
    import gamma_fast as gf
    import two_mass as tm
    from karel_hill import KarelParameters
    tube = case == "tube"
    p = gf.tube() if tube else KarelParameters()
    V = rt.SPEED if tube else CASES[case][0] * p.Vc
    p, V = (p, V * (1 + s * H)) if var == "V" else (replace(p, **{var: getattr(p, var) * (1 + s * H)}), V)
    tab = rt.table(p, V) if tube else gf.build(p, V)
    out = {}
    for c in range(len(rt.CONFIGS) if tube else 1):
        st = rt.setting(c, gf.tube().M) if tube else (CASES[case][1], CASES[case][2], None, 0.0, "lag")
        w = tm.windows(p, tab, *st)
        out[c, var, s] = w[1]
        if s == 0:
            out[c, "f"] = np.array([dominant(p, tab, kd, h, f, *st[2:]) if np.isfinite(h) else np.nan for kd, h, f in zip(st[0], w[1], w[2])])
            for v in VEH:
                for q in (-1, 1):
                    out[c, v, q] = tm.windows(replace(p, **{v: getattr(p, v) * (1 + q * H)}), tab, *st)[1]
    return case, out


def frequency(res):
    from karel_hill import KarelParameters
    import gamma_fast as gf
    L, save = [], {}
    for case in CASES:
        D = {}
        for c, o in res:
            if c == case:
                D.update(o)
        p = gf.tube() if case == "tube" else KarelParameters()
        wc = np.sqrt(p.ks / p.L / p.rhoA)
        for c in range(len(rt.CONFIGS) if case == "tube" else 1):
            rows = rt.setting(c, p.M)[0] if case == "tube" else CASES[case][1]
            e = {v: np.log(D[c, v, 1] / D[c, v, -1]) / np.log((1 + H) / (1 - H)) for v in GW + VEH}
            sg_, sv = (np.sqrt(sum((e[v] * SD[v]) ** 2 for v in lv)) for lv in (GW, VEH))
            ratio = D[c, "f"] / wc
            L.append("%s: cut-off %.1f rad/s; first-order standard deviation of ln Kp*, guideway and vehicle level" % ("tube, " + NAMES[c] if case == "tube" else case, wc))
            for j, kd in enumerate(rows):
                L.append("   Kd %.4g: critical frequency %.0f rad/s, %.1f times the cut-off | %s | guideway %.3f, vehicle %.3f, share %.2f"
                         % (kd, D[c, "f"][j], ratio[j], " ".join("%s %+.2f" % (v, e[v][j]) for v in GW + VEH), sg_[j], sv[j], sg_[j] ** 2 / (sg_[j] ** 2 + sv[j] ** 2)))
            t = "%s_%d" % (case, c)
            save.update({"f_rows_" + t: rows, "f_ratio_" + t: ratio, "f_guideway_" + t: sg_, "f_vehicle_" + t: sv, "f_elast_" + t: np.array([e[v] for v in GW + VEH])})
    return L, save


def gf_tube_mass():
    import gamma_fast as gf
    return gf.tube().M


KMH = ((200, 16), (300, 14), (400, 14), (500, 12), (600, 10), (700, 8), (800, 8), (900, 7), (1000, 7))                    # speed, harmonics N


def speed(a):
    """Nominal upper ends of all configurations at one speed."""
    import gamma_fast as gf
    import two_mass as tm
    kmh, N = a
    p, V = gf.tube(), kmh / 3.6
    tab = gf.build(p, V, frac=tm.fractions(V, p.L, (tm.CONFIGS[1],))[0], N=N, **rt.GRID)
    return [tm.windows(p, tab, *rt.setting(c, p.M))[1] for c in range(len(rt.CONFIGS))]


def main(tmp, nproc=22, n_boot=300):
    t0 = time.time()
    with Pool(nproc) as pool:
        q = pool.map_async(elastic, [(c, v, s) for c in CASES for v, s in [("ks", 0)] + [(v, s) for v in GW for s in (-1, 1)]], chunksize=1)
        res = pool.map(loops, [(tmp, c, n_boot) for c in range(len(rt.CONFIGS))], chunksize=1)
        L2, s2 = frequency(q.get())
        sp = pool.map(speed, KMH, chunksize=1)
    for c in range(len(rt.CONFIGS)):
        h = np.array([x[c] for x in sp])                                          # (speed, row)
        s2["kmh_%d" % c] = h
        L2.append("tube, %s: nominal upper end at %s km/h relative to that at 1000 km/h" % (NAMES[c], " ".join("%d" % k[0] for k in KMH)))
        L2 += ["   Kd %.4g: %s | smallest %.2f" % (kd, " ".join("%.2f" % z for z in r), r.min()) for kd, r in zip(rt.setting(c, gf_tube_mass())[0], (h / h[-1]).T)]
    L, save = [y for r, _ in res for y in r] + L2, {k: v for _, s in res for k, v in s.items()}
    path = results.path(tmp, rt.NAME)
    np.savez(path, names=np.array(NAMES), variables=np.array(GW + VEH), **save, **s2)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 22)
