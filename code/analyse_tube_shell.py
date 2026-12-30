"""Reliability for the evacuated steel tube with wall modes at 1000 km/h, from the double loops of run_tube.py with RESS_TUBE=shell16 and shell22
(Section 6.1, Supplement S11).

Usage (from the code folder):   python analyse_tube_shell.py <results dir> [n_processes] [walls]          (about 5 min with 22 processes)

The boundary of the tube jumps where another circumferential mode takes over, so that no surrogates are used: the pooled distribution of Kp* consists
of the 48 vehicle samples of every guideway sample, with the weights of pooled_tail_mis.py, and the vehicle level alone is integrated with N_VEH
vehicles on the nominal guideway, drawn from a normal distribution widened by SIGMA.
Per wall, configuration of run_tube.CONFIGS and row: nominal boundary, critical frequency, beta = 3 margins (vehicle level, all variables with 90 %
bootstrap interval), share of the guideway level in the variance of ln Kp*, share of the variance between the guideways that a cubic in one variable
explains, frontier of the lower end of the stable interval, factor in Kd between the beta = 3 frontier and the nominal boundary at the same Kp,
range of the frontiers of the single guideways, and for voltage control the nominal boundary at 200-1000 km/h and on a fine grid of Kd.
Output: tube_shell_<TAG>.npz and .txt.
"""
import glob
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

NAMES = ("single mass, ideal voltage", "suspension, amplifier lag 0.2 ms", "suspension, current command 1 ms")
KMH = (200, 300, 400, 500, 600, 700, 800, 900, 1000)
N_VEH, SIGMA, CHUNK = 6000, 1.5, 60
GW = ("ks", "EI", "rhoA", "zeta", "V")
FINE = np.geomspace(0.25, 3.0, 87) * 1e4                                # V s/m
CAP = 10                                                                # cap of Kp*/nominal in the variance shares (stable intervals without an upper end)


def setup(h):
    os.environ["RESS_TUBE"] = "shell%d" % h
    for m in ("run_tube", "analyse_tube"):                             # the wall thickness is read on import
        sys.modules.pop(m, None)
    import run_tube as rt
    return rt


_TAB = {}


def table(h, kmh=1000):
    """Nominal table; harmonics up to about 900 rad/s (1950 rad/s at 1000 km/h for the current command)."""
    if (h, kmh) not in _TAB:
        import tube_shell as ts
        rt = setup(h)
        V = kmh / 3.6
        _TAB[h, kmh] = rt.table(ts.tube(h=1e-3 * h), V, N=18 if kmh == 1000 else int(np.ceil(700.0 / (2 * np.pi * V / 16.0))))
    return _TAB[h, kmh]


def vehicles(a):
    """Boundaries of configurations 0-2 on the nominal guideway for one chunk of vehicles."""
    h, k = a
    import reliability as rl
    import tube_shell as ts
    rt, p0 = setup(h), ts.tube(h=1e-3 * h)
    u = SIGMA * np.random.default_rng([77, k]).standard_normal((CHUNK, 4))
    r = [[rt.windows(rl.vehicle_params(x, p0=p0), table(h), c, p0.M)[1] if c < 2 or i % 3 == 0 else None for c in range(3)] for i, x in enumerate(u)]
    return [(np.array([x for x, y in zip(u, r) if y[c] is not None]), np.array([y[c] for y in r if y[c] is not None])) for c in range(3)]


def nominal(a):
    """Nominal lower and upper ends and critical frequencies at one speed; kmh = 0: upper ends at 1000 km/h on the fine grid."""
    h, kmh = a
    import analyse_tube as at
    import tube_shell as ts
    import two_mass as tm
    rt, p0 = setup(h), ts.tube(h=1e-3 * h)
    tab, out = table(h, kmh or 1000), []
    for c in range(3 if kmh == 1000 else 2):
        s = rt.setting(c, p0.M)
        if kmh in (0, 1000):
            tab = ts.reduce(table(h), rt.N_SHELL[c])
        if kmh == 0:
            out.append(tm.windows(p0, tab, FINE, *s[1:])[1])
            continue
        lo, hi, f, _ = tm.windows(p0, tab, *s)
        out.append((lo, hi, np.array([at.dominant(p0, tab, kd, k, x, *s[2:]) if np.isfinite(k) else np.nan for kd, k, x in zip(s[0], hi, f)])))
    return out


def load(tmp, h):
    import analyse_lowgain as al
    import pooled_tail_mis as pm
    import results
    D, which = [], []
    for k, (tag, _) in enumerate(al.RUNS):
        F = [f for f in sorted(glob.glob(os.path.join(tmp, "_".join(x for x in ("tubeshell%d" % h, results.TAG, tag) if x), "g_*.npz"))) if ".part" not in f]
        for f in F:
            with np.load(f) as d:
                D.append({k_: d[k_] for k_ in d.files})
        which += [k] * len(F)
    which, fac = np.array(which), np.array([d["factors"] for d in D])
    runs = [al.RUNS[k] for k in np.unique(which)]
    return D, which, fac, pm.weights(fac, runs, which)


def quantile(x, w, p):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, p * c[-1])]


def shift(rows, k, fine):
    """Factor between the rows and the Kd beyond which the nominal boundary (on FINE) stays above the gains k."""
    low = np.minimum.accumulate(fine[::-1])[::-1]                       # increasing envelope from below
    return rows / np.exp(np.interp(np.log(k), np.log(low), np.log(FINE), left=np.nan))


def loops(a):
    """Pooled margins of one configuration."""
    tmp, h, c, nom, lower, veh, n_boot, fine = a
    from scipy.stats import norm
    P3 = norm.cdf(-3.0)
    rt = setup(h)
    D, which, fac, w = load(tmp, h)
    rows = D[0]["rows_current"] if rt.CONFIGS[c][1] == "current" else D[0]["rows"]
    n, U = len(rows), D[0]["U"]
    hi, lo = (np.array([d["%s_%d" % (k, c)][1:49] for d in D]) for k in ("hi", "lo"))                  # (guideway, vehicle, row)
    n0 = np.array([d["n0_%d" % c] for d in D])
    none = np.isnan(hi)
    rs = np.random.default_rng(5)
    boot = [np.concatenate([rs.choice(np.where(which == k)[0], (which == k).sum()) for k in np.unique(which)]) for _ in range(n_boot)]
    W = np.vstack([w] + [w * np.bincount(i, minlength=len(w)) for i in boot])
    u, k = veh
    wv = np.exp(-0.5 * (u ** 2).sum(axis=1) * (1 - 1 / SIGMA ** 2))
    out = {q: np.full(n, np.nan) for q in "m_all lo up m_veh lower share wnone m_med c05 shift".split()}
    first = np.full((len(GW), n), np.nan)
    for j in range(n):
        x = np.where(none[:, :, j], 0.0, hi[:, :, j])
        q = [quantile(x.ravel(), np.repeat(v, x.shape[1]), P3) for v in W]
        out["m_all"][j], (out["lo"][j], out["up"][j]) = 100 * (1 - q[0] / nom[j]), 100 * (1 - np.quantile(q[1:], [0.95, 0.05]) / nom[j])
        out["m_med"][j] = 100 * (1 - quantile(x.ravel(), np.repeat(w, x.shape[1]), 0.5) / nom[j])
        out["c05"][j] = 100 * (1 - quantile(np.sort(x, axis=1)[:, 0], w, 0.05) / nom[j])                  # smallest of 48 vehicles, met for 95 % of the guideways
        out["m_veh"][j] = 100 * (1 - quantile(np.where(np.isnan(k[:, j]), 0.0, k[:, j]), wv, P3) / nom[j])
        y = np.where(none[:, :, j], np.inf, lo[:, :, j])
        out["lower"][j] = quantile(y.ravel(), np.repeat(w, y.shape[1]), 1 - P3) / lower[j]
        out["wnone"][j] = (w * none[:, :, j].mean(axis=1)).sum() / w.sum()
        ok = (x > 0).all(axis=1)
        z, v = np.log(np.minimum(x[ok], CAP * nom[j])), w[ok] / w[ok].sum()                                  # stable at every gain for at most 0.04 % of the vehicles
        mu, s2 = z.mean(axis=1), z.var(axis=1, ddof=1)
        m0 = (v * mu).sum()
        within = (v * s2).sum()
        between = (v * (mu - m0) ** 2).sum() - within / z.shape[1]
        out["share"][j] = between / (between + within)
        for i in range(len(GW)):
            t = (fac[ok, i] - 1) / fac[:, i].std()
            X = np.vander(t, 4) * np.sqrt(v)[:, None]
            r = (mu - m0) * np.sqrt(v)
            e = r - X @ np.linalg.lstsq(X, r, rcond=None)[0]
            first[i, j] = 1 - (e ** 2).sum() / (r ** 2).sum()
    if fine is not None:
        out["shift"] = shift(rows, nom * (1 - out["m_all"] / 100), fine)
    out.update(first=first, rows=rows, nom=nom)
    L = ["wall %d mm, %s: %d + %d guideway samples, row reference other than 1: %d of %d" % (h, NAMES[c], (which == 0).sum(), (which == 1).sum(), (n0 != 1).sum(), n0.size)]
    for j in range(n):
        L.append("   Kd=%.4g: nominal %.4g | beta=3 margin: vehicle %.1f, all %.1f (%.1f-%.1f); median Kp* %+.1f %% | guideway share %.2f, of it %s | lower end x %.2f | no stable gain %.1e | Kd against the nominal boundary at the same Kp x %.2f"
                 % (rows[j], nom[j], out["m_veh"][j], out["m_all"][j], out["lo"][j], out["up"][j], -out["m_med"][j], out["share"][j], " ".join("%s %.0f" % (g, 100 * f) for g, f in zip(GW, first[:, j])),
                    out["lower"][j], out["wnone"][j], out["shift"][j]))
    L.append("   medians: vehicle %.1f, all %.1f (range %.1f-%.1f), share %.2f (range %.2f-%.2f)" % (np.median(out["m_veh"]), np.median(out["m_all"]), out["m_all"].min(), out["m_all"].max(), np.median(out["share"]), out["share"].min(), out["share"].max()))
    return L, {"%s_%d_%d" % (k_, h, c): v for k_, v in out.items()}


def main(tmp, nproc=22, walls=(16, 22), n_boot=300, partial=False):
    import results
    t0, L, save = time.time(), [], {"walls": np.array(walls), "kmh": np.array(KMH), "variables": np.array(GW), "fine": FINE}
    speeds = (1000, 0) if partial else (0,) + KMH
    with Pool(nproc) as pool:
        nv = N_VEH // CHUNK // (5 if partial else 1)
        key = [(h, v) for v in speeds for h in walls]
        rn = pool.map_async(nominal, key, chunksize=1)
        rv = pool.map(vehicles, [(h, k) for h in walls for k in range(nv)], chunksize=1)
        N = dict(zip(key, rn.get()))
        jobs = []
        for i, h in enumerate(walls):
            part = rv[i * nv:(i + 1) * nv]
            jobs += [(tmp, h, c, N[h, 1000][c][1], N[h, 1000][c][0], tuple(np.concatenate([p[c][q] for p in part]) for q in (0, 1)), n_boot, N[h, 0][c] if c < 2 else None) for c in range(3)]
        for r, s in pool.map(loops, jobs, chunksize=1):
            L += r
            save.update(s)
    for h in walls:
        for c in range(3):
            save["w_%d_%d" % (h, c)] = N[h, 1000][c][2]
            L.append("wall %d mm, %s: critical frequency (rad/s) %s" % (h, NAMES[c], " ".join("%.0f" % x for x in N[h, 1000][c][2])))
            if c < 2:
                save["fine_%d_%d" % (h, c)] = N[h, 0][c]
            if c < 2 and not partial:
                k = np.array([N[h, v][c][1] for v in KMH])
                save["kmh_%d_%d" % (h, c)] = k
                L.append("   nominal boundary at %s km/h" % " ".join("%d" % v for v in KMH))
                L += ["      Kd %.4g: %s | smallest %.2f of that at 1000 km/h" % (kd, " ".join("%.3g" % x for x in y), y.min() / y[-1]) for kd, y in zip(save["rows_%d_%d" % (h, c)], k.T)]
    path = results.path(tmp, "tube_shell")
    np.savez(path, **save)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 22, tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (16, 22), partial=len(sys.argv) > 4)
