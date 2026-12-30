"""Reliability frontier of the combined failure event: the levitation is unstable, or an initial gap offset z0 = 1 mm does not decay with the voltage
limited to +-U_max, with all nine variables random (Section 6.8, Supplement S13).

Usage (from the code folder):
    python combined_event.py <results dir> time   <case>                      one point, seconds per part
    python combined_event.py <results dir> first  <case> [n] [n_processes]    space-filling design in the nine variables
    python combined_event.py <results dir> near   <case> [n] [n_processes]    further points close to the current beta = 3 limit states
    python combined_event.py <results dir> again  <case> [n_processes]        repeats the cases of stored points without a tolerated gain
    python combined_event.py <results dir> report                             frontiers from the stored points
case: v080 (reference guideway, V/Vc = 0.8, single mass, ideal voltage).

Per point x (standard normal, vehicle-level variables first), row Kd and voltage limit: K_c(x), the largest Kp up to which offsets of +z0 and -z0
decay, with the equations, the start and the criterion of nonlinear_voltage.py (deviation below 5 % of the offset, or below half of it after 3 km; gap
neither closed nor above 0.1 m).  Kp is searched up to the linear boundary Kp*(x) of the Hill classifier, first on 24 values, then on 9 values
between the last tolerated and the next one (0.8 % apart), so that K_c <= Kp*.  All rows and limits of a point are integrated together.
Output: <results>/combined_<case>/x_XXXX.npz (one file per point; an interrupted run can be resumed).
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
import nonlinear_ring as nt  # noqa: E402

Z0, DIST = 1e-3, 3000.0                                                # m
CASES = {"v080": dict(rows=np.array([1.2, 1.4, 2.4, 2.8, 3.2, 3.6, 4.8, 5.2, 5.6, 6.0]) * 1e5, umax=np.array([3e3, 1e4]), steps=160, spans=32)}
COARSE = np.geomspace(0.12, 1.0, 24)                                   # Kp / Kp*
NV = 4                                                                 # vehicle-level variables come first in x


class Ring(nt.Ring):
    """Ring of nonlinear_ring.py for given parameters p and speed V."""

    def __init__(self, p, V, spans, steps, sponge, start):
        import fe_floquet as ff
        self.model, _, self.V = ff.make_model(M=p.M, R=p.R, C=p.C, gap=p.gap, EI=p.EI, rhoA=p.rhoA, ks=p.ks, L=p.L, zeta=p.zeta, speed_ratio=V, speed_reference_vc=1.0,
                                              n_spans=spans, elements_per_span=4, sponge=sponge, sponge_start=start, zs=getattr(p, "zs", 1.0))
        b, self.p, self.steps = self.model.beam, self.model.p, steps
        self.b, self.h, h = b, p.L / V / steps, p.L / V / steps
        Ai = np.linalg.inv(b.M + h / 2 * b.C + h * h / 4 * b.K)
        self.B1, self.B2 = Ai @ b.M, -h / 2 * Ai @ b.K
        x = (spans // 2) * p.L + V * (np.arange(steps) + 0.5) * h
        self.N = [b.contact_shape(y, V) for y in x]
        self.G = [h / 2 * Ai @ n for n, _ in self.N]
        self.N1 = [b.contact_shape(y + V * h / 2, V)[0] for y in x]
        self.reference()


def system(case, u):
    """Parameters, speed, vehicle model, amplifier lag for the point u (nine standard normal values)."""
    import reliability as rl
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    V0, dyn, tau = 0.8 * p0.Vc, None, 0.0
    fac = {rv.name: float(rv.x_factor(v)) for rv, v in zip(rl.GUIDEWAY, u[NV:])}
    pg = replace(p0, **{k: getattr(p0, k) * f for k, f in fac.items() if k != "V"})
    return pg, rl.vehicle_params(u[:NV], p0=pg), V0 * fac["V"], dyn, tau


def linear(case, pg, pp, V):
    """Upper end of the stable interval (Hill classifier) on the rows of the case."""
    rows = CASES[case]["rows"]
    import gamma_fast as gf
    import reliability as rl
    return rl.boundary(gf.build(pg, V), pp, rows)[0]


def tolerated(R, kp, kd, umax, dyn, tau):
    """Boolean per case: offsets of both signs decay."""
    n = len(kp)
    st, env, _ = nt.simulate(R, np.tile(kp, 2), np.tile(kd, 2), np.tile(umax, 2), np.repeat([Z0, -Z0], n), DIST, dyn, tau, small=0.05)
    return ((st == 0) | ((st == 3) & (env[-1] < 0.5 * Z0))).reshape(2, -1).all(axis=0)


def scan(R, grid, kd, umax, dyn, tau):
    """Per case (row of grid): last value up to which all are tolerated and the next one."""
    ok = tolerated(R, grid.ravel(), np.repeat(kd, grid.shape[1]), np.repeat(umax, grid.shape[1]), dyn, tau).reshape(grid.shape)
    k = np.where(ok.all(axis=1), grid.shape[1], np.argmin(ok, axis=1))
    i = np.arange(len(grid))
    lo = np.where(k > 0, grid[i, np.maximum(k - 1, 0)], 0.0)
    return lo, np.where(k < grid.shape[1], grid[i, np.minimum(k, grid.shape[1] - 1)], np.inf)


def one(a):
    """K_c of one point for all rows and limits; for a stored point only the cases for which no gain was found to be tolerated."""
    path, case, u = a
    C, t = CASES[case], [time.time()]
    pg, pp, V, dyn, tau = system(case, u)
    old = None
    if os.path.exists(path):
        with np.load(path) as d:
            old = {k: d[k] for k in d.files}
    star = linear(case, pg, pp, V) if old is None else old["star"]
    kd, um = (x.ravel() for x in np.meshgrid(C["rows"], C["umax"], indexing="ij"))
    top = np.repeat(star, len(C["umax"]))
    kc = np.zeros(len(kd)) if old is None else old["kc"].ravel()
    use = np.flatnonzero(np.isfinite(top) & (kc == 0))
    if old is not None and not len(use):
        return 0.0
    t.append(time.time())
    R = Ring(pp, V, C["spans"], C["steps"], 40.0, 0.5)
    t.append(time.time())
    if len(use):
        low = np.maximum(COARSE[0], 2.0 * pp.R * np.sqrt(pp.M * pp.g / pp.C) / top[use])              # twice the divergence boundary
        x = np.linspace(0.0, 1.0, len(COARSE))
        lo, hi = scan(R, top[use, None] * np.minimum(low, 0.9)[:, None] ** (1.0 - x), kd[use], um[use], dyn, tau)
        t.append(time.time())
        f = np.flatnonzero(np.isfinite(hi) & (lo > 0))
        if len(f):
            l2, h2 = scan(R, np.exp(np.linspace(np.log(lo[f]), np.log(hi[f]), 11)[1:-1]).T, kd[use[f]], um[use[f]], dyn, tau)
            lo[f], hi[f] = np.where(l2 > 0, l2, lo[f]), np.minimum(h2, hi[f])
        kc[use] = np.where(np.isfinite(hi), np.sqrt(lo * np.where(np.isfinite(hi), hi, 1.0)), top[use])
    t.append(time.time())
    np.savez(path[:-4] + ".part.npz", u=u, star=star, kc=kc.reshape(len(C["rows"]), -1), rows=C["rows"], umax=C["umax"], seconds=np.diff(t))
    os.replace(path[:-4] + ".part.npz", path)
    return t[-1] - t[0]


def folder(tmp, case):
    return os.path.join(tmp, "combined_" + case)


PACK = "combined_event_points.npz"                                     # all points in one file (written by report)


def load(tmp, case):
    if not os.path.isdir(folder(tmp, case)):
        with np.load(os.path.join(tmp, PACK)) as d:
            return tuple(d["%s_%s" % (k, case)] for k in ("u", "star", "kc"))
    D = [np.load(f) for f in sorted(glob.glob(os.path.join(folder(tmp, case), "x_*.npz"))) if ".part" not in f]
    return tuple(np.array([d[k] for d in D]) for k in ("u", "star", "kc"))


def run(tmp, case, U, start, nproc):
    os.makedirs(folder(tmp, case), exist_ok=True)
    jobs, t0 = [(os.path.join(folder(tmp, case), "x_%04d.npz" % (start + i)), case, u) for i, u in enumerate(U)], time.time()
    with Pool(nproc) as pool:
        for k, s in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            if (k + 1) % 10 == 0 or k + 1 == len(jobs):
                print("%s: %d/%d points, last %.0f s, elapsed %.0f s" % (case, k + 1, len(jobs), s, time.time() - t0), flush=True)


def again(tmp, case, nproc=20):
    """Stored points once more: cases in which no gain was tolerated are searched from twice the divergence boundary."""
    run(tmp, case, load(tmp, case)[0], 0, nproc)


def first(tmp, case, n=160, nproc=20):
    """Latin hypercube in the nine variables with the standard deviation 1.4 of the standard normal values, |u| <= 3.5; the first point is the mean."""
    from scipy.stats import norm, qmc
    s = qmc.LatinHypercube(d=9, seed=77).random(n - 1)
    a = norm.cdf(-3.5 / 1.4)
    run(tmp, case, np.vstack([np.zeros((1, 9)), 1.4 * norm.ppf(a + (1 - 2 * a) * s)]), 0, nproc)


def population(tmp, case):
    """Guideway samples of the two double loops: weights, loop index, factors, coefficients of ln Kp* in the vehicle-level variables (sample, term, row)."""
    import frontier_analysis as fa
    import pooled_tail_mis as pm
    import reliability as rl
    import results
    runs = [r for r in pm.RUNS if r[0] in ("", "tailIS")]
    fac, coef, which = [], [], []
    for k, (tag, _) in enumerate(runs):
        with np.load(results.path(tmp, "double_loop_pack", tag)) as d:
            j = [int(np.argmin(np.abs(d["KDF"] - x))) for x in CASES[case]["rows"]]
            assert np.allclose(d["KDF"][j], CASES[case]["rows"])
            fac += list(d["factors"])
            coef += [fa.fit(u, k_[:, j], rl.VEHICLE) for u, k_ in zip(d["U_fit"], d["K_fit"])]
            which += [k] * len(d["factors"])
    fac, which = np.array(fac), np.array(which)
    return pm.weights(fac, runs, which), which, fac, np.array(coef)


def normal(fac):
    """Standard normal values of the guideway-level factors under the distributions of Table 3."""
    import reliability as rl
    out = np.empty_like(fac)
    for i, rv in enumerate(rl.GUIDEWAY):
        s = np.sqrt(np.log(1 + rv.cov ** 2))
        out[:, i] = (np.log(fac[:, i]) + 0.5 * s * s) / s if rv.dist == "lognormal" else (fac[:, i] - 1) / rv.cov
    return out


ACTIVE = 0.95                                                          # K_c below this share of Kp*: set by the voltage or the nonlinearity


def surfaces(tmp, case, keep=None):
    """Quadratic surface of ln K_c in the nine variables for every row and limit, fitted to the points where K_c is below ACTIVE Kp*."""
    import frontier_analysis as fa
    import reliability as rl
    rvs = tuple(rl.VEHICLE) + tuple(rl.GUIDEWAY)
    u, star, kc = load(tmp, case)
    X, C, cv = fa.features(u, rvs), {}, {}
    for j in range(kc.shape[1]):
        for n in range(kc.shape[2]):
            m = np.isfinite(star[:, j]) & (kc[:, j, n] > 0) & (kc[:, j, n] < ACTIVE * star[:, j])
            if keep is not None:
                m &= keep
            if m.sum() < 1.5 * X.shape[1]:
                continue
            y = np.log(kc[m, j, n])
            Q, R = np.linalg.qr(X[m])
            C[j, n] = np.linalg.solve(R, Q.T @ y)
            r = (y - X[m] @ C[j, n]) / (1 - (Q ** 2).sum(axis=1))            # leave-one-out residuals
            cv[j, n] = (m, r)
    return (u, star, kc), X, C, cv


def pooled(tmp, case, C, n_v=10_000, n_boot=300, near=None):
    """Distribution of ln min(Kp*, K_c) over the guideway samples and n_v vehicles each; frontiers at beta = 3 with 90 % bootstrap intervals.
    near: number of points per (row, limit) to be drawn close to the limit state."""
    import frontier_analysis as fa
    import reliability as rl
    from scipy.stats import norm
    w, which, fac, coef = population(tmp, case)
    ug, rows, rv9 = normal(fac), CASES[case]["rows"], tuple(rl.VEHICLE) + tuple(rl.GUIDEWAY)
    G, P3 = len(w), norm.cdf(-3.0)
    rs = np.random.default_rng(5)
    boot = [np.concatenate([rs.choice(np.where(which == k)[0], (which == k).sum()) for k in (0, 1)]) for _ in range(n_boot)]
    W = np.vstack([w] + [w * np.bincount(i, minlength=G) for i in boot])
    W /= W.sum(axis=1, keepdims=True)
    lim = [("linear", j, None) for j in range(len(rows))] + [("event", j, n) for j in range(len(rows)) for n in range(len(CASES[case]["umax"]))]
    grids, hist, mom = {}, {}, {}
    base = {j: np.nanmedian(coef[:, 0, j]) for j in range(len(rows))}
    nb = 6000
    for key in lim:
        grids[key] = np.linspace(base[key[1]] - 3.0, base[key[1]] + 1.0, nb + 1)
        hist[key], mom[key] = np.zeros((G, nb)), np.empty((G, 2))
    keep_u = {}
    for g in range(G):
        U = np.random.default_rng(9000 + g).standard_normal((n_v, 4))
        ls = fa.features(U, rl.VEHICLE) @ coef[g]                       # (vehicle, row)
        X9 = fa.features(np.hstack([U, np.repeat(ug[[g]], n_v, axis=0)]), rv9) if C else None
        for key in lim:
            _, j, n = key
            y = ls[:, j]
            if n is not None and (j, n) in C:
                y = np.minimum(y, X9 @ C[j, n])
            y = np.where(np.isfinite(y), y, -np.inf)                     # no stable gain: failed at every gain
            hist[key][g] = np.histogram(np.clip(y, grids[key][0], grids[key][-1]), grids[key])[0] / n_v
            mom[key][g] = (y.mean(), y.var()) if np.isfinite(y).all() else (np.nan, np.nan)
            if near and n is not None:
                keep_u.setdefault(key, []).append(y)
    out = {}
    for key in lim:
        F = np.cumsum(W @ hist[key], axis=1)
        q = np.array([np.interp(P3, f, grids[key][1:]) for f in F])
        ok = np.isfinite(mom[key][:, 0])
        mu = np.average(mom[key][ok, 0], weights=w[ok])
        vb, vw = np.average((mom[key][ok, 0] - mu) ** 2, weights=w[ok]), np.average(mom[key][ok, 1], weights=w[ok])
        out[key] = dict(k3=np.exp(q[0]), lo=np.exp(np.quantile(q[1:], 0.05)), hi=np.exp(np.quantile(q[1:], 0.95)), share=vb / (vb + vw))
    pts = []
    if near:
        for key, ys in keep_u.items():
            Y = np.array(ys)
            m = np.abs(Y - np.log(out[key]["k3"])) < 0.015
            p = (m * w[:, None]).ravel()
            for i in np.random.default_rng(near + 17 * key[1] + key[2]).choice(p.size, near, replace=False, p=p / p.sum()):
                g, v = divmod(int(i), n_v)
                pts.append(np.concatenate([np.random.default_rng(9000 + g).standard_normal((n_v, 4))[v], ug[g]]))
    return out, np.array(pts)


def near_points(tmp, case, n=3, nproc=20):
    _, _, C, _ = surfaces(tmp, case)
    _, pts = pooled(tmp, case, C, n_boot=2, near=n)
    start = len(glob.glob(os.path.join(folder(tmp, case), "x_*.npz")))
    run(tmp, case, pts, start, nproc)


def report(tmp):
    import reliability as rl
    L, save = [], {}
    names = [rv.name for rv in tuple(rl.VEHICLE) + tuple(rl.GUIDEWAY)]
    for case in CASES:
        (u, star, kc), X, C, cv = surfaces(tmp, case)
        out, _ = pooled(tmp, case, C)
        L.append("%s: %d points" % (case, len(u)))
        for j, kd in enumerate(CASES[case]["rows"]):
            a = out["linear", j, None]
            L.append("   Kd=%.3g: Kp* %.4g | pooled beta=3 frontier of the stability alone %.4g (margin %.1f %%, 90 %% interval %.1f-%.1f)"
                     % (kd, star[0, j], a["k3"], *(100 * (1 - a[k] / star[0, j]) for k in ("k3", "hi", "lo"))))
            save["%s_linear_%d" % (case, j)] = np.array([star[0, j], a["k3"], a["lo"], a["hi"], a["share"]])
            for n, um in enumerate(CASES[case]["umax"]):
                b = out["event", j, n]
                t = "      %g kV: K_c %.4g | combined event %.4g (%.1f %% below Kp*, %.1f %% below K_c, 90 %% %.4g-%.4g), %.3f of the stability frontier | guideway share %.2f" \
                    % (um / 1e3, kc[0, j, n], b["k3"], 100 * (1 - b["k3"] / star[0, j]), 100 * (1 - b["k3"] / kc[0, j, n]), b["lo"], b["hi"], b["k3"] / a["k3"], b["share"])
                none = np.isfinite(star[:, j]) & (kc[:, j, n] == 0)
                q = kc[:, j, n] / star[:, j]
                t += " | K_c/Kp* %.2f-%.2f, below %.2f at %d points" % (np.nanmin(q[~none]), np.nanmax(q[~none]), ACTIVE, (q[~none] < ACTIVE).sum()) + ("; no tolerated gain at %d points" % none.sum() if none.any() else "")
                model = np.log(star[:, j])
                if (j, n) in C:
                    r = cv[j, n][1]
                    model = np.minimum(model, X @ C[j, n])
                    t += "; surface: leave-one-out rms %.2f %%, max %.1f %%" % (100 * np.sqrt(np.mean(r ** 2)), 100 * np.abs(r).max())
                ok = np.isfinite(model) & (kc[:, j, n] > 0)
                e, nr = model[ok] - np.log(kc[ok, j, n]), np.abs(model[ok] - np.log(b["k3"])) < 0.03
                t += "; within 3 %% of the frontier: %d points" % nr.sum() + (", model minus integration mean %+.2f %%, rms %.2f %%, max %.2f %%" % (100 * e[nr].mean(), 100 * np.sqrt(np.mean(e[nr] ** 2)), 100 * np.abs(e[nr]).max()) if nr.any() else "")
                L.append(t)
                if (j, n) in C:
                    sd = [float(np.std(np.log(rv.x_factor(np.random.default_rng(1).standard_normal(200_000))))) for rv in tuple(rl.VEHICLE) + tuple(rl.GUIDEWAY)]
                    L.append("         elasticity of K_c (shift per standard deviation, %%): %s" % ", ".join("%s %+.2f (%+.1f)" % (a_, c_, 100 * c_ * s_) for a_, c_, s_ in zip(names, C[j, n][1:10], sd)))
                save["%s_event_%d_%d" % (case, j, n)] = np.array([kc[0, j, n], b["k3"], b["lo"], b["hi"], b["share"]])
    if os.path.isdir(folder(tmp, "v080")):
        np.savez_compressed(os.path.join(tmp, PACK), **{"%s_%s" % (k, c): x for c in CASES for k, x in zip(("u", "star", "kc"), load(tmp, c))})
    np.savez(os.path.join(tmp, "combined_event.npz"), **save, **{"rows_" + c: CASES[c]["rows"] for c in CASES}, **{"umax_" + c: CASES[c]["umax"] for c in CASES}, z0=Z0)
    with open(os.path.join(tmp, "combined_event.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    tmp_, what = sys.argv[1:3]
    if what == "time":
        case_ = sys.argv[3]
        out_ = os.path.join(sys.argv[4], "combined_time_%s_%s.npz" % (case_, sys.argv[5]))
        one((out_, case_, np.zeros(9) if sys.argv[5] == "0" else np.random.default_rng(int(sys.argv[5])).standard_normal(9)))
        with np.load(out_) as d_:
            print(case_, sys.argv[5], "seconds (linear, ring, coarse, fine):", np.round(d_["seconds"], 1))
            print("Kp*", d_["star"], "\nKc", d_["kc"].tolist())
    elif what == "report":
        t0_ = time.time()
        report(tmp_)
        print("%.0f s" % (time.time() - t0_))
    else:
        dict(first=first, near=near_points, again=again)[what](tmp_, sys.argv[3], *(int(x) for x in sys.argv[4:6]))
