"""Single lines of the evacuated steel tube at 1000 km/h (vehicle with suspension and an amplifier lag of 0.2 ms, walls of 22 and 16 mm):
frontiers for a given guideway up to beta = 5.6, and frontiers updated with a simulated commissioning test (Section 6.1, Supplement S11).

Usage (from the code folder):   python tube_lines.py <results dir> tail 22 [n_processes]      about 35 min per wall with 22 processes
                                python tube_lines.py <results dir> pool 22 [n_processes]      about 40 min per wall; 16 22 8192 for the wall of 16 mm (100 min)
                                python tube_lines.py <results dir> report [n_processes]       about 3 min; writes tube_lines_<TAG>.npz and .txt
                                append the number of guideway samples for a trial or for a larger pool; runs can be interrupted and resumed

The boundary of the tube jumps between circumferential modes, so that no surrogates are used.
  tail   the 200 + 200 guideway samples of run_tube.py with N_T vehicles each, importance sampling as in conditional_tail.py; the frontier met for 95 %
         of the guideways is the weighted 5 % quantile of their conditional frontiers.  The nominal guideway with N_NOM vehicles gives the vehicle level.
  pool   N_P further guideway samples from a widened distribution (OVER) with N_V vehicles each.  For the record of a line every guideway sample of
         pool and double loops receives its weight in the distribution of Table 2 times the likelihood of the record, and the updated frontier is the
         quantile at Phi(-3) of the weighted vehicles.  Records: tube_test.py (change of diameter, frequency and damping of the ovalisation), errors
         of measurement_update.py.
Check: lines drawn from the pool itself (without their own sample) must fail with the probability Phi(-3) on their updated frontiers on average.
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
from scipy.stats import norm, qmc  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

CF, WALLS = 1, (22, 16)                                                 # configuration of run_tube.CONFIGS
N_T, N_NOM, CHUNK = 1024, 8192, 256
N_P, N_V, SIGMA = 3072, 32, 1.5
OVER = {"EI": 0.065, "rhoA": 0.065, "zeta": 0.50}
GW = ("ks", "EI", "rhoA", "zeta", "V")
ERR = np.array([0.05, 0.02, 0.20])                                      # deflection, frequency, damping ratio (measurement_update.ERR)
N_LINE = 200
OFF = np.inf
SC = {"none": (OFF, OFF, OFF), "d": (1, OFF, OFF), "f": (OFF, 1, OFF), "x": (OFF, OFF, 1), "df": (1, 1, OFF), "dx": (1, OFF, 1), "fx": (OFF, 1, 1),
      "dfx": (1, 1, 1), "dfx*0.5": (0.5,) * 3, "dfx*2": (2,) * 3, "dfx*4": (4,) * 3}


def shell(h, fac=(1.0,) * 5):
    import tube_shell as ts
    p = ts.tube(h=1e-3 * h)
    return replace(p, **{k: getattr(p, k) * f for k, f in zip(GW[:4], fac)})


def boundary(p, fV, U, h, J=50, sym=False):
    """Upper end of the stable interval, shape (vehicle, row), and row references other than 1; nan: no stable gain."""
    import conditional_tail as ct
    import reliability as rl
    import tube_shell as ts
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell%d" % h
    import run_tube as rt
    rows, anchor, dyn, tau, _ = rt.setting(CF, ts.tube(h=1e-3 * h).M)
    if ts.reserve(p) <= 1.0:                                            # collapsed under the vacuum
        return np.full((len(U), len(rows)), np.nan), 0, rows
    V = rt.SPEED * fV
    tab = ts.build(p, V, frac=tm.fractions(V, p.L, (tm.CONFIGS[1],))[0], N=rt.N_SHELL[CF], J=J, sym=sym)       # J = 50 as in the tables of run_tube.py; 30 changes the boundary by 0.07 %
    K, bad = np.full((len(U), len(rows)), np.nan), 0
    for i, u in enumerate(U):
        try:
            _, K[i], _, n0 = ct.evaluate(rl.vehicle_params(u, p0=p), tab, rows, anchor, full=True, tau=tau, dyn=dyn)
            bad += int((n0 != 1).sum())
        except FloatingPointError:                                      # steady air gap not positive
            pass
    return K, bad, rows


def one(a):
    path, h, fac, U, J = a
    if os.path.exists(path):
        return 0.0
    t0 = time.time()
    K, bad, rows = boundary(shell(h, fac), fac[4], U, h, J, sym=J < 50)
    np.savez(path[:-4] + ".part.npz", factors=fac, U=U, K=K, bad=bad, rows=rows)
    os.replace(path[:-4] + ".part.npz", path)
    return time.time() - t0


def pool_factors(n):
    from run_double_loop import guideway_rvs
    u = norm.ppf(np.clip(qmc.Sobol(5, seed=3).random_base2(13)[:n], 1e-12, 1 - 1e-12))       # the first n of one sequence, so that a pool can be enlarged
    return np.column_stack([rv.x_factor(u[:, i]) for i, rv in enumerate(guideway_rvs(",".join("%s=%g" % x for x in OVER.items())))])


def folder(tmp, kind, h):
    import results
    return os.path.join(tmp, "tube_lines_%s" % results.TAG, "%s%d" % (kind, h))


def run(tmp, kind, h, nproc=22, n=0):
    import analyse_tube_shell as at
    import conditional_tail as ct
    import results
    from run_lowgain import low_priority
    results.check_model()
    d = folder(tmp, kind, h)
    os.makedirs(d, exist_ok=True)
    if kind == "tail":
        fac = at.load(tmp, h)[2]
        U = ct.points(N_NOM, 720)
        jobs = [(os.path.join(d, "nominal_%03d.npz" % i), h, np.ones(5), U[i * CHUNK:(i + 1) * CHUNK], 50) for i in range(1 if n else N_NOM // CHUNK)]
        jobs += [(os.path.join(d, "g_%04d.npz" % i), h, f, ct.points(N_T, 60000 + i), 50) for i, f in enumerate(fac[:n or None])]
    else:
        jobs = [(os.path.join(d, "g_%04d.npz" % i), h, f, SIGMA * norm.ppf(np.clip(qmc.Sobol(4, seed=90000 + i).random(N_V), 1e-12, 1 - 1e-12)), 30)
                for i, f in enumerate(pool_factors(n or N_P))]
    t0, work = time.time(), 0.0
    with Pool(nproc, initializer=low_priority) as pool:
        for k, s in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            work += s
            if (k + 1) % 50 == 0 or k + 1 == len(jobs):
                print("%s %d mm: %d of %d, %.0f s elapsed, %.0f core-s" % (kind, h, k + 1, len(jobs), time.time() - t0, work), flush=True)


def read(d, pattern="g_*.npz"):
    F = [f for f in sorted(glob.glob(os.path.join(d, pattern))) if ".part" not in f]
    out = []
    for f in F:
        with np.load(f) as z:
            out.append({k: z[k] for k in z.files})
    return out, np.array([int(os.path.basename(f)[2:6]) for f in F]) if pattern[0] == "g" else None


def record(a):
    """ln of the three observables; nan for a collapsed tube."""
    import tube_shell as ts
    import tube_test as tt
    p = shell(*a)
    return tt.observables(p) if ts.reserve(p) > 1.001 else np.full(3, np.nan)


def tail_part(a):
    """Vehicle level and frontier met for 95 % of the guideways of one wall."""
    tmp, h, n_boot = a
    import analyse_tube_shell as at
    import conditional_tail as ct
    import results
    B = ct.BETAS
    nom = np.load(results.path(tmp, "tube_shell"))["nom_%d_%d" % (h, CF)]
    med = lambda x: "%.1f-%.1f (median %.1f)" % (x.min(), x.max(), np.median(x))
    L, rng, out = [], np.random.default_rng(12), {}
    F, _ = read(folder(tmp, "tail", h), "nominal_*.npz")
    U, K = (np.concatenate([f[q] for f in F]) for q in ("U", "K"))
    m = 100 * (1 - ct.quantiles(U, K) / nom)
    L.append("wall %d mm, nominal guideway, %d vehicles; row reference other than 1: %d" % (h, len(U), sum(int(f["bad"]) for f in F)))
    L += ["   beta %.1f: margin %s" % (b, med(x)) for b, x in zip(B, m)]
    out["veh"] = m
    D, idx = read(folder(tmp, "tail", h))
    which, fac, w = at.load(tmp, h)[1:]
    assert np.array_equal(idx, np.arange(len(fac))) and np.allclose([d["factors"] for d in D], fac)
    Q = np.array([ct.quantiles(d["U"], d["K"]) for d in D])                                                   # (guideway, beta, row)
    half = np.array([ct.quantiles(d["U"][:N_T // 2], d["K"][:N_T // 2]) for d in D])
    n = Q.shape[2]
    c5 = lambda q, v: np.array([[ct.wq(q[:, b, j], v, 0.05) for j in range(n)] for b in range(len(B))])
    c = c5(Q, w)
    boot = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(np.where(which == k)[0], (which == k).sum()) for k in (0, 1)])
        boot.append(c5(Q[i], w[i]))
    boot = 100 * (1 - np.array(boot) / nom)
    m, mh, md = 100 * (1 - c / nom), 100 * (1 - c5(half, w) / nom), np.array([[100 * (1 - ct.wq(Q[:, b, j], w, 0.5) / nom[j]) for j in range(n)] for b in range(len(B))])
    # mean failure probability over all guideways on the frontier
    x5 = c[:, None, None, :]
    P = np.array([[(np.exp(ct.ln_weight(d["U"]))[:, None] * (np.where(np.isnan(d["K"]), 0.0, d["K"]) < x[0, 0])).mean(axis=0) for x in x5] for d in D])      # (guideway, beta, row)
    fleet = np.einsum("g,gbj->bj", w / w.sum(), P)
    L.append("wall %d mm, %d guideway samples with %d vehicles each; row reference other than 1: %d" % (h, len(D), N_T, sum(int(d["bad"]) for d in D)))
    for i, b in enumerate(B):
        t = np.quantile(np.median(boot[:, i], axis=1), [0.05, 0.95])
        L.append("   beta %.1f, met for 95 %% of the guideways: margin %s, 90 %% interval of the median %.1f-%.1f; per row %s; with half the vehicles: median %.1f, largest change per row %.1f | median guideway: %s | mean Pf over all guideways, median of the rows %.1e (beta %.1f)"
                 % (b, med(m[i]), *t, " ".join("%.1f" % x for x in m[i]), np.median(mh[i]), np.abs(mh - m)[i].max(), med(md[i]), np.median(fleet[i]), -norm.ppf(np.median(fleet[i]))))
    i3, i5 = list(B).index(3.0), list(B).index(5.6)
    L.append("   beta 5.6 against 3, per row: %s points" % med(m[i5] - m[i3]))
    out.update(c95=m, c95_lo=np.quantile(boot, 0.05, axis=0), c95_hi=np.quantile(boot, 0.95, axis=0), known=md, fleet=fleet, betas=B, rows=D[0]["rows"], nom=nom)
    return L, {"%s_%d" % (k, h): v for k, v in out.items()}


class Mixture:
    """Vehicles of all guideway samples of pool and double loops, sorted by the boundary position on every row."""

    def __init__(self, tmp, h, pool):
        import analyse_tube_shell as at
        import analyse_lowgain as al
        import pooled_tail_mis as pm
        D, _ = read(folder(tmp, "pool", h))
        A, which, fac, _ = at.load(tmp, h)
        self.np_, self.fac = len(D), np.vstack([[d["factors"] for d in D], fac])
        which = np.concatenate([np.full(len(D), 2), which])
        self.w = pm.weights(self.fac, [al.RUNS[0], al.RUNS[1], ("pool", OVER)], which)
        U = np.array([d["U"] for d in D])
        wv = np.exp(-0.5 * (U ** 2).sum(axis=2) * (1 - 1 / SIGMA ** 2)) * SIGMA ** 4 / U.shape[1]
        self.K, self.wv = np.array([d["K"] for d in D]), wv
        hi = np.array([d["hi_%d" % CF][1:49] for d in A])                                                     # the 48 vehicles of the double loops
        self.x = np.where(np.isnan(x := np.concatenate([self.K.reshape(-1, self.K.shape[2]), hi.reshape(-1, hi.shape[2])])), 0.0, x)
        self.g = np.concatenate([np.repeat(np.arange(len(D)), U.shape[1]), np.repeat(len(D) + np.arange(len(A)), 48)])
        self.v = np.concatenate([wv.ravel(), np.full(hi.shape[0] * 48, 1.0 / 48)])
        self.order = np.argsort(self.x, axis=0)
        self.obs = np.array(pool.map(record, [(h, f) for f in self.fac], chunksize=20))
        self.bad = sum(int(d["bad"]) for d in D)

    def frontier(self, W, p=norm.cdf(-3.0)):
        """Quantiles (line, row) at p for the weights W (line, guideway)."""
        q = np.empty((len(W), self.x.shape[1]))
        for j in range(q.shape[1]):
            o = self.order[:, j]
            g, v, x = self.g[o], self.v[o], self.x[o, j]
            for i, w in enumerate(W):
                c = np.cumsum(w[g] * v)
                q[i, j] = x[min(np.searchsorted(c, p * c[-1]), len(x) - 1)]
        return q

    def posterior(self, rec, err):
        """Weights (line, guideway) for the records rec (line, 3) with errors err."""
        on = np.isfinite(err)
        o = np.where(np.isnan(self.obs), 1e3, self.obs)
        l = np.log(self.w)[None] - 0.5 * (((rec[:, None, on] - o[None][:, :, on]) / err[on]) ** 2).sum(axis=2)
        W = np.exp(l - l.max(axis=1, keepdims=True))
        return W


def update_task(a):
    """Updated frontiers (line, row) and effective numbers of guideways for a block of records."""
    X, rec, err = a
    W = X.posterior(rec, err)
    return X.frontier(W), W.sum(axis=1) ** 2 / (W ** 2).sum(axis=1)


def calibration_task(a):
    """True failure probability on the updated frontier for the pool samples i as lines, each left out of its own posterior."""
    X, i, err, seed = a
    W = X.posterior(X.obs[i] + np.random.default_rng([21, seed]).standard_normal((len(i), 3)) * err, err)
    W[np.arange(len(i)), i] = 0.0
    q = X.frontier(W)
    return (X.wv[i][:, :, None] * (np.where(np.isnan(X.K[i]), 0.0, X.K[i]) < q[:, None, :])).sum(axis=1)


def update_part(tmp, h, pool, L, save):
    import results
    from reliability import GUIDEWAY
    nom = np.load(results.path(tmp, "tube_shell"))["nom_%d_%d" % (h, CF)]
    X = Mixture(tmp, h, pool)
    med = lambda x: "%.1f-%.1f (median %.1f)" % (x.min(), x.max(), np.median(x))
    prior = X.frontier(X.w[None])[0]
    pf = 100 * (1 - prior / nom)
    old = np.load(results.path(tmp, "tube_shell"))
    L.append("wall %d mm, update: %d guideway samples of the pool with %d vehicles, %d of the double loops; row reference other than 1: %d" % (h, X.np_, N_V, len(X.fac) - X.np_, X.bad))
    L.append("   without measurement: margin %s, per row %s; double loops alone %s, per row %s (90 %% intervals %s)"
             % (med(pf), " ".join("%.1f" % x for x in pf), med(old["m_all_%d_%d" % (h, CF)]), " ".join("%.1f" % x for x in old["m_all_%d_%d" % (h, CF)]),
                " ".join("%.0f-%.0f" % x for x in zip(old["lo_%d_%d" % (h, CF)], old["up_%d_%d" % (h, CF)]))))
    u = norm.ppf(qmc.LatinHypercube(d=5, seed=11).random(N_LINE))
    ft = np.column_stack([rv.x_factor(u[:, i]) for i, rv in enumerate(GUIDEWAY)])
    ot, eps = np.array(pool.map(record, [(h, f) for f in ft], chunksize=5)), norm.ppf(qmc.LatinHypercube(d=3, seed=12).random(N_LINE))
    ok = np.isfinite(ot).all(axis=1)
    L.append("   lines standing under the vacuum: %d of %d" % (ok.sum(), N_LINE))
    rec = {s: ot[ok] + eps[ok] * np.where(np.isfinite(e), e, 0.0) for s, e in ((s, ERR * np.array(k, float)) for s, k in SC.items())}
    keep, names = {}, [s for s in SC if s != "none"]
    cal, p = ("dfx", "dfx*0.5", "dfx*2"), X.w[:X.np_] * np.isfinite(X.obs[:X.np_]).all(axis=1)
    lines = np.where(p > 0)[0]
    blocks = np.array_split(lines, max(1, len(lines) // 200))
    c_ = pool.map_async(calibration_task, [(X, b, ERR * np.array(SC[s], float), n) for s in cal for n, b in enumerate(blocks)], chunksize=1)
    res = dict(zip(names, pool.map(update_task, [(X, rec[s], ERR * np.array(SC[s], float)) for s in names], chunksize=1)))
    res["none"] = np.tile(prior, (ok.sum(), 1)), np.full(ok.sum(), X.w.sum() ** 2 / (X.w ** 2).sum())
    for s in SC:
        F, ess = res[s]
        m = 100 * (1 - np.median(F, axis=0) / nom)
        keep[s] = F
        L.append("   %-8s median line: margin %s, per row %s; expected gain %s %%; share of lines below the frontier without measurement %s %%; effective guideways min %.0f, 5 %% %.0f, median %.0f"
                 % (s, med(m), " ".join("%.1f" % x for x in m), med(100 * (F.mean(axis=0) / prior - 1)), med(100 * (F < prior).mean(axis=0)), ess.min(), np.quantile(ess, 0.05), np.median(ess)))
        save["ess_%d_%s" % (h, s)] = ess
    c_ = c_.get()
    for n, s in enumerate(cal):                                         # records of the pool samples themselves
        T, v = np.concatenate(c_[n * len(blocks):(n + 1) * len(blocks)]), p[lines] / p[lines].sum()
        mean = v @ T
        se = np.sqrt((v[:, None] ** 2 * (T - mean) ** 2).sum(axis=0))
        L.append("   calibration %-8s mean true Pf on the updated frontier over %d lines (1e-3), per row: %s; mean of the rows %.2f +- %.2f (target 1.35), beta %.2f"
                 % (s, len(lines), " ".join("%.2f" % (1e3 * x) for x in mean), 1e3 * mean.mean(), 1e3 * np.sqrt((v ** 2 * (T.mean(axis=1) - mean.mean()) ** 2).sum()), -norm.ppf(mean.mean())))
        save["cal_%d_%s" % (h, s)] = np.array([mean, se])
    save.update({"F_%d" % h: np.array([keep[s] for s in SC]), "prior_%d" % h: prior, "lines_%d" % h: ft[ok], "scenarios": np.array(list(SC)), "errors": ERR})


def report(tmp, nproc=12, n_boot=200, walls=WALLS):
    import results
    L, save = [], {}
    with Pool(nproc) as pool:
        tails = pool.map(tail_part, [(tmp, h, n_boot) for h in walls if glob.glob(os.path.join(folder(tmp, "tail", h), "g_*.npz"))], chunksize=1)
        for l, s in tails:
            L += l
            save.update(s)
        for h in walls:
            if glob.glob(os.path.join(folder(tmp, "pool", h), "g_*.npz")):
                update_part(tmp, h, pool, L, save)
    path = results.path(tmp, "tube_lines")
    np.savez(path, **save)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv
    if len(a) < 3:
        raise SystemExit(__doc__)
    if a[2] == "report":
        report(a[1], int(a[3]) if len(a) > 3 else 12)
    else:
        run(a[1], a[2], int(a[3]), int(a[4]) if len(a) > 4 else 22, int(a[5]) if len(a) > 5 else 0)
