"""Reliability over the speeds passed during acceleration, from the double loops of run_speedrange.py.

Usage (from the code folder):   python analyse_speedrange.py <results dir> [n_processes]          (about 3 min; the nominal guideway is stored)

A run fails when the levitation is unstable at any of the speeds V/Vc = 0.10-0.80 (series system); all variables keep their values during
the run.  Two uses of the gains are compared on every row Kd:
  constant   one Kp for all speeds.  The boundary of the run is the smallest upper end over the speeds; its frontier follows as at one speed.
  scheduled  Kp(V) = pooled beta = 3 frontier of each speed.  Printed: index of the run, the bounds of the series system (largest and sum of the
             probabilities at the single speeds) and the common reduction of Kp(V) that restores beta = 3 for the run.
No surrogate is used: the 48 design points of every guideway sample are samples of the vehicle-level variables, each evaluated with the
classifier, and carry the weight of the guideway sample (weights of pooled_tail_mis.py).  The vehicle level alone (nominal guideway) is
computed by importance sampling with the classifier as in conditional_tail.py (N_NOM samples).  Check: the pooled margins for constant gains with
quadratic surrogates per guideway sample, speed and row (column "surrogate").
A sample without stable gain counts as failed at any gain.  A row without upper end (inf) occurs at 0.10 Vc on the rows at large Kd, where N = 8 harmonics do not resolve the crossing; the nominal boundary
there is within 1 % of that at 0.15 Vc (N = 12), so that the scheduled gain at 0.10 Vc is taken not larger than that at 0.15 Vc.
Output: speedrange[_TAG].npz and .txt, speedrange_nominal[_TAG].npz.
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
import analyse_actuator as aa  # noqa: E402
import analyse_lowgain as al  # noqa: E402
import conditional_tail as ct  # noqa: E402
import frontier_analysis as fa  # noqa: E402
import pooled_tail_mis as pm  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402
import run_speedrange as rs  # noqa: E402

N_S, N_NOM, N_GRID, NV, NR, ND = 10_000, 2048, 6000, len(rs.SPEEDS), len(rs.ROWS), 48
RED = np.linspace(0.0, 0.30, 121)                                                 # common reductions of Kp(V)


def nominal_table(i):
    import gamma_fast as gf
    from karel_hill import KarelParameters
    p, v = KarelParameters(), rs.SPEEDS[i]
    return gf.build(p, v * p.Vc, N=rs.harmonics(v))


def nominal(a):
    """Upper ends for the nominal guideway: nominal vehicle (first) and importance samples."""
    tab, q = a
    from karel_hill import KarelParameters
    U = ct.points(N_NOM, 21)[q]
    if q.start == 0:
        U = np.vstack([np.zeros(4), U])
    return ct.batch(tab, KarelParameters(), U, rs.ROWS, rs.ANCHOR)[1]


def nominal_all(tmp, pool):
    path = results.path(tmp, "speedrange_nominal")
    if not os.path.exists(path):
        tabs = pool.map(nominal_table, range(NV), chunksize=1)
        q = [slice(k, k + 64) for k in range(0, N_NOM, 64)]
        H = pool.map(nominal, [(t, s) for t in tabs for s in q], chunksize=1)
        H = np.array([np.vstack(H[i * len(q):(i + 1) * len(q)]) for i in range(NV)])
        np.savez(path, H=H, U=ct.points(N_NOM, 21), speeds=rs.SPEEDS, rows=rs.ROWS, vehicle_spec=rl.vehicle_spec())
    d = np.load(path)
    return d["H"], np.exp(ct.ln_weight(d["U"]))                                   # (speed, sample, row)


def load(tmp):
    data, which = [], []
    for k, (tag, _) in enumerate(al.RUNS):
        files = [f for f in sorted(glob.glob(os.path.join(tmp, "_".join(x for x in ("speedrange", results.TAG, tag) if x), "g_*.npz"))) if ".part" not in f]
        for f in files:
            with np.load(f) as d:
                data.append((d["factors"], d["U"], d["hi"], d["n0"]))
        which += [k] * len(files)
    which, fac = np.array(which), np.array([d[0] for d in data])
    return dict(which=which, w=pm.weights(fac, al.RUNS, which), U=np.array([d[1] for d in data]), hi=np.array([d[2] for d in data]), n0=np.array([d[3] for d in data]))


class Quantile:
    """Weighted quantile at p of samples (guideway, point) for many weight vectors of the guideways."""

    def __init__(self, x):
        self.g = np.argsort(x, axis=None)
        self.x, self.g = x.ravel()[self.g], self.g // x.shape[1]
        self.n = x.shape[1]

    def __call__(self, w, p):
        c = np.cumsum(w[self.g]) / (self.n * w.sum())
        return self.x[min(np.searchsorted(c, p, side="right"), len(self.x) - 1)]


def surrogate_margin(U, H, W):
    """Pooled beta = 3 frontier of the smallest upper end with quadratic surrogates of ln hi per guideway sample and speed."""
    fin = np.where(np.isfinite(H), H, np.nan)
    x = np.linspace(np.log(0.4 * np.nanmin(fin)), np.log(1.3 * np.nanmax(np.nanmin(fin, axis=1))), 2 * N_GRID)
    F = np.empty((len(U), len(x)))
    for g in range(len(U)):
        y = np.full(N_S, np.inf)
        for h in H[g]:
            f = np.isfinite(h[1:49])
            if f.sum() >= 40:
                y = np.minimum(y, fa.sample(fa.fit(U[g][1:49][f], h[1:49][f][:, None], rl.VEHICLE), rl.VEHICLE, N_S, seed=9000 + g)[:, 0])
        F[g] = al.cdf(y, x)
    return aa.upper(W @ F, x)


def row(a):
    j, U, H, W, H0, w0 = a                                                        # H (guideway, speed, point), H0 (speed, sample); W[0]: weights, W[1:]: bootstrap
    w, D = W[0], np.where(np.isnan(H[:, :, 1:1 + ND]), 0.0, H[:, :, 1:1 + ND])       # no stable gain: failed at any gain
    nom = H0[:, 0]
    knom, vmin = nom.min(), rs.SPEEDS[int(nom.argmin())]
    m = lambda z: 100 * (1 - np.asarray(z) / knom)
    Q = [Quantile(D[:, i]) for i in range(NV)]

    def schedule(v):
        K = np.array([q(v, al.P3) for q in Q])
        K[0] = min(K[0], K[1])
        return K
    run = D.min(axis=1)
    qr = Quantile(run)
    pool = np.array([qr(v, al.P3) for v in W])
    ok = (run > 0).all(axis=1) & np.isfinite(run).all(axis=1)
    y, wo = np.log(run[ok]), w[ok]
    vw = np.average(y.var(axis=1, ddof=1), weights=wo)
    vb = np.average((y.mean(axis=1) - np.average(y.mean(axis=1), weights=wo)) ** 2, weights=wo) - vw / ND
    x0 = H0[:, 1:].min(axis=0)
    o = np.argsort(np.where(np.isfinite(x0), x0, 0.0))
    veh = x0[o][np.searchsorted(np.cumsum(w0[o]) / w0.sum(), al.P3)]
    K = schedule(w)
    b = lambda p: float(-norm.ppf(np.clip(p, 1e-9, 1 - 1e-9)))

    def scheduled(v, K):
        r = (1 - D / K[None, :, None]).max(axis=1)                                # reduction needed in the run, (guideway, point)
        p = (v[:, None, None] * (r[:, :, None] > RED)).sum(axis=(0, 1)) / (ND * v.sum())
        k = np.where(p <= al.P3)[0]
        return b(p[0]), 100 * RED[k[0]] if len(k) else np.nan
    p1 = (w[:, None, None] * (D < K[None, :, None])).sum(axis=(0, 2)) / (ND * w.sum())
    s, B = scheduled(w, K), np.array([scheduled(v, schedule(v)) for v in W[1:]])
    at = D.argmin(axis=1)
    return dict(kd=rs.ROWS[j], nom=nom, knom=knom, vmin=vmin, K=K, k_veh=veh, m_veh=m(veh), k_all=pool[0], m_all=m(pool[0]), m_all_ci=np.quantile(m(pool[1:]), [0.05, 0.95]),
                ratio=pool[0] / K[-1], ratio_ci=np.quantile([p / schedule(v)[-1] for p, v in zip(pool[1:], W[1:])], [0.05, 0.95]),
                m_sur=m(surrogate_margin(U, H, w / w.sum())), share=vb / (vb + vw), lost=w[~ok].sum() / w.sum(), p0=(w[:, None] * (run == 0)).sum() / (ND * w.sum()), at=np.array([(w[:, None] * (at == i)).sum() / (ND * w.sum()) for i in range(NV)]),
                b_run=s[0], need=s[1], b_run_ci=np.quantile(B[:, 0], [0.05, 0.95]), need_ci=np.nanquantile(B[:, 1], [0.05, 0.95]), b_max=b(p1.max()), b_sum=b(p1.sum()),
                b_indep=b(1 - np.prod(1 - p1)))


def main(tmp, nproc=22, n_boot=300):
    t0 = time.time()
    d = load(tmp)
    w, which = d["w"], d["which"]
    rng = np.random.default_rng(5)
    W = np.array([w] + [w * np.bincount(np.concatenate([rng.choice(np.where(which == k)[0], (which == k).sum()) for k in np.unique(which)]), minlength=len(w)) for _ in range(n_boot)])
    with Pool(nproc) as pool:
        H0, w0 = nominal_all(tmp, pool)
        R = pool.map(row, [(j, d["U"], d["hi"][..., j], W, H0[..., j], w0) for j in range(NR)], chunksize=1)
    inf = np.isinf(d["hi"])
    L = ["%d + %d guideway samples, %d speeds V/Vc = %.2f-%.2f; row reference other than 1: %d of %d; no stable gain: %d; no upper end: %d, of these %d at 0.10 Vc"
         % ((which == 0).sum(), (which == 1).sum(), NV, rs.SPEEDS[0], rs.SPEEDS[-1], (d["n0"] != 1).sum(), d["n0"].size, np.isnan(d["hi"]).sum(), inf.sum(), inf[:, 0].sum())]
    for name, k in (("nominal upper end", "nom"), ("pooled beta = 3 frontier", "K")):
        L.append("%s in 1e7 V/m, V/Vc = %s" % (name, " ".join("%5.2f" % v for v in rs.SPEEDS)))
        L += ["   Kd %.1fe5                             %s" % (r["kd"] / 1e5, " ".join("%5.2f" % (x / 1e7) for x in r[k])) for r in R]
    L.append("constant gains: margins below the smallest nominal boundary over the speeds")
    for r in R:
        L.append("   Kd %.1fe5: nominal %.3e at V/Vc %.2f (%.0f %% of that at 0.80) | beta=3 margin: vehicle %.1f, all %.1f (%.1f-%.1f), surrogate %.1f | Kp %.3e, %.0f %% of the frontier at 0.80 (%.0f-%.0f) | guideway share %.2f | no stable gain at some speed: probability %.1e, guideways left out of the share: weight %.1e | speeds holding the minimum: %s"
                 % (r["kd"] / 1e5, r["knom"], r["vmin"], 100 * r["knom"] / r["nom"][-1], r["m_veh"], r["m_all"], *r["m_all_ci"], r["m_sur"], r["k_all"], 100 * r["ratio"], *(100 * r["ratio_ci"]), r["share"], r["p0"], r["lost"],
                    ", ".join("%.2f: %.0f %%" % (v, 100 * s) for v, s in zip(rs.SPEEDS, r["at"]) if s >= 0.05)))
    L.append("scheduled gains: Kp(V) = pooled beta = 3 frontier of every speed")
    for r in R:
        L.append("   Kd %.1fe5: index of the run %.2f (%.2f-%.2f); full dependence %.2f, independent speeds %.2f, sum of the probabilities %.2f | common reduction for beta = 3: %.1f %% (%.1f-%.1f)"
                 % (r["kd"] / 1e5, r["b_run"], *r["b_run_ci"], r["b_max"], r["b_indep"], r["b_sum"], r["need"], *r["need_ci"]))
    for name, sel in (("all %d rows" % NR, range(NR)), ("rows Kd >= 3.5e5", [j for j in range(NR) if rs.ROWS[j] > 3.4e5])):
        q = lambda k, f=np.median: f([R[j][k] for j in sel])
        L.append("%s, medians (ranges): constant: vehicle %.1f (%.1f-%.1f), all %.1f (%.1f-%.1f), share %.2f (%.2f-%.2f); scheduled: index %.2f (%.2f-%.2f), reduction %.1f %% (%.1f-%.1f)"
                 % (name, *(z for k in ("m_veh", "m_all", "share", "b_run", "need") for z in (q(k), q(k, np.min), q(k, np.max)))))
    best = max(R, key=lambda r: r["k_all"])
    top = max(R, key=lambda r: r["K"][-1])
    L.append("largest constant gain at beta = 3: Kp %.3e at Kd %.1fe5; largest frontier at 0.80 Vc on these rows: %.3e at Kd %.1fe5" % (best["k_all"], best["kd"] / 1e5, top["K"][-1], top["kd"] / 1e5))
    path = results.path(tmp, "speedrange")
    np.savez(path, speeds=rs.SPEEDS, **{k: np.array([r[k] for r in R]) for k in R[0]})
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 22)
