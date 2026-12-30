"""Conditional reliability frontiers for a given guideway up to beta = 6, with the Hill classifier itself (no surrogate).

Usage (from the code folder):   python conditional_tail.py <results dir> run [n_processes] [trial]      about 1 h with 22 processes
                                python conditional_tail.py <results dir>                                evaluation (about a minute)

The stored vehicle-level surrogates cover |u| <= 4 and give frontiers up to beta = 4.  Here the boundary position is evaluated by the
classifier for every sample.  Importance sampling: scrambled Sobol points in standard normal space with the standard deviations SCALE
for (M, C, R, gap); the frontier is the weighted quantile at Phi(-beta).
  nominal     nominal guideway, all Kd rows with a vehicle-level result in the paper, N_NOM samples
  guideways   the 95 % frontier (frontier met for 95 % of the guideways, Eq. conf of the paper) is the 5 % quantile of the conditional
              frontiers over the 600 guideway samples of the two double loops (combined_checks.py).  Only the guideways within the lowest
              WINDOW of the weighted distribution of the stored beta = 4 frontier are computed, row by row, with N_G samples each
Stored per sample and row: k, boundary position as in the paper (reliability.boundary), and hi, upper end of the first stable interval
from the full count of unstable exponents, anchored by a second count along a column of the gain plane (nan: no stable gain).
Output: <results>/conditional_tail_<TAG>/nominal_<case>_XXX.npz, g_<case>_XXXX.npz (a run can be interrupted and resumed);
evaluation: conditional_tail[_TAG].npz and .txt.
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

SCALE = np.array([2.0, 3.0, 1.5, 2.5])                                   # M, C, R, gap
N_NOM, CHUNK, N_G, WINDOW = 8192, 128, 2048, 0.10
BETAS = np.array([2.0, 3.0, 4.0, 4.5, 5.0, 5.6, 6.0])
CASES = {"v030": (0.3, 2.0e5, "0p30"), "v080": (0.8, 2.4e5, "0p80"), "v125": (1.25, 2.2e5, "1p25")}   # speed ratio, anchor row, file key
GW = ("ks", "EI", "rhoA", "zeta", "V")


def points(n, seed):
    return norm.ppf(np.clip(qmc.Sobol(4, scramble=True, seed=seed).random(n), 1e-12, 1 - 1e-12)) * SCALE


def ln_weight(U):
    """Logarithm of the density of the standard normal distribution over that of the sampled one."""
    return (-0.5 * U ** 2 + 0.5 * (U / SCALE) ** 2 + np.log(SCALE)).sum(axis=1)


def track(ev):
    """Reordering of prob_stability.track_branches for all rows at once: ev (row, Omega, branch).  The assignment between neighbouring
    samples of Omega does not depend on the order of the branches; where the cheapest partners are all different they are the optimal
    assignment, elsewhere it is solved for."""
    from scipy.optimize import linear_sum_assignment
    a, b = ev[:, :-1, :, None], ev[:, 1:, None, :]
    cost = np.abs(a - b) / (np.abs(a) + np.abs(b) + 1.0)                 # (row, Omega, branch, next branch)
    nx = cost.argmin(axis=3)
    n = ev.shape[2]
    for r, w in np.argwhere((np.sort(nx, axis=2) != np.arange(n)).any(axis=2)):
        nx[r, w] = linear_sum_assignment(cost[r, w])[1]
    out, order = ev.copy(), np.broadcast_to(np.arange(n), (len(ev), n))
    for w in range(ev.shape[1] - 1):
        order = np.take_along_axis(nx[:, w], order, axis=1)
        out[:, w + 1] = np.take_along_axis(ev[:, w + 1], order, axis=1)
    return out


def crossings(z, frac):
    """prob_stability.crossings for one row, called only for the branches on which Im(Kp) changes sign or has an end point."""
    import prob_stability as ps
    im = z.imag
    near = np.abs(im[-1]) < 1.0e-6 * np.maximum(np.abs(z.real[-1]), 1.0)
    slope = (im[1] - im[0]) / (frac[1] - frac[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        start = frac[0] - im[0] / slope
    b = near | (im[:-1] * im[1:] < 0).any(axis=0) | (np.abs(start) < 1.01 * frac[0]) | ~np.isfinite(z).all(axis=0)
    return ps.crossings(z[:, b], frac)


def evaluate(pp, tab, rows, anchor, full=False, tau=0.0, dyn=None, kc=0.0):
    """Boundary position as in reliability.boundary, upper end of the first stable interval by the full count, and row reference.

    The eigenvalue problem of actuator.eig_sweep is linear in Kd, M(Kd) = M0 + Kd M1, so that all rows are solved in one batch; the
    results are those of actuator.rows and actuator.column (checked to 1e-9).  tau, dyn: amplifier lag and dynamic mass (two_mass.py); kc: current feedback (actuator.py).  full: return lo, hi, fr, n0 as two_mass.windows."""
    import actuator as ac
    import prob_stability as ps
    kdiv, frac, V = (pp.R + kc) * np.sqrt(pp.M * pp.g / pp.C), tab["frac"], float(tab["V"])
    ref, kd = 1.05 * kdiv, np.append(rows, anchor)
    EA3, A1, A1b, P, R4, S4, T = ac.matrices(pp, V, frac * 2.0 * np.pi * V / pp.L, tab["H"], tab["cp"], int(tab["N"]), int(tab["cp_order"]),
                                             int(tab["gamma_order"]), tau, "lag", dyn, kc)
    X = np.linalg.solve(EA3, np.concatenate([S4, T], axis=2))
    n = P.shape[1]
    B = EA3 @ np.linalg.inv(A1)
    Y = np.linalg.solve(R4, np.concatenate([B @ (P - A1 @ X[:, :, n:]), -B @ (A1 @ X[:, :, :n])], axis=2))
    ev = np.linalg.eigvals(Y[None, :, :, :n] + kd[:, None, None, None] * Y[None, :, :, n:])
    cr = [crossings(z, frac) for z in track(ev)]
    col = ps.crossings(ps.track_branches(np.linalg.eigvals(np.linalg.solve(S4, B @ P - T - ref * R4))), frac)
    at = [1 + sum(c[1] * c[2] for c in x if c[0] < ref) for x in cr]
    base = 1 + at[-1] - sum(c[1] * c[2] for c in col if c[0] < anchor)
    k, hi, n0 = np.full(len(rows), np.nan), np.full(len(rows), np.nan), np.empty(len(rows))
    lo, fr = hi.copy(), hi.copy()
    for j in range(len(rows)):
        n0[j] = base + sum(c[1] * c[2] for c in col if c[0] < kd[j]) - at[j]
        up = [c[0] for c in cr[j] if c[1] > 0 and c[0] > 1.5 * kdiv]
        k[j] = min(up) if up else np.nan
        lo[j], hi[j], fr[j] = ac.window(cr[j], None, n0[j])
    return (lo, hi, fr, n0) if full else (k, hi, n0)


def batch(tab, p0, U, rows, anchor):
    import reliability as rl
    K, H, N0 = (np.full((len(U), len(rows)), np.nan) for _ in range(3))
    for i, u in enumerate(U):
        try:
            K[i], H[i], N0[i] = evaluate(rl.vehicle_params(u, p0=p0), tab, rows, anchor)
        except FloatingPointError:                                       # steady air gap not positive: no levitation, counts as failure
            pass
    return K, H, N0


def nominal(a):
    path, case, tpath, rows, seed, i = a
    if os.path.exists(path):
        return 0.0
    from karel_hill import KarelParameters
    t0 = time.time()
    U = points(N_NOM, seed)[i * CHUNK:(i + 1) * CHUNK]
    K, H, N0 = batch(dict(np.load(tpath)), KarelParameters(), U, rows, CASES[case][1])
    _save(path, U=U, K=K, H=H, N0=N0, rows=rows)
    return time.time() - t0


def guideway(a):
    path, case, i, fac, rows, tpath, n = a
    if os.path.exists(path):
        return 0.0
    import build_gamma_table as bg
    from karel_hill import KarelParameters
    t0 = time.time()
    speed, anchor, _ = CASES[case]
    p0, f = KarelParameters(), dict(zip(GW, fac))
    pg = replace(p0, **{k: getattr(p0, k) * x for k, x in f.items() if k != "V"})
    V = speed * p0.Vc * f["V"]
    if tpath:
        tab = dict(np.load(tpath))
        assert abs(float(tab["V"]) / V - 1) < 1e-9 and abs(float(tab["ks"]) / pg.ks - 1) < 1e-9
        tab["H"], tab["cp"] = tab["H"].astype(complex), tab["cp"].astype(complex)
    else:
        tab = bg.build(pg, V, n_interior=60, nfreq=12001)
    U = points(n, 40000 + i)
    K, H, N0 = batch(tab, pg, U, rows, anchor)
    _save(path, U=U, K=K, H=H, N0=N0, rows=rows, factors=fac, index=i)
    return time.time() - t0


def _save(path, **kw):
    """Write under a temporary name first, so that an interrupted run leaves no incomplete file."""
    np.savez_compressed(path[:-4] + ".part.npz", **kw)
    os.replace(path[:-4] + ".part.npz", path)


def selection(tmp, case):
    """Guideway samples (index, run, number, factors) and the rows on which each of them is needed."""
    import combined_checks as cc
    D = cc.load(tmp, case)
    w, cond = D["w"] / D["w"].sum(), D["cond"][:, 4]
    need = np.zeros(cond.shape, dtype=bool)
    for j in range(cond.shape[1]):
        o = np.argsort(cond[:, j])
        need[o[np.cumsum(w[o]) - 0.5 * w[o] < WINDOW], j] = True
    return D, need


def jobs_of(tmp, trial=False):
    import results
    from run_speed_frontier import OUT
    out = os.path.join(tmp, "conditional_tail_" + results.TAG + ("_trial" if trial else ""))
    os.makedirs(out, exist_ok=True)
    A, B = [], []
    for s, (case, (_, _, key)) in enumerate(CASES.items()):
        fv = np.load(results.path(tmp, OUT[key]))
        tpath = os.path.join(tmp, "gamma_table_v080.npz") if case == "v080" else os.path.join(tmp, "tables", "speed_%s.npz" % key)
        A += [(os.path.join(out, "nominal_%s_%03d.npz" % (case, i)), case, tpath, fv["KDF"][fv["valid"]], 700 + s, i) for i in range(1 if trial else N_NOM // CHUNK)]
        D, need = selection(tmp, case)
        first = np.array([np.where(D["which"] == k)[0][0] for k in (0, 1)])
        sel = np.where(need.any(axis=1))[0]
        for i in (sel[::max(1, len(sel) // 4)][:4] if trial else sel):
            r, g = int(D["which"][i]), int(i - first[D["which"][i]])
            t = os.path.join(tmp, "actuator_tables_%s_%s%s" % (results.TAG, case, ("", "_tailIS")[r]), "g_%04d.npz" % g)
            B.append((os.path.join(out, "g_%s_%04d.npz" % (case, i)), case, int(i), D["fac"][i], D["KDF"][need[i]], t if os.path.exists(t) else "", 64 if trial else N_G))
    return out, A, sorted(B, key=lambda b: -len(b[4]))                                  # longest first


def run(tmp, nproc=22, trial=False):
    import results
    from run_lowgain import low_priority
    results.check_model()
    out, A, B = jobs_of(tmp, trial)
    print("%s: %d nominal batches, %d guideway samples with %d rows in total" % (out, len(A), len(B), sum(len(b[4]) for b in B)), flush=True)
    for name, f, jobs in (("nominal", nominal, A), ("guideways", guideway, B)):
        t0, work = time.time(), 0.0
        with Pool(nproc, initializer=low_priority) as pool:
            for k, s in enumerate(pool.imap_unordered(f, jobs, chunksize=1)):
                work += s
                if (k + 1) % 25 == 0 or k + 1 == len(jobs):
                    print("conditional_tail %s: %d of %d, %.0f s elapsed, %.0f core-s" % (name, k + 1, len(jobs), time.time() - t0, work), flush=True)


def quantiles(U, X, W=None):
    """Weighted quantiles of X (sample, row) at Phi(-BETAS); nan counts as failure at every gain.  W: extra factors (bootstrap counts)."""
    lw, p = ln_weight(U), norm.cdf(-BETAS)
    X = np.where(np.isnan(X), 0.0, X)
    w = np.exp(lw) * (1.0 if W is None else W) / len(U)
    q = np.empty((len(BETAS), X.shape[1]))
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j])
        q[:, j] = X[o, j][np.minimum(np.searchsorted(np.cumsum(w[o]), p), len(o) - 1)]
    return q


def wq(x, w, q):
    """Weighted quantile (centred cumulative weights), as in combined_checks.py; inf: above the window."""
    o = np.argsort(x)
    c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    k = int(np.searchsorted(c, q))
    a, b = max(k - 1, 0), min(k, len(c) - 1)
    if not np.isfinite(x[o[b]]) or a == b:
        return x[o[a]]
    lx = np.log(np.maximum(x[o[[a, b]]], 1.0))
    return float(np.exp(lx[0] + (lx[1] - lx[0]) * (q - c[a]) / (c[b] - c[a])))


def evaluate_all(tmp, n_boot=200, sub=""):
    import results
    from run_speed_frontier import OUT
    d = os.path.join(tmp, "conditional_tail_" + results.TAG + sub)
    L, out, rng, med = [], {"betas": BETAS}, np.random.default_rng(11), lambda x: "%.1f-%.1f (median %.1f)" % (np.min(x), np.max(x), np.median(x))
    b34 = [list(BETAS).index(3.0), list(BETAS).index(4.0)]
    for case, (speed, _, key) in CASES.items():
        fv = np.load(results.path(tmp, OUT[key]))
        F = [np.load(f) for f in sorted(glob.glob(os.path.join(d, "nominal_%s_*.npz" % case))) if ".part" not in f]
        if F:
            U, K, H, N0 = (np.concatenate([f[q] for f in F]) for q in ("U", "K", "H", "N0"))
            rows, kdet = F[0]["rows"], fv["k_det"][fv["valid"]]
            assert np.allclose(rows, fv["KDF"][fv["valid"]])
            q = quantiles(U, K)
            m = 100 * (1 - q / kdet)
            bs = np.array([100 * (1 - quantiles(U, K, np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U))) / kdet) for _ in range(n_boot)])
            lo, hi = np.quantile(bs, [0.05, 0.95], axis=0)
            mh = 100 * (1 - quantiles(U, H) / kdet)
            L.append("%s nominal guideway, %d rows, %d samples; no boundary %d, row reference other than 1: %d" % (case, len(rows), len(U), np.isnan(K).sum(), (N0 != 1).sum()))
            for i, b in enumerate(BETAS):
                L.append("   beta %.1f: margin %s, width of the 90 %% interval per row at most %.1f (median %.1f); full count minus boundary position at most %.2f points"
                         % (b, med(m[i]), (hi - lo)[i].max(), np.median((hi - lo)[i]), np.abs(mh[i] - m[i]).max()))
            old = np.array([100 * (1 - fv["frontier"][list(fv["betas"]).index(b)][fv["valid"]] / kdet) for b in (3.0, 4.0)])
            L.append("   check against the stored surrogate frontiers, points per row: beta 3 %+.2f to %+.2f, beta 4 %+.2f to %+.2f" % tuple(x for a, o in zip(b34, old) for x in ((m[a] - o).min(), (m[a] - o).max())))
            out.update({"nom_rows_" + case: rows, "nom_margin_" + case: m, "nom_lo_" + case: lo, "nom_hi_" + case: hi, "nom_full_" + case: mh, "nom_kdet_" + case: kdet})
        files = [f for f in sorted(glob.glob(os.path.join(d, "g_%s_*.npz" % case))) if ".part" not in f]
        if not files:
            continue
        D, need = selection(tmp, case)
        w, n, nr = D["w"], len(D["w"]), len(D["KDF"])
        Q, QH, err, bad, miss = np.full((len(BETAS), n, nr), np.inf), np.full((len(BETAS), n, nr), np.inf), [], 0, need.sum()
        for f in files:
            with np.load(f) as z:
                i, U, K, H, N0 = int(z["index"]), z["U"], z["K"], z["H"], z["N0"]
                j = [int(np.argmin(np.abs(D["KDF"] - r))) for r in z["rows"]]
            Q[:, i, j], QH[:, i, j] = quantiles(U, K), quantiles(U, H)
            miss -= len(j)
            bad += (N0 != 1).sum()
            err.append((Q[b34][:, i, j] / D["cond"][i][[3, 4]][:, j] - 1).T)
        err = 100 * np.concatenate(err)
        c5 = np.array([[wq(Q[b, :, j], w, 0.05) for j in range(nr)] for b in range(len(BETAS))])
        c5h = np.array([[wq(QH[b, :, j], w, 0.05) for j in range(nr)] for b in range(len(BETAS))])
        old = np.array([[wq(D["cond"][:, b, j], w, 0.05) for j in range(nr)] for b in (3, 4)])
        W = [np.concatenate([np.bincount(rng.integers(0, m_, m_), minlength=m_) for m_ in np.bincount(D["which"])]) * w for _ in range(n_boot)]
        bs = np.array([[[wq(Q[b, :, j], x, 0.05) for j in range(nr)] for b in range(len(BETAS))] for x in W])
        m, mb = 100 * (1 - c5 / D["k"]), 100 * (1 - bs / D["k"])
        lo, hi = np.quantile(mb, [0.05, 0.95], axis=0)
        L.append("%s 95 %% of the guideways, %d rows, %d guideway samples computed, missing pairs %d; row reference other than 1: %d" % (case, nr, len(files), miss, bad))
        for i, b in enumerate(BETAS):
            t = np.quantile(np.median(mb[:, i], axis=1), [0.05, 0.95])
            L.append("   beta %.1f: margin %s, 90 %% interval of the median %.1f-%.1f, per row at most %.1f wide; full count: median %.1f" % (b, med(m[i]), *t, (hi - lo)[i].max(), np.median(100 * (1 - c5h[i] / D["k"]))))
        for a, b in enumerate((3, 4)):
            z = 100 * (old[a] - c5[b34[a]]) / D["k"]
            L.append("   check against the stored surrogate frontiers, beta %d: conditional frontiers %+.2f %% in the median (5-95 %%: %+.2f to %+.2f); 95 %% frontier %+.2f to %+.2f points of margin per row"
                     % (b, np.median(err[:, a]), *np.quantile(err[:, a], [0.05, 0.95]), z.min(), z.max()))
        out.update({"rows_" + case: D["KDF"], "kdet_" + case: D["k"], "c95_" + case: c5, "c95_lo_" + case: lo, "c95_hi_" + case: hi, "c95_full_" + case: c5h, "c95_margin_" + case: m})
    if not L:
        raise SystemExit("no results in " + d)
    path = results.path(tmp, "conditional_tail" + sub)
    np.savez(path, **out)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv
    if len(a) < 2:
        raise SystemExit(__doc__)
    tr = "trial" in a
    if len(a) > 2 and a[2] == "run":
        run(a[1], int(a[3]) if len(a) > 3 else 22, tr)
    if not tr:
        evaluate_all(a[1])
