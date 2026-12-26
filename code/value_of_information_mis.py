"""Value of identifying guideway properties, with the guideway samples of both double loops (baseline and tailIS).

Usage (from the code folder):  python value_of_information_mis.py <results dir> [n_proc] [cases]
e.g.  python value_of_information_mis.py ../results 8 v080,v030,v125
No classifier runs.  About five minutes for the three speeds with 8 processes.

Same question and scenarios as value_of_information.py, which used the 200 samples of the plain loop.  Here the emulator is
fitted to the 600 guideway samples of the two loops that also give the pooled frontiers of the paper (pooled_tail_mis.py), so
that the case without identification can be compared with those frontiers.

Emulator.  On each row, ln q_b (conditional quantile of Kp* at Phi(-b), b = 0..4) is regressed on a full polynomial of
degree 2 or 3 in the standardised logarithms of the five guideway factors (weighted least squares; the weight of a sample is
the square root of its importance weight, a compromise between the bulk of the target distribution and its tail, which the
widened loop was drawn to cover).  The degree with the smaller importance-weighted leave-one-out error of ln q_3 is taken on
each row.  Residuals are resampled jointly over b with the importance weights and treated as unidentified.  Samples without
a stable gain (V/Vc = 1.25 only) are left out of the fit; their weight is printed.

Identified variables take n_id stratified values from their prior (exact identification); the others are drawn n_rest times.
Output: value_of_information_mis_<case>[_TAG].npz and .txt.
"""
import sys, os, itertools
from multiprocessing import Pool
import numpy as np
from scipy.stats import norm, qmc

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import reliability as rl
import summarize_results as sr
import pooled_tail_mis as pt
from value_of_information import pooled_quantile

NAMES = [rv.name for rv in rl.GUIDEWAY]                   # ks, EI, rhoA, zeta, V
SCENARIOS = [(), ("ks",), ("zeta",), ("rhoA",), ("ks", "zeta"), ("ks", "zeta", "rhoA")]
N_ID, N_REST = 100, 4000


def features(z, mu, sd, degree):
    s = (z - mu) / sd
    cols = [np.ones(len(s))]
    for d in range(1, degree + 1):
        for c in itertools.combinations_with_replacement(range(s.shape[1]), d):
            cols.append(np.prod(s[:, c], axis=1))
    return np.column_stack(cols)


def fit(z, Y, w, mu, sd, degree):
    X = features(z, mu, sd, degree)
    r = w ** 0.25                                           # square root of the regression weight w ** 0.5
    A, *_ = np.linalg.lstsq(r[:, None] * X, r[:, None] * Y, rcond=None)
    E = Y - X @ A
    Q, _ = np.linalg.qr(r[:, None] * X)
    loo = E[:, 3] / (1 - (Q ** 2).sum(axis=1))
    return A, E, np.sqrt((w * loo ** 2).sum() / w.sum())


def row_task(a):
    z, Y, w, mu, sd, seed = a
    fits = [fit(z, Y, w, mu, sd, d) for d in (2, 3)]
    d = int(np.argmin([f[2] for f in fits]))
    A, E, loo = fits[d]
    rs = np.random.default_rng(seed)
    p = w / w.sum()
    out = {}
    for S in SCENARIOS:
        idx = [NAMES.index(nm) for nm in S]
        free = [i for i in range(len(NAMES)) if i not in idx]
        n_id = N_ID if S else 8                             # eight repetitions without identification
        uid = norm.ppf(qmc.LatinHypercube(d=len(S), seed=rs).random(n_id)) if S else np.zeros((n_id, 0))
        F = np.empty(n_id)
        for q in range(n_id):
            u = np.empty((N_REST, len(NAMES)))
            u[:, free] = norm.ppf(qmc.LatinHypercube(d=len(free), seed=rs).random(N_REST))
            u[:, idx] = uid[q]
            zz = np.column_stack([np.log(rl.GUIDEWAY[i].x_factor(u[:, i])) for i in range(len(NAMES))])
            lq = features(zz, mu, sd, d + 2) @ A + E[rs.choice(len(E), N_REST, p=p)]
            F[q] = pooled_quantile(lq, 3.0, ngrid=400)
        out[S] = F
    return d + 2, loo, out


def weighted_median(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o]) - 0.5 * w[o]
    return np.interp(0.5 * w.sum(), c, x[o])


def load(tmp, case):
    """Weighted conditional quantiles of both loops on the rows of the pooled frontier; tasks[r] = (z, ln q, w, mu, sd, seed)."""
    runs = [r for r in pt.RUNS if r[0] in ("", "tailIS")]
    data = [np.load(results.path(tmp, "frontier_double_loop_v080", pt.sub_name(case, t))) for t, _ in runs]
    pack = [np.load(results.path(tmp, "double_loop_pack", pt.sub_name(case, t))) for t, _ in runs]
    P = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
    KDF = data[0]["KDF"]
    rows = np.array([int(np.argmin(abs(KDF - x))) for x in P["KDF"]])
    fac = np.vstack([d["factors"] for d in data])
    which = np.concatenate([np.full(len(d["factors"]), i) for i, d in enumerate(data)])
    w = pt.weights(fac, runs, which)
    cond = np.concatenate([d["cond"] for d in data], axis=0)
    nan = np.concatenate([np.isnan(p["K_fit"]).any(axis=1) for p in pack], axis=0)
    cond = np.where(nan[:, None, :], np.nan, cond)
    z = np.log(fac)
    mu = (w[:, None] * z).sum(axis=0) / w.sum()
    sd = np.sqrt((w[:, None] * (z - mu) ** 2).sum(axis=0) / w.sum())
    tasks, lost = [], []
    for r, j in enumerate(rows):
        ok = np.isfinite(cond[:, :, j]).all(axis=1)
        lost.append(w[~ok].sum() / w.sum())
        tasks.append((z[ok], np.log(cond[ok][:, :, j]), w[ok], mu, sd, 1000 + r))
    return KDF, rows, P, fac, tasks, lost


def main(tmp, n_proc=8, case="v080"):
    KDF, rows, P, fac, tasks, lost = load(tmp, case)
    with Pool(n_proc) as pool:
        res = pool.map(row_task, tasks, chunksize=1)
    k, est = P["kdet"], P["est"][1]
    deg = np.array([x[0] for x in res]); loo = np.array([x[1] for x in res])
    lines = ["value of identifying guideway variables, V/Vc = %g, result set '%s'; %d guideway samples (baseline and tailIS), "
             "%d rows; n_identified %d, n_rest %d" % (pt.CASES[case][1], results.TAG, len(fac), len(rows), N_ID, N_REST),
             "emulator of ln q_3: degree 3 on %d rows, leave-one-out rms error %s; weight of samples left out (no stable gain): max %.1e"
             % ((deg == 3).sum(), sr.rng_(loo), max(lost)),
             "pooled beta=3 margin, importance sampling: %s" % sr.rng_(1 - est / k)]
    out = {"KDF": KDF[rows], "kdet": k, "est": est, "loo": loo, "degree": deg}
    upper = KDF[rows] >= 4.8e5
    for S in SCENARIOS:
        F = np.array([x[2][S] for x in res])
        out["S_" + ("none" if not S else "_".join(S))] = F
        mm, gain = 1 - np.median(F, axis=1) / k, F.mean(axis=1) / est - 1
        t = "identified %-18s margin, median line: %s; expected gain over pooled frontier: %s" % (
            "{" + ", ".join(S) + "}", sr.rng_(mm), sr.rng_(gain))
        if case == "v080":
            t += "; rising branch and below 2T band %s; upper branch %s" % (sr.rng_(mm[~upper]), sr.rng_(mm[upper]))
        lines.append(t)
        if not S:
            d = F.mean(axis=1) / est - 1
            lines.append("  check, emulator without identification against importance sampling: frontier %+.1f .. %+.1f %% (median %+.1f %%)"
                         % (100 * d.min(), 100 * d.max(), 100 * np.median(d)))
    q50 = np.array([weighted_median(t[1][:, 3], t[2]) for t in tasks])
    out["all_known"] = np.exp(q50)
    lines.append("all guideway variables known (conditional frontier, data): margin, median guideway %s" % sr.rng_(1 - np.exp(q50) / k))
    np.savez(results.path(tmp, "value_of_information_mis_" + case), **out)
    with open(results.path(tmp, "value_of_information_mis_" + case).replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    a = sys.argv
    for c in (a[3].split(",") if len(a) > 3 else ["v080", "v030", "v125"]):
        main(a[1], int(a[2]) if len(a) > 2 else 8, c)
