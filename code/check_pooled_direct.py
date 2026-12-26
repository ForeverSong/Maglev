"""Direct check of the pooled beta = 3 frontiers: the guideway samples that govern them, classified without the surrogates.

Usage (from the code folder):   python check_pooled_direct.py <results dir> [run|eval] [n_processes]
e.g.  python check_pooled_direct.py ../results run 14        (about 10 min; eval: seconds)

The pooled frontiers (pooled_tail_mis.py) rest on one quadratic surrogate of ln Kp* per guideway sample, fitted on 48
vehicle-level design points, and on compliance tables with 60 uniform intervals of Omega.  Here, on every row of ROWS, the
guideway samples that together carry SHARE of the pooled failure probability at UP times the combined beta = 3 frontier are
repeated with an adaptively refined Omega grid (build_gamma_table.build_adaptive), and N_V vehicle-level samples (scrambled
Sobol points) are classified directly.  With F_i the surrogate distribution function of Kp* used by pooled_tail_mis.py,
    F_i,corrected(x) = F_i(x) + mean_v [ 1(Kp*_direct,v < x) - 1(Kp*_surrogate,v < x) ],
so that the sampling error of the N_V vehicles nearly cancels.  The frontier is recomputed with the corrected functions of the
repeated samples and the original ones of all others.
Output: check_pooled_direct_<TAG>/<case>_<index>.npz, check_pooled_direct[_TAG].npz and .txt.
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

ROWS = {"v030": None, "v125": np.array([0.9, 1.0, 1.1, 1.3, 1.5, 2.0, 2.5, 3.0]) * 1e5,         # None: all rows with a surrogate
        "v080": np.array([2.3, 2.5, 2.8, 3.2, 3.5, 3.8, 5.0, 5.4, 5.8]) * 1e5}
SPEED = {"v030": 0.3, "v080": 0.8, "v125": 1.25}
SHARE, UP, N_V = 0.97, 1.1, 128


def load(tmp, case):
    import results
    import pooled_tail_mis as pm
    mis = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
    data = [np.load(results.path(tmp, "frontier_double_loop_v080", pm.sub_name(case, s))) for s in ("", "tailIS")]
    pack = [np.load(results.path(tmp, "double_loop_pack", pm.sub_name(case, s))) for s in ("", "tailIS")]
    KDF = data[0]["KDF"]
    rows = mis["KDF"] if ROWS[case] is None else np.array([k for k in ROWS[case] if np.any(np.isclose(mis["KDF"], k))])
    j = np.array([int(np.argmin(np.abs(KDF - k))) for k in rows])
    r = np.array([int(np.argmin(np.abs(mis["KDF"] - k))) for k in rows])
    cond = np.concatenate([d["cond"] for d in data])
    nan = np.concatenate([np.isnan(p["K_fit"]).any(axis=1) for p in pack])
    return dict(rows=rows, est=mis["est"][1, r], kdet=mis["kdet"][r], w=mis["weights"], fac=np.vstack([d["factors"] for d in data]),
                cond=np.where(nan[:, None, :], np.nan, cond)[:, :, j], coef=np.concatenate([p["coef"] for p in pack])[:, :, j])


def select(d):
    """(guideway, row) pairs that carry SHARE of the pooled Pf at UP times the frontier."""
    import pooled_tail_mis as pm
    S = np.zeros((len(d["w"]), len(d["rows"])), bool)
    for r in range(len(d["rows"])):
        c = d["w"] * pm.cdfs(np.log(d["cond"][:, :, r]), np.array([np.log(UP * d["est"][r])]))[:, 0]
        o = np.argsort(-c)
        S[o[:int(np.searchsorted(np.cumsum(c[o]) / c.sum(), SHARE)) + 1], r] = True
    return S


def one(a):
    path, case, i, f, rows, coef = a
    if os.path.exists(path):
        return 0.0
    import build_gamma_table as bg
    import frontier_analysis as fa
    import reliability as rl
    from karel_hill import KarelParameters
    t0 = time.time()
    p0 = KarelParameters()
    fac = dict(zip([rv.name for rv in rl.GUIDEWAY], f))
    pg = replace(p0, **{k: getattr(p0, k) * x for k, x in fac.items() if k != "V"})
    tab = bg.build_adaptive(pg, SPEED[case] * p0.Vc * fac["V"])
    U = norm.ppf(np.clip(qmc.Sobol(4, scramble=True, seed=90_000 + i).random(N_V), 1e-9, 1 - 1e-9))
    K = np.array([rl.boundary(tab, rl.vehicle_params(u, p0=pg), rows)[0] for u in U])
    np.savez(path, case=case, i=i, rows=rows, factors=f, K=K, K_surrogate=np.exp(fa.predict_log(coef, U, rl.VEHICLE)), n_omega=len(tab["frac"]),
             seconds=time.time() - t0)
    return time.time() - t0


def main(tmp, mode="eval", nproc=14):
    import pooled_tail_mis as pm
    import results
    from run_lowgain import low_priority
    out = os.path.join(tmp, "check_pooled_direct_" + results.TAG)
    D = {c: load(tmp, c) for c in SPEED}
    S = {c: select(d) for c, d in D.items()}
    jobs = [(os.path.join(out, "%s_%04d.npz" % (c, i)), c, int(i), D[c]["fac"][i], D[c]["rows"][S[c][i]], D[c]["coef"][i][:, S[c][i]])
            for c in SPEED for i in np.where(S[c].any(axis=1))[0]]
    if mode == "run":
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        with Pool(nproc, initializer=low_priority) as pool:
            for k, s in enumerate(pool.imap_unordered(one, jobs)):
                if (k + 1) % 50 == 0 or k + 1 == len(jobs):
                    print("%d of %d guideway samples, %.0f s" % (k + 1, len(jobs), time.time() - t0), flush=True)
    L, save, p3 = [], {}, norm.cdf(-3.0)
    for c, d in D.items():
        new, big, no = np.full(len(d["rows"]), np.nan), [], 0
        files = {j[2]: np.load(j[0]) for j in jobs if j[1] == c}
        pts = np.array([f["n_omega"] for f in files.values()])
        for r, kd in enumerate(d["rows"]):
            x = np.linspace(np.log(0.5 * d["est"][r]), np.log(1.6 * d["est"][r]), 1200)
            F = pm.cdfs(np.log(d["cond"][:, :, r]), x)
            for i in np.where(S[c][:, r])[0]:
                f = files[i]
                q = int(np.argmin(np.abs(f["rows"] - kd)))
                kd_, ks_ = np.log(np.where(np.isnan(f["K"][:, q]), 1e-9, f["K"][:, q])), np.log(f["K_surrogate"][:, q])
                no += int(np.isnan(f["K"][:, q]).sum())
                F[i] = np.clip(F[i] + (kd_[:, None] < x).mean(axis=0) - (ks_[:, None] < x).mean(axis=0), 0.0, 1.0)
                big.append(np.median(np.abs(np.exp(kd_ - ks_) - 1)))
            P = np.maximum.accumulate((d["w"][:, None] * F).sum(axis=0) / d["w"].sum())
            new[r] = np.exp(np.interp(p3, P, x))
        m0, m1 = 100 * (1 - d["est"] / d["kdet"]), 100 * (1 - new / d["kdet"])
        big = np.array(big)
        L.append("%s: %d guideway samples, %d sample-row pairs, %d vehicles each; %d-%d samples of Omega; no boundary found %d; median |direct/surrogate - 1| "
                 "of Kp* per pair: median %.2f %%, above 2 %% on %d pairs, largest %.1f %%"
                 % (c, len(files), S[c].sum(), N_V, pts.min(), pts.max(), no, 100 * np.median(big), (big > 0.02).sum(), 100 * big.max()))
        for r, kd in enumerate(d["rows"]):
            L.append("   Kd=%.2fe5: %3d samples | beta=3 margin, surrogates %.1f %%, direct %.1f %% (%+.1f points)" % (kd / 1e5, S[c][:, r].sum(), m0[r], m1[r], m1[r] - m0[r]))
        L.append("%s: change of the beta=3 margin %+.1f to %+.1f points, medians over these rows %.1f and %.1f %%"
                 % (c, (m1 - m0).min(), (m1 - m0).max(), np.median(m0), np.median(m1)))
        save.update({"rows_" + c: d["rows"], "margin_surrogate_" + c: m0, "margin_direct_" + c: m1})
    np.savez(results.path(tmp, "check_pooled_direct"), **save)
    with open(results.path(tmp, "check_pooled_direct").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "eval", int(sys.argv[3]) if len(sys.argv) > 3 else 14)
