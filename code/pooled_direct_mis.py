"""Pooled beta = 2, 3 frontiers on the rows without surrogate, from the direct double loops combined by importance sampling.

Usage (from the code folder):   python pooled_direct_mis.py <results dir> <case> [n_boot]        case: v080 or v030
e.g.  python pooled_direct_mis.py ../results v080
No classifier runs except the nominal boundary.  Seconds.

run_double_loop_direct.py counts, for every guideway sample i, the failures among n_vehicle vehicle samples on a grid of
Kp.  With guideway samples from the baseline distribution and from the widened one (tag tailIS) the pooled probability is
    Pf(Kp) = sum_i w_i n_fail_i(Kp) / n_vehicle / sum_i w_i,     w_i as in pooled_tail_mis.py (balance heuristic).
The frontier is the first exceedance of Phi(-beta), interpolated in ln Pf between the grid points as in
analyse_double_loop_direct.py; bootstrap over the guideway samples of each run.  Only rows present in both runs are used.
Output: frontier_double_loop_direct_mis_<case>[_TAG].npz and .txt
"""
import sys, os, glob
import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import results
import reliability as rl
import pooled_tail_mis as pm
import analyse_double_loop_direct as ad

WIDE = {"ks": 0.45, "zeta": 0.70, "rhoA": 0.10}
CASES = {"v080": (["", "tailIS"], "gamma_table_v080.npz"), "v030": (["v030", "v030_tailIS"], os.path.join("tables", "speed_0p30.npz"))}


def read(tmp, sub):
    tag = "_".join(x for x in (results.TAG, sub) if x)
    files = sorted(glob.glob(os.path.join(tmp, "double_loop_direct" + ("_" + tag if tag else ""), "g_*.npz")))
    if not files:                                                                   # packed samples (pack_results.py)
        pack = os.path.join(tmp, "double_loop_direct_all" + ("_" + tag if tag else "") + ".npz")
        if not os.path.exists(pack):
            return None
        d = np.load(pack)
        n = d["n_vehicle"][:, None, None].astype(float)
        return dict(rows=d["rows"], Kp=d["Kp"], fac=d["factors"], p=d["n_fail"] / n, t=d["n_2t"] / n)
    D = [np.load(f) for f in files]
    return dict(rows=D[0]["rows"], Kp=D[0]["Kp"], fac=np.stack([d["factors"] for d in D]),
                p=np.stack([d["n_fail"] / float(d["n_vehicle"]) for d in D]), t=np.stack([d["n_2t"] / float(d["n_vehicle"]) for d in D]))


def main(tmp, case, n_boot=1000):
    subs, table = CASES[case]
    runs, D = [], []
    for sub, over in zip(subs, ({}, WIDE)):
        d = read(tmp, sub)
        if d is None:
            raise SystemExit("no results of the direct double loop '%s': run run_double_loop_direct.py first" % (sub or "baseline"))
        runs.append((sub or "baseline", over)); D.append(d)
    rows = np.array([r for r in D[0]["rows"] if all(np.any(np.isclose(d["rows"], r)) for d in D)])
    Kp = D[0]["Kp"]
    assert all(np.allclose(d["Kp"], Kp) for d in D)
    sel = [[int(np.argmin(np.abs(d["rows"] - r))) for r in rows] for d in D]
    P = np.concatenate([d["p"][:, s] for d, s in zip(D, sel)])                      # (guideway, row, Kp)
    T = np.concatenate([d["t"][:, s] for d, s in zip(D, sel)])
    fac = np.vstack([d["fac"] for d in D])
    which = np.concatenate([np.full(len(d["fac"]), k) for k, d in enumerate(D)])
    w = pm.weights(fac, runs, which)
    betas = (2.0, 3.0)

    def frontier(idx):
        pf = np.tensordot(w[idx], P[idx], axes=(0, 0)) / w[idx].sum()
        return pf, ad.frontiers(pf, 1.0, Kp, betas)

    pf, est = frontier(np.arange(len(w)))
    b0 = np.where(which == 0)[0]
    plain = ad.frontiers(P[b0].mean(axis=0), 1.0, Kp, betas)
    rng = np.random.default_rng(7)
    boot = np.array([frontier(np.concatenate([rng.choice(np.where(which == k)[0], np.sum(which == k)) for k in range(len(D))]))[1]
                     for _ in range(n_boot)])
    lo, hi = np.nanquantile(boot, [0.05, 0.95], axis=0)
    tab = dict(np.load(os.path.join(tmp, table)))
    nominal, _ = rl.boundary(tab, rl.vehicle_params(np.zeros(len(rl.VEHICLE))), rows)
    share, two = [], []
    for r in range(len(rows)):
        k = min(int(np.searchsorted(Kp, est[1, r])), len(Kp) - 1)
        c = w * P[:, r, k]
        share.append(c.max() / c.sum() if c.sum() > 0 else np.nan)
        two.append((w * T[:, r, k]).sum() / c.sum() if c.sum() > 0 else np.nan)
    lines = ["direct double loops %s, V/Vc = %s: %s guideway samples; effective sample size %.0f"
             % (" + ".join(r[0] for r in runs), case, " + ".join(str(int(np.sum(which == k))) for k in range(len(D))), w.sum() ** 2 / (w ** 2).sum())]
    for r in range(len(rows)):
        lines.append("Kd=%.2fe5 nominal %.3fe7 | beta=2 %.3fe7 (margin %.1f %%) | beta=3 %.3fe7 (margin %.1f %%, 90 %% interval %.3f-%.3fe7), "
                     "plain loop %.3fe7 (%.1f %%) | largest single share %.2f | 2T share %.2f"
                     % (rows[r] / 1e5, nominal[r] / 1e7, est[0, r] / 1e7, 100 * (1 - est[0, r] / nominal[r]), est[1, r] / 1e7,
                        100 * (1 - est[1, r] / nominal[r]), lo[1, r] / 1e7, hi[1, r] / 1e7, plain[1, r] / 1e7,
                        100 * (1 - plain[1, r] / nominal[r]), share[r], two[r]))
    np.savez(results.path(tmp, "frontier_double_loop_direct_mis_" + case), rows=rows, Kp=Kp, pf=pf, betas=betas, frontier_interp=est,
             ci_lo=lo, ci_hi=hi, plain=plain, nominal=nominal, share=share, share_2t=two, weights=w, which=which, factors=fac,
             runs=[r[0] for r in runs])
    with open(results.path(tmp, "frontier_double_loop_direct_mis_" + case).replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
