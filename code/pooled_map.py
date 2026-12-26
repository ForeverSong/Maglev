"""Pooled failure probability over the gain plane at V/Vc = 0.8, for Fig. 1 (no classifier runs, a few seconds).

Usage:  python pooled_map.py [results dir]
Inputs (results dir, current result set of results.py):
        frontier_double_loop_v080 and double_loop_pack, baseline and tailIS   conditional quantiles and surrogates (600 guideways)
        frontier_double_loop_direct(_mis)_v080                                direct double loops on the other rows
        frontier_vehicle_v080                                                 vehicle-level surrogate, nominal guideway
Output: pooled_map_v080[_TAG].npz with
        KDF, Kp, pf (row, Kp)    pooled failure probability: importance-weighted mean of the conditional distribution functions
                                 on the surrogate rows (as in pooled_tail_mis.py), direct simulation on the others
        surrogate (row)          True where the surrogate estimate is used
        x, veh, all, row_kd, q_* density of the boundary position Kp*/Kp*_det on one row, vehicle level alone and all variables
"""
import os
import sys
import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import frontier_analysis as fa
import pooled_best as pb
import pooled_tail_mis as pm
import reliability as rl
import results

ROW = 5.6e5                 # row of the density panel
RUNS = [("", {}), ("tailIS", {"ks": 0.45, "zeta": 0.70, "rhoA": 0.10})]


def loops(tmp):
    d = [np.load(results.path(tmp, "frontier_double_loop_v080", t)) for t, _ in RUNS]
    p = [np.load(results.path(tmp, "double_loop_pack", t)) for t, _ in RUNS]
    fac = np.vstack([x["factors"] for x in d])
    which = np.concatenate([np.full(len(x["factors"]), k) for k, x in enumerate(d)])
    w = pm.weights(fac, RUNS, which)
    cond = np.concatenate([x["cond"] for x in d])
    nogain = np.concatenate([np.isnan(x["K_fit"]).any(axis=1) for x in p])
    coef = np.concatenate([x["coef"] for x in p])
    return d[0]["KDF"], w / w.sum(), np.where(nogain[:, None, :], np.nan, cond), nogain, coef


def main(tmp):
    KDF, w, cond, nogain, coef = loops(tmp)
    s, dd = pb.surrogate(tmp, "v080"), pb.direct(tmp, "v080")
    Kp = np.linspace(5e4, 8.0e7, 800)
    pf, sur = np.full((len(KDF), len(Kp)), np.nan), np.isfinite(s["p3"])
    for j in np.where(sur)[0]:
        pf[j] = w @ pm.cdfs(np.log(cond[:, :, j]), np.log(Kp))
    for kd, row in zip(dd["rows"], dd["pf"]):
        j = int(np.argmin(np.abs(KDF - kd)))
        if not sur[j]:
            pf[j] = np.interp(Kp, dd["Kp"], row)
    print("rows: %d surrogate, %d direct, %d empty" % (sur.sum(), (~sur & np.isfinite(pf[:, 0])).sum(), np.isnan(pf[:, 0]).sum()))
    f = np.load(results.path(tmp, "frontier_vehicle_v080"))
    k = f["k_det"]
    b = list(f["betas"])
    print("  Kd/1e5  Kdet/1e7  veh b3 %%  pooled b3 %%  Pf at Kdet")
    for j in np.where(sur)[0]:
        print("  %.2f    %.2f      %5.1f     %5.1f       %.2f" % (KDF[j] / 1e5, k[j] / 1e7, 100 * (1 - f["frontier"][b.index(3.0), j] / k[j]),
              100 * (1 - s["p3"][j] / k[j]), np.interp(k[j], Kp, pf[j])))
    pd = np.array([np.interp(a, Kp, q) for a, q in zip(k, pf)])
    line = "pooled failure probability at the nominal boundary, all %d rows: %.2f to %.2f, median %.2f" % (len(pd), pd.min(), pd.max(), np.median(pd))
    # density of the boundary position on one row
    j = int(np.argmin(np.abs(KDF - ROW)))
    U = np.random.default_rng(13).standard_normal((4000, len(rl.VEHICLE)))
    X = fa.features(U, rl.VEHICLE)
    Yv = np.exp(fa.sample(f["coef"][:, [j]], rl.VEHICLE, 400_000, seed=11)[:, 0]) / k[j]
    Ya = np.exp(X @ coef[:, :, j].T) / k[j]                                     # (vehicle sample, guideway)
    edges = np.linspace(0.3, 1.9, 161)
    veh = np.histogram(Yv, edges, density=True)[0]
    al = np.histogram(Ya.ravel(), edges, weights=np.repeat(w[None], len(X), 0).ravel(), density=False)[0]
    al = al / (len(X) * np.diff(edges))
    out = dict(KDF=KDF, Kp=Kp, pf=pf, surrogate=sur, x=0.5 * (edges[1:] + edges[:-1]), veh=veh, all=al, row_kd=KDF[j], k_det=k[j],
               q_veh=f["frontier"][b.index(3.0), j] / k[j], q_all=s["p3"][j] / k[j], pf_det=np.interp(k[j], Kp, pf[j]))
    line += "\n" + ("density row Kd = %.2fe5: beta = 3 at %.3f (vehicle) and %.3f (all) of the deterministic boundary; mass %.3f, %.3f; no stable gain: %d"
          % (KDF[j] / 1e5, out["q_veh"], out["q_all"], (veh * np.diff(edges)).sum(), (al * np.diff(edges)).sum(), nogain[:, j].sum()))
    print(line)
    with open(results.path(tmp, "pooled_map_v080").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write(line + "\n")
    np.savez_compressed(results.path(tmp, "pooled_map_v080"), **out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results"))
