"""Quantities of the two combined double loops (baseline and tailIS, 600 guideway samples) that need no classifier runs.

Usage (from the code folder):  python combined_checks.py <results dir> [n_boot]
e.g.  python combined_checks.py ../results 300          (about eight minutes)

1. conf95   frontier met for 95 % of the guideways (Eq. conf) and that of the median guideway, as weighted quantiles of the
            conditional frontiers over the 600 samples, with a bootstrap interval; three speeds; beta = 2, 3, 4.
2. allrows  median pooled beta = 3 margin over all rows with a result (surrogate rows and directly simulated rows).
3. speedV   V/Vc = 0.8: the speed V varies from run to run but is sampled with the guideway.  With the emulator of
            value_of_information_mis.py the 95 % frontier is computed for V at the guideway level and at the run level.
4. lowgain  V/Vc = 0.8: margins and variance shares on the rows with the smallest gains (Kd <= 1.4e5 V s/m).
The sensitivity to the coefficients of variation of ks, zeta and rhoA is in cov_sensitivity_mis.py, which also checks on
which rows the surrogate remains accurate.
Output: combined_checks[_TAG].npz and .txt.
"""
import sys, os
import numpy as np
from scipy.stats import norm, qmc

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import reliability as rl
import summarize_results as sr
import pooled_tail_mis as pt
import pooled_best as pb
from value_of_information import pooled_quantile
from value_of_information_mis import features, fit, NAMES

RUNS2 = [r for r in pt.RUNS if r[0] in ("", "tailIS")]


def load(tmp, case):
    data = [np.load(results.path(tmp, "frontier_double_loop_v080", pt.sub_name(case, t))) for t, _ in RUNS2]
    pack = [np.load(results.path(tmp, "double_loop_pack", pt.sub_name(case, t))) for t, _ in RUNS2]
    P = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
    KDF = data[0]["KDF"]
    rows = np.array([int(np.argmin(abs(KDF - x))) for x in P["KDF"]])
    fac = np.vstack([d["factors"] for d in data])
    which = np.concatenate([np.full(len(d["factors"]), i) for i, d in enumerate(data)])
    cond = np.concatenate([d["cond"] for d in data], axis=0)
    nan = np.concatenate([np.isnan(p["K_fit"]).any(axis=1) for p in pack], axis=0)
    cond = np.where(nan[:, None, :], 1e-3, cond)[:, :, rows]          # no stable gain: conditional frontier below every gain
    return dict(KDF=KDF[rows], k=P["kdet"], est=P["est"], fac=fac, which=which, w=pt.weights(fac, RUNS2, which), cond=cond,
                plain=data[0]["cond"][:, :, rows])


def wq(x, w, q):
    """Weighted quantile (centred cumulative weights), x (n,), q scalar."""
    o = np.argsort(x)
    c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return np.exp(np.interp(q, c, np.log(x[o])))


def conf(D, idx, b, q):
    return np.array([wq(D["cond"][idx, b, j], D["w"][idx], q) for j in range(len(D["KDF"]))])


def main(tmp, n_boot=300):
    L, out = [], {}
    DD = {c: load(tmp, c) for c in ("v030", "v080", "v125")}
    for case, D in DD.items():
        n = len(D["w"])
        rs = np.random.default_rng(3)
        boots = [np.concatenate([rs.choice(np.where(D["which"] == a)[0], np.sum(D["which"] == a)) for a in (0, 1)]) for _ in range(n_boot)]
        for b in (2, 3, 4):
            q05, q50 = conf(D, np.arange(n), b, 0.05), conf(D, np.arange(n), b, 0.5)
            B = np.array([conf(D, i, b, 0.05) for i in boots])
            lo, hi = np.quantile(B, [0.05, 0.95], axis=0)
            med = np.quantile(np.median(1 - B / D["k"], axis=1), [0.05, 0.95])
            p05 = np.quantile(D["plain"][:, b], 0.05, axis=0)
            L.append("conf95 %s beta=%d (%d rows): 95 %% of guideways %s, 90%% half-width %s, 90%% interval of the median %.1f-%.1f; "
                     "plain loop %s; median guideway %s" % (case, b, len(D["k"]), sr.rng_(1 - q05 / D["k"]), sr.rng_((hi - lo) / 2 / q05),
                                                            100 * med[0], 100 * med[1], sr.rng_(1 - p05 / D["k"]), sr.rng_(1 - q50 / D["k"])))
            out["conf95_%s_%d" % (case, b)] = np.array([q05, lo, hi, q50])
        for b in (2, 3):
            d = D["est"][b - 2] / out["conf95_%s_%d" % (case, b)][0]
            m = 100 * (out["conf95_%s_%d" % (case, b)][0] - D["est"][b - 2]) / D["k"]
            L.append("conf95 %s beta=%d: pooled margin minus 95%% margin %+.1f .. %+.1f points (median %+.1f)" % (case, b, m.min(), m.max(), np.median(m)))
        out["KDF_" + case], out["kdet_" + case] = D["KDF"], D["k"]

    for case in ("v030", "v080"):
        S, R = pb.surrogate(tmp, case), pb.direct(tmp, case)
        ms = 1 - DD[case]["est"][1] / DD[case]["k"]
        md = 1 - R["est"][1] / R["nominal"]
        assert np.isfinite(S["p3"]).sum() == len(ms)
        L.append("allrows %s: pooled beta=3 margin, surrogate rows %s (%d), direct rows %s (%d), all %d rows %s"
                 % (case, sr.rng_(ms), len(ms), sr.rng_(md), len(md), len(ms) + len(md), sr.rng_(np.r_[ms, md])))

    # speed at the run level or at the guideway level
    D = DD["v080"]
    z, w = np.log(D["fac"]), D["w"]
    mu = (w[:, None] * z).sum(axis=0) / w.sum()
    sd = np.sqrt((w[:, None] * (z - mu) ** 2).sum(axis=0) / w.sum())
    iV = NAMES.index("V")
    n_g, n_v = 2000, 400
    rs = np.random.default_rng(8)
    ug = norm.ppf(qmc.LatinHypercube(d=5, seed=rs).random(n_g))
    uv = norm.ppf(qmc.LatinHypercube(d=1, seed=rs).random(n_v))[:, 0]
    fz = lambda u: np.column_stack([np.log(rl.GUIDEWAY[i].x_factor(u[:, i])) for i in range(5)])
    res = []
    for j in range(len(D["k"])):
        Y = np.log(D["cond"][:, :, j])
        fits = [fit(z, Y, w, mu, sd, d) for d in (2, 3)]
        i = int(np.argmin([f[2] for f in fits]))
        A, E, _ = fits[i]
        eps = E[rs.choice(len(E), n_g, p=w / w.sum())]
        q_guid = np.exp((features(fz(ug), mu, sd, i + 2) @ A + eps)[:, 3])
        q_run = np.empty(n_g)
        uu = np.repeat(ug, n_v, axis=0); uu[:, iV] = np.tile(uv, n_g)
        lq = (features(fz(uu), mu, sd, i + 2) @ A).reshape(n_g, n_v, 5) + eps[:, None, :]
        for g in range(n_g):
            q_run[g] = pooled_quantile(lq[g], 3.0, ngrid=200)
        res.append([np.quantile(q_guid, 0.05), np.quantile(q_run, 0.05), np.median(q_guid), np.median(q_run)])
    res = np.array(res) / D["k"][:, None]
    L.append("speedV v080 95%% frontier beta=3, emulator: V at guideway level %s; at run level %s; run minus guideway margin %+.1f .. %+.1f points (median %+.1f)"
             % (sr.rng_(1 - res[:, 0]), sr.rng_(1 - res[:, 1]), *(100 * np.array([f(res[:, 0] - res[:, 1]) for f in (np.min, np.max, np.median)]))))
    L.append("speedV v080 median guideway: V at guideway level %s; at run level %s; run minus guideway margin %+.1f .. %+.1f points"
             % (sr.rng_(1 - res[:, 2]), sr.rng_(1 - res[:, 3]), *(100 * np.array([f(res[:, 2] - res[:, 3]) for f in (np.min, np.max)]))))
    out["speedV"] = res

    F0 = np.load(results.path(tmp, "frontier_double_loop_v080"))
    low = np.where(D["KDF"] <= 1.45e5)[0]
    j0 = [int(np.argmin(abs(F0["KDF"] - x))) for x in D["KDF"][low]]
    L.append("lowgain v080 Kd %s: Kp* %s V/m; pooled beta=3 margin %s; guideway share %s; shares %s" % (
        ["%.1f" % (x / 1e5) for x in D["KDF"][low]], ["%.2e" % x for x in D["k"][low]], sr.rng_(1 - D["est"][1][low] / D["k"][low]),
        sr.rng_(1 - F0["share"][-1, j0]), {str(v): "%.2f" % np.median(F0["share"][i, j0]) for i, v in enumerate(F0["share_vars"])}))

    np.savez(results.path(tmp, "combined_checks"), **out)
    with open(results.path(tmp, "combined_checks").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300)
