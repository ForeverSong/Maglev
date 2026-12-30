"""Four checks on the assumed scatter and on the range of the gains, from the stored samples of the double loops (no classifier runs).

Usage (from the code folder):   python extra_sensitivity.py <results dir>                       (about a minute, 6 processes)

1. joint   both levels changed at once: the coefficients of variation of ks, zeta and rho A of Table 2 multiplied by s = 0.5 or 1 (importance
           weights as in joint_cov.py) and that of the electromagnet constant C equal to 0.05 or 0.10 (surrogates resampled as in
           covC_pooled.py, on the rows on which the extrapolation in C is accurate).  Median pooled beta = 3 margin, its ratio to the
           vehicle-level one, and share of the guideway level in the variance of ln Kp*.
2. tube    evacuated steel tube at 1000 km/h (run_tube.py with RESS_TUBE=shell16, shell22), voltage control: coefficients of variation of the
           damping, the stiffness and the mass of the wall changed one at a time, by importance weights (from the 48 vehicle samples per guideway).
3. target  pooled failure probability at the frontiers met for 95 % of the guideways (beta = 3 and 5.6), on the rows of the pooled frontiers.
4. wide    pooled failure probability at V/Vc = 0.8 for the proportional gain of the example of Supplement S6 (4.257e7 V/m) on the rows of
           run_speedrange.py, which extend to Kd = 7e5 V s/m, and the ratio between Kd = 7e5 and 4e5.
5. annual  probability that a line has at least one unstable run in a year of N_YEAR runs, on the pooled beta = 3 frontier and on the frontiers met
           for 95 % of the guideways: mean over the guideways of 1 - (1 - Pf(guideway))^N_YEAR (Section 6.5).
Output: extra_sensitivity[_TAG].npz and .txt.
"""
import glob
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy.stats import norm  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import covC_pooled as cp  # noqa: E402
import frontier_analysis as fa  # noqa: E402
import joint_cov as jc  # noqa: E402
import pooled_tail_mis as pt  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402

P3 = norm.cdf(-3.0)
N_YEAR = 10_000
S, COV_C = (1.0, 0.5), (0.05, 0.10)
TUBE = ({}, {"zeta": 0.20}, {"zeta": 0.60}, {"EI": 0.03}, {"rhoA": 0.03}, {"rhoA": 0.10})
BASE = {n: pt.BASE[n].cov for n in ("ks", "zeta", "rhoA")}


def joint(a):
    tmp, case = a
    runs = [r for r in pt.RUNS if r[0] in ("", "tailIS")]
    packs = [np.load(results.path(tmp, "double_loop_pack", pt.sub_name(case, t))) for t, _ in runs]
    c = np.load(results.path(tmp, "covC_pooled"))
    good, kd = c["good_" + case], c["KDF_" + case]
    ref = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
    kdet = ref["kdet"][good]
    rows = np.array([int(np.argmin(abs(packs[0]["KDF"] - x))) for x in kd[good]])
    fac = np.vstack([p["factors"] for p in packs])
    w0, ld = pt.weights(fac, runs, np.concatenate([np.full(len(p["factors"]), i) for i, p in enumerate(packs)])), pt.logdens(fac, {})
    x = np.linspace(np.log(0.03), np.log(1.6), 1800)
    n, nr = len(fac), len(rows)
    F = np.ones((2, n, nr, len(x)), np.float32)
    mean, var, i = np.full((2, n, nr), np.nan), np.full((2, n, nr), np.nan), 0
    for r, p in enumerate(packs):
        bad = np.isnan(p["K_fit"]).any(axis=1)
        for g in range(len(p["g"])):
            U = np.random.default_rng((9000, 19000)[r] + int(p["g"][g])).standard_normal((cp.N_S, 4))      # draws of covC_pooled.py
            for k, cv in enumerate(COV_C):
                V = U.copy()
                V[:, 1] *= cv / 0.05
                Y = fa.predict_log(p["coef"][g][:, rows], V, rl.VEHICLE) - np.log(kdet)
                mean[k, i], var[k, i] = Y.mean(axis=0), Y.var(axis=0)
                Y.sort(axis=0)
                for j in np.where(~bad[g, rows])[0]:
                    F[k, i, j] = np.searchsorted(Y[:, j], x, side="right") / cp.N_S
            i += 1
    veh = {0.05: np.median(c["veh05_" + case][good]), 0.10: np.median(c["veh10_" + case][good])}
    L, save = ["joint %s: %d of %d rows" % (case, nr, len(good))], []
    for s in S:
        w = w0 * np.exp(pt.logdens(fac, {q: v * s for q, v in BASE.items()}) - ld)
        ess, w = w.sum() ** 2 / (w ** 2).sum(), w / w.sum()
        for k, cv in enumerate(COV_C):
            G = np.tensordot(w, F[k], axes=(0, 0))
            m = 100 * (1 - np.exp([np.interp(P3, g, x) for g in G]))
            ok = np.isfinite(mean[k]).all(axis=1)
            u = (w[ok] / w[ok].sum())[:, None]
            vb, vw = (u * (mean[k][ok] - (u * mean[k][ok]).sum(axis=0)) ** 2).sum(axis=0), (u * var[k][ok]).sum(axis=0)
            sh = 100 * vb / (vb + vw)
            save.append((s, cv, np.median(m), veh[cv], np.median(sh), ess))
            L.append("   guideway CoVs x %.1f, CoV of C %.2f: median pooled margin %.1f (range %.1f-%.1f), vehicle level %.1f, ratio %.1f, guideway share %.0f (%.0f-%.0f) %%, more than half on %d of %d rows, ESS %.0f"
                     % (s, cv, np.median(m), m.min(), m.max(), veh[cv], np.median(m) / veh[cv], np.median(sh), sh.min(), sh.max(), (sh > 50).sum(), nr, ess))
    return "joint_" + case, L, np.array(save)


def tube(a):
    tmp, h, c = a
    import analyse_tube_shell as at
    D, _, fac, w0 = at.load(tmp, h)
    ref = np.load(results.path(tmp, "tube_shell"))
    nom, hi = ref["nom_%d_%d" % (h, c)], np.array([d["hi_%d" % c][1:49] for d in D])
    ld, n, x = pt.logdens(fac, {}), hi.shape[2], np.nan_to_num(hi)
    y = np.log(np.clip(x, 1.0, at.CAP * nom))
    mean, var = y.mean(axis=1), y.var(axis=1, ddof=1)
    L, save = ["tube, wall %d mm, %s: %d guideway samples, %d rows" % (h, at.NAMES[c], len(fac), n)], []
    for over in TUBE:
        w = w0 * np.exp(pt.logdens(fac, over) - ld)
        ess, w = w.sum() ** 2 / (w ** 2).sum(), w / w.sum()
        m = np.array([100 * (1 - at.quantile(x[:, :, j].ravel(), np.repeat(w, 48), P3) / nom[j]) for j in range(n)])
        if not over:
            assert np.allclose(m, ref["m_all_%d_%d" % (h, c)], atol=0.05), "margins differ from analyse_tube_shell.py"
        vw = w @ var
        vb = w @ (mean - w @ mean) ** 2 - vw / 48
        sh = 100 * vb / (vb + vw)
        save.append((np.median(m), m.min(), m.max(), np.median(sh), (sh > 50).sum(), ess))
        L.append("   %-18s median beta=3 margin %.1f (%.1f-%.1f), guideway share %.0f (%.0f-%.0f) %%, more than half on %d of %d rows, ESS %.0f"
                 % (", ".join("CoV of %s %.2f:" % q for q in over.items()) or "as in Table 2:", np.median(m), m.min(), m.max(), np.median(sh), sh.min(), sh.max(), (sh > 50).sum(), n, ess))
    return "tube_%d_%d" % (h, c), L, np.array(save)


def target(a, n_boot=300):
    tmp, case = a
    D, ref = jc.load(tmp, case), np.load(results.path(tmp, "conditional_tail"))
    rows = [int(np.argmin(abs(D["KDF"] - x))) for x in ref["rows_" + case]]
    P = jc.PoolN(D, rows)
    rs = np.random.default_rng(7)
    size = np.bincount(D["which"])
    C = np.array([np.concatenate([np.bincount(rs.integers(0, n, n), minlength=n) for n in size]) for _ in range(n_boot)])
    W = np.vstack([D["w"], C * D["w"]])
    W = W / W.sum(axis=1, keepdims=True)
    L, save = [], []
    for b in (3.0, 5.6):
        i = int(np.argmin(abs(ref["betas"] - b)))
        k = np.log(ref["c95_" + case][i])
        f = np.array([[np.interp(k[j], P.g[j], Fg) for Fg in P.F[j]] for j in range(len(rows))]).T          # (guideway, row)
        pf = W @ f
        med = np.median(pf, axis=1)
        save.append((b, med[0], *np.quantile(med[1:], [0.05, 0.95]), pf[0].min(), pf[0].max()))
        L.append("target %s: at the frontier met for 95 %% of the guideways at beta=%.1f (median margin %.1f %%) a random run on a random guideway fails with Pf %.1e (median over %d rows, 90 %% interval %.1e-%.1e; range over the rows %.1e-%.1e), beta %.2f (%.2f-%.2f)"
                 % (case, b, np.median(ref["c95_margin_" + case][i]), med[0], len(rows), *save[-1][2:], -norm.ppf(med[0]), -norm.ppf(pf[0].max()), -norm.ppf(pf[0].min())))
    return "target_" + case, L, np.array(save)


def annual(a, n_boot=300):
    """The conditional distribution functions follow from the quantiles at beta = 0-4 and their linear continuation in beta."""
    tmp, case = a
    D, ref = jc.load(tmp, case), np.load(results.path(tmp, "conditional_tail"))
    pool = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
    rows = [int(np.argmin(abs(D["KDF"] - x))) for x in pool["KDF"]]
    rt = np.array([int(np.argmin(abs(ref["rows_" + case] - x))) for x in pool["KDF"]])
    P = jc.PoolN(D, rows)
    lines = {"pooled frontier, beta=3": pool["est"][1]}
    lines.update({"frontier for 95 %% of the guideways, beta=%.1f" % b: ref["c95_" + case][int(np.argmin(abs(ref["betas"] - b)))][rt] for b in (3.0, 5.6)})
    w, L, save = D["w"] / D["w"].sum(), [], []
    rs, size = np.random.default_rng(7), np.bincount(D["which"])
    C = np.array([np.concatenate([np.bincount(rs.integers(0, n, n), minlength=n) for n in size]) for _ in range(n_boot)]) * D["w"]
    C = np.vstack([w, C / C.sum(axis=1, keepdims=True)])
    for name, k in lines.items():
        f = np.array([[np.interp(np.log(k[j]), P.g[j], Fg) for Fg in P.F[j]] for j in range(len(rows))]).T      # (guideway, row)
        q = C @ -np.expm1(N_YEAR * np.log1p(-np.minimum(f, 1 - 1e-12)))
        m, up = np.median(q, axis=1), w @ (f > 1.0 / N_YEAR)
        save.append((m[0], *np.quantile(m[1:], [0.05, 0.95]), q[0].min(), q[0].max(), np.median(up)))
        L.append("annual %s, %s: a line has an unstable run in %d runs with probability %.3f (median over %d rows, 90 %% interval %.3f-%.3f; range over the rows %.3f-%.3f); fraction of lines with Pf > 1/%d: %.3f"
                 % (case, name, N_YEAR, m[0], len(rows), *save[-1][1:5], N_YEAR, save[-1][5]))
    return "annual_" + case, L, np.array(save)


def wide(a, k=4.257e7, n_boot=300):
    import analyse_speedrange as ar
    import run_speedrange as rs
    D = ar.load(a[0])
    i, R, w, size = int(np.argmin(abs(np.array(rs.SPEEDS) - 0.8))), np.array(rs.ROWS), D["w"], np.bincount(D["which"])
    f = (np.where(np.isnan(D["hi"][:, i, 1:49]), 0.0, D["hi"][:, i, 1:49]) <= k).mean(axis=1)                 # (guideway, row); no stable gain: failed
    p, rng = w @ f / w.sum(), np.random.default_rng(3)
    j4, j7, q = int(np.argmin(abs(R - 4e5))), int(np.argmin(abs(R - 7e5))), []
    for _ in range(n_boot):
        b = np.concatenate([o + rng.integers(0, n, n) for o, n in zip(np.r_[0, np.cumsum(size)[:-1]], size)])
        q.append((w[b] @ f[b, j7]) / max(w[b] @ f[b, j4], 1e-9))
    lo, hi = np.quantile(q, [0.05, 0.95])
    return "wide", ["wide v080: Kp %.3e, pooled Pf per row (Kd in 1e5): %s; ratio of Kd 7.0 to 4.0: %.1f (90 %% interval %.1f-%.1f)"
                    % (k, " ".join("%.1f:%.1e" % (r / 1e5, x) for r, x in zip(R, p) if r >= 3.5e5), p[j7] / p[j4], lo, hi)], np.array([p[j4], p[j7], lo, hi])


def call(a):
    return globals()[a[0]](a[1:])


def main(tmp):
    jobs = [("joint", tmp, c) for c in ("v080", "v030", "v125")] + [("tube", tmp, h, c) for h in (22, 16) for c in (1, 0)] + [("target", tmp, c) for c in ("v030", "v080", "v125")] + [("annual", tmp, c) for c in ("v030", "v080", "v125")] + [("wide", tmp)]
    with Pool(6) as p:
        res = p.map(call, jobs, chunksize=1)
    L = [x for _, y, _ in res for x in y]
    np.savez(results.path(tmp, "extra_sensitivity"), **{k: v for k, _, v in res})
    with open(results.path(tmp, "extra_sensitivity")[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
