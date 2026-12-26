"""Pooled beta = 2, 3 frontiers at V/Vc = 0.8 by multiple importance sampling over several double loops.

Usage (from the code folder):  python pooled_tail_mis.py <results dir> [n_boot] [runs]
e.g.  python pooled_tail_mis.py ../results
      python pooled_tail_mis.py ../results 300 baseline,tailIS      (independent runs only)
      python pooled_tail_mis.py ../results 300 baseline,tailIS v030 (V/Vc = 0.3; v125: 1.25)
No classifier runs.  About one minute.

Why: Phi(-3) = 1.35e-3 is below 1/200, so with 200 plain Monte Carlo guideway samples the pooled beta = 3
frontier is set almost entirely by the least favourable one or two samples.  Every double loop of the result set
samples the guideway level from a known distribution (the baseline one, or one with a larger coefficient of variation
of ks, zeta or rhoA, or the widened proposal of the run with tag tailIS), so all of them can be combined into one
estimate of the pooled distribution function for the baseline distribution of Table 3:

    F(x) = sum_i w_i F_i(x) / sum_i w_i,   w_i = p(theta_i) / mean_k q_k(theta_i)      (balance heuristic)

where F_i is the conditional distribution function of guideway sample i, reconstructed from its conditional quantiles
at beta = 0..4 as in bootstrap_double_loop.py, p the baseline density and q_k the density of run k.  The runs with tags
ks035, zeta060, rhoA010 reuse the guideway draws of the baseline run (same seed, same standard normal values), so they
are not independent of it; the tailIS run uses its own seed.  Rows: those on which, for every run used, at least 95 % of
the baseline distribution (importance weights of that run) falls on samples whose vehicle-level surrogate has a held-out
error below 1 % (the criterion of analyse_double_loop.py, applied to the target rather than the proposal distribution).
A guideway sample without a stable gain on a row (soft supports at V/Vc = 1.25) counts as failed at every gain, also if
only some of its vehicle-level design points have none.  Rows on which such samples carry a weight of Phi(-3) or more have
no gain that is shown to reach beta = 3; they are left out and listed in the text file.
Output: pooled_tail_mis_<case>[_TAG].npz and .txt, case v080 by default.  Sampling uncertainty: bootstrap over the guideway samples of each run.
"""
import sys, os, math
import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import reliability as rl
import summarize_results as sr

NAMES = [rv.name for rv in rl.GUIDEWAY]
BASE = {rv.name: rv for rv in rl.GUIDEWAY}
# tag of the analysed double loop (sub name of frontier_double_loop_v080) -> overridden coefficients of variation
RUNS = [("", {}), ("ks035", {"ks": 0.35}), ("zeta060", {"zeta": 0.60}), ("rhoA010", {"rhoA": 0.10}),
        ("tailIS", {"ks": 0.45, "zeta": 0.70, "rhoA": 0.10})]
# case -> (tag of the vehicle-level files, V/Vc, prefix of the sub names; at 0.3 and 1.25 only the baseline and tailIS exist)
CASES = {"v080": ("0p80", 0.8, ""), "v030": ("0p30", 0.3, "v030"), "v125": ("1p25", 1.25, "v125")}


def sub_name(case, tag):
    return "_".join(x for x in (CASES[case][2], tag) if x)


def logpdf(name, x, cov):
    rv = BASE[name]
    if rv.dist == "lognormal":
        s = math.sqrt(math.log(1 + cov ** 2))
        return norm.logpdf(np.log(x), -0.5 * s * s, s) - np.log(x)
    if rv.dist == "normal":
        return norm.logpdf(x, 1.0, cov)
    raise ValueError(rv.dist)


def logdens(fac, over):
    return sum(logpdf(n, fac[:, i], over.get(n, BASE[n].cov)) for i, n in enumerate(NAMES))


def cdfs(lq, grid):
    """Conditional distribution functions on grid from log quantiles lq (n, 5) at beta = 0..4."""
    lq = np.minimum.accumulate(lq, axis=1)
    xs, bs = lq[:, ::-1], np.arange(5.0)[::-1]
    seg = (grid[None, None, :] > xs[:, 1:4, None]).sum(axis=1)
    x0 = np.take_along_axis(xs, seg, axis=1)
    x1 = np.take_along_axis(xs, seg + 1, axis=1)
    b = bs[seg] + (bs[seg + 1] - bs[seg]) / np.maximum(x1 - x0, 1e-12) * (grid[None, :] - x0)
    F = norm.cdf(-b)
    return np.where(np.isnan(lq).any(axis=1)[:, None], 1.0, F)                      # no stable gain: failed at every gain


def weights(fac, runs_used, which):
    lp = logdens(fac, {})
    lq = np.column_stack([logdens(fac, o) for _, o in runs_used])
    n = np.array([np.sum(which == k) for k in range(len(runs_used))], float)
    mx = lq.max(axis=1, keepdims=True)
    mix = np.log((np.exp(lq - mx) * (n / n.sum())[None, :]).sum(axis=1)) + mx[:, 0]
    return np.exp(lp - mix)


def main(tmp, n_boot=300, only=None, case="v080", seed=5):
    runs_used, data = [], []
    for tag, over in RUNS:
        if only is not None and (tag or "baseline") not in only:
            continue
        p = results.path(tmp, "frontier_double_loop_v080", sub_name(case, tag))
        if os.path.exists(p):
            runs_used.append((tag, over)); data.append(np.load(p))
    f, kdet, _, _ = sr.vehicle(tmp, CASES[case][0])
    # surrogate check of each sample (held-out error), from the packed per-sample results
    errs, nodes, points = [], [], []
    for (tag, over), d in zip(runs_used, data):
        pk = np.load(results.path(tmp, "double_loop_pack", sub_name(case, tag)))
        assert np.allclose(pk["factors"], d["factors"]), "pack and frontier file of run '%s' differ" % tag
        errs.append(pk["err"])
        nodes.append(np.isnan(pk["K_fit"]).any(axis=1))
        points.append(np.isnan(pk["K_fit"]).mean(axis=1))
    # a row is used if, for every run, at least 95 % of the target distribution (importance weights of that run alone)
    # falls on samples with held-out error below 1 %; for the baseline run this is the criterion of analyse_double_loop.py
    valid_w = []
    for (tag, over), d, e in zip(runs_used, data, errs):
        wk = np.exp(logdens(d["factors"], {}) - logdens(d["factors"], over))
        valid_w.append((wk[:, None] * (e < 0.01)).sum(axis=0) / wk.sum() >= 0.95)
    valid = np.logical_and.reduce(valid_w)
    rows = np.where(valid)[0]
    fac = np.vstack([d["factors"] for d in data])
    cond = np.concatenate([d["cond"] for d in data], axis=0)
    err = np.concatenate(errs, axis=0)
    which = np.concatenate([np.full(len(d["factors"]), k) for k, d in enumerate(data)])
    cond = np.where(np.concatenate(nodes, axis=0)[:, None, :], np.nan, cond)          # design points without a stable gain
    w = weights(fac, runs_used, which)
    grids = [np.linspace(np.nanmin(np.log(cond[:, :, j])) - 0.3, np.nanmax(np.log(cond[:, :, j])), 1500) for j in rows]
    nogain = np.array([w[np.isnan(cond[:, :, j]).any(axis=1)].sum() / w.sum() for j in rows])
    nopts = np.array([(w * np.concatenate(points, axis=0)[:, j]).sum() / w.sum() for j in rows])     # weighted share of design points
    keep = nogain < norm.cdf(-3.0)
    dropped = [(f["KDF"][j], a, b) for j, a, b in zip(rows[~keep], nogain[~keep], nopts[~keep])]
    rows, grids, nogain = rows[keep], [g for g, q in zip(grids, keep) if q], nogain[keep]
    Fs = [cdfs(np.log(cond[:, :, j]), g) for j, g in zip(rows, grids)]

    def pooled(idx):
        ww = w[idx]
        res = np.empty((2, len(rows)))
        for r, (g, F) in enumerate(zip(grids, Fs)):
            Fp = (ww[:, None] * F[idx]).sum(axis=0) / ww.sum()
            res[:, r] = np.exp(np.interp(norm.cdf(-np.array([2.0, 3.0])), Fp, g))
        return res

    allidx = np.arange(len(w))
    est = pooled(allidx)
    k = kdet[rows]
    share, bad1, bad3 = [], [], []
    for r, (j, g, F) in enumerate(zip(rows, grids, Fs)):
        i3 = np.searchsorted(g, np.log(est[1, r]))
        c = w * F[:, min(i3, len(g) - 1)]
        share.append(c.max() / c.sum())
        bad1.append(c[err[:, j] >= 0.01].sum() / c.sum())
        bad3.append(c[err[:, j] >= 0.03].sum() / c.sum())
    bad1, bad3 = np.array(bad1), np.array(bad3)
    # diagnostic for the baseline run alone on all its valid rows: share of the largest sample at its own frontier
    D0 = data[0]
    r0 = np.where(D0["valid"].astype(bool) & np.isfinite(D0["pooled"]).all(axis=0))[0]
    share0 = []
    for j in r0:
        L0 = np.log(D0["cond"][:, :, j])
        g0 = np.array([np.log(D0["pooled"][3, j])])
        F0 = cdfs(L0, g0)[:, 0]
        share0.append(F0.max() / F0.sum())
    share0 = np.array(share0)
    rs = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2, len(rows)))
    for b in range(n_boot):
        idx = np.concatenate([rs.choice(np.where(which == kk)[0], np.sum(which == kk)) for kk in range(len(data))])
        boot[b] = pooled(idx)
    lo, hi = np.quantile(boot, [0.05, 0.95], axis=0)
    hw = (hi - lo) / 2 / est
    base = data[0]["pooled"]
    lines = ["pooled frontiers by multiple importance sampling, V/Vc = %g, result set '%s'" % (CASES[case][1], results.TAG),
             "runs: %s; guideway samples %d; rows common to all runs %d; weights max %.2f, effective sample size %.0f"
             % ([t or "baseline" for t, _ in runs_used], len(w), len(rows), w.max(), w.sum() ** 2 / (w ** 2).sum())]
    for i, beta in enumerate((2, 3)):
        lines.append("beta=%d pooled margin: baseline run alone %s | combined %s; 90%% half-width %s"
                     % (beta, sr.rng_(1 - base[beta, rows] / k), sr.rng_(1 - est[i] / k), sr.rng_(hw[i], 0)))
    lines.append("baseline run alone, at its own pooled beta=3 frontier (%d rows): largest single-sample share of the pooled Pf "
                 "median %.3f, rows > 0.9: %d" % (len(r0), np.median(share0), (share0 > 0.9).sum()))
    lines.append("largest single-sample share of the pooled Pf at the combined beta=3 frontier: median %.2f, rows > 0.9: %d of %d"
                 % (np.median(share), (np.array(share) > 0.9).sum(), len(rows)))
    lines.append("share of the pooled Pf at the combined beta=3 frontier from samples with held-out surrogate error >= 1 %%: "
                 "median %.2f, max %.2f; >= 3 %%: median %.2f, max %.2f" % (np.median(bad1), bad1.max(), np.median(bad3), bad3.max()))
    lines.append("rows used (Kd, 1e5 V s/m): %s" % ", ".join("%.2f" % (x / 1e5) for x in f["KDF"][rows]))
    if nogain.max() > 0:
        lines.append("weight of guideway samples without stable gain on the rows used: max %.2e" % nogain.max())
    for kd, a, b in dropped:
        lines.append("row left out, Kd = %.2f: guideway samples without a stable gain for at least one design point have the weight %.2e "
                     "(beta at most %.2f if they are counted as failed), weighted share of the design points %.2e (beta %.2f)"
                     % (kd / 1e5, a, -norm.ppf(a), b, -norm.ppf(b)))
    sub = "" if only is None else "_".join(only)
    base_name = "pooled_tail_mis_" + case
    np.savez(results.path(tmp, base_name, sub), KDF=f["KDF"][rows], kdet=k, est=est, lo=lo, hi=hi,
             dropped=np.array(dropped).reshape(-1, 3), share=np.array(share), share_err1=bad1, share_err3=bad3, base_pooled=base[:, rows], runs=np.array([t or "baseline" for t, _ in runs_used]), weights=w, which=which)
    with open(results.path(tmp, base_name, sub).replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 300, a[3].split(",") if len(a) > 3 else None, a[4] if len(a) > 4 else "v080")
