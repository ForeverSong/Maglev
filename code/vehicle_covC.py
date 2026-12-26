"""Vehicle-level beta = 3 margins with a larger scatter of the electromagnet constant C (CoV 0.10), without a surrogate.

Usage:  python vehicle_covC.py <results dir> run [n_processes] [n_samples]     classifier runs, about 2 min on 28 cores
        python vehicle_covC.py <results dir>                                   evaluation of the stored samples (seconds)

The stored vehicle-level surrogates cover |u| <= 4 of the baseline, i.e. C within +-20 %.  With a CoV of 0.10 (+-40 %) the
branch that forms the boundary changes within the range of C on many rows, and quadratic or cubic surrogates are no longer
accurate there (held-out error above 1 %; samples near the quantile are missed on some rows).  Kp* is therefore evaluated with the Hill classifier itself
for every sample (nominal guideway, V/Vc = 0.3, 0.8, 1.25; all Kd rows on which the paper reports vehicle-level margins).

Importance sampling: scrambled Sobol points; M, R and the gap from their distributions, C from a normal distribution with
twice the standard deviation (CoV 0.20).  The quantile at Phi(-3) is taken from the weighted samples.  Combinations
without a stable gain count as failed.  Check: the same samples weighted to a CoV of 0.05 against the stored frontiers of
the paper.  90 % intervals by bootstrap (conservative for Sobol points).
Margin = 1 - frontier / deterministic boundary, in per cent.

Output: vehicle_covC010_samples<_tag>.npz (run), vehicle_covC010<_tag>.npz and .txt (evaluation)
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy.stats import norm, qmc  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import reliability as rl  # noqa: E402
import results  # noqa: E402
from run_speed_frontier import OUT  # noqa: E402

TAGS = ("0p30", "0p80", "1p25")
COV_SAMPLED = 0.20
IC = [rv.name for rv in rl.VEHICLE].index("C")
RVS = tuple(rl.RV("C", "vehicle", "normal", cov=COV_SAMPLED) if rv.name == "C" else rv for rv in rl.VEHICLE)
_TAB = {}


def work(a):
    key, tpath, u, kd = a
    if tpath not in _TAB:
        _TAB[tpath] = dict(np.load(tpath))
    return key, rl.boundary(_TAB[tpath], rl.vehicle_params(u, rvs=RVS), kd)[0]


def run(tmp, nproc=28, n=4096):
    t0 = time.time()
    out, jobs = {"cov_sampled": COV_SAMPLED}, []
    for s, t in enumerate(TAGS):
        fv = np.load(results.path(tmp, OUT[t]))
        kd = fv["KDF"][fv["valid"]]
        U = norm.ppf(np.clip(qmc.Sobol(len(RVS), scramble=True, seed=300 + s).random(n), 1e-9, 1 - 1e-9))
        U[:, IC] = np.clip(U[:, IC], -4.5, 4.5)                       # keeps C > 0; beyond any relevant quantile
        path = os.path.join(tmp, "gamma_table_v080.npz") if t == "0p80" else os.path.join(tmp, "tables", "speed_%s.npz" % t)
        out["KDF_" + t], out["U_" + t], out["K_" + t] = kd, U, np.full((n, len(kd)), np.nan)
        jobs += [((t, i), path, u, kd) for i, u in enumerate(U)]
    with Pool(nproc) as pool:
        for (t, i), k in pool.imap_unordered(work, jobs, chunksize=8):
            out["K_" + t][i] = k
    np.savez(results.path(tmp, "vehicle_covC010_samples"), m_half_width=rl.M_HALF_WIDTH, **out)
    print("%d classifier points, %d processes, %.0f s" % (len(jobs), nproc, time.time() - t0))


def weights(u, cov):
    """Density of N(0, cov) over that of the sampled N(0, COV_SAMPLED) at C/C_nom - 1 = COV_SAMPLED u."""
    r = COV_SAMPLED / cov
    return r * np.exp(-0.5 * (r * r - 1.0) * u * u) / len(u)


def evaluate(tmp):
    S = np.load(results.path(tmp, "vehicle_covC010_samples"))
    p3, rng, out, lines = norm.cdf(-3.0), np.random.default_rng(5), {}, []
    say = lambda s: (print(s), lines.append(s))  # noqa: E731
    say("result set %r; vehicle level, beta=3, classifier only (no surrogate)" % results.TAG)
    for t in TAGS:
        fv = np.load(results.path(tmp, OUT[t]))
        ok = fv["valid"]
        kdet, kd, u = fv["k_det"][ok], S["KDF_" + t] / 1e5, S["U_" + t][:, IC]
        X = np.where(np.isnan(S["K_" + t]), 0.0, S["K_" + t]) / kdet
        base = 100 * (1 - fv["frontier"][list(fv["betas"]).index(3.0)][ok] / kdet)
        n, order = len(u), np.argsort(X, axis=0)
        W = [np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(300)]
        m, wid = {}, {}
        for cov in (0.10, 0.05):
            w = weights(u, cov)
            Q = np.array([[X[order[:, j], j][min(np.searchsorted(np.cumsum((c * w)[order[:, j]]), p3), n - 1)] for j in range(len(kd))] for c in W])
            q = np.quantile(Q[1:], [0.05, 0.95], axis=0)
            m[cov], wid[cov] = 100 * (1 - Q[0]), 100 * (q[1] - q[0])
        d = m[0.10] - base
        say("V/Vc %s, %d rows, %d samples; samples without a stable gain: %d" % (t, len(kd), n, np.isnan(S["K_" + t]).any(axis=1).sum()))
        say("   C CoV 0.10: margin %.1f-%.1f (median %.1f); width of the 90%% interval per row at most %.1f points (median %.1f)"
            % (m[0.10].min(), m[0.10].max(), np.median(m[0.10]), wid[0.10].max(), np.median(wid[0.10])))
        say("   C CoV 0.05, stored frontier: margin %.1f-%.1f (median %.1f); check, same samples weighted to CoV 0.05: %.1f-%.1f (median %.1f), difference per row %+.2f to %+.2f points (median %+.2f; interval width at most %.1f)"
            % (base.min(), base.max(), np.median(base), m[0.05].min(), m[0.05].max(), np.median(m[0.05]), (m[0.05] - base).min(),
               (m[0.05] - base).max(), np.median(m[0.05] - base), wid[0.05].max()))
        say("   change from CoV 0.05 to 0.10 per row %+.1f to %+.1f points (median %+.1f)" % (d.min(), d.max(), np.median(d)))
        say("   by row, Kd/1e5: margin 0.05 -> 0.10 (width of the interval): " + "; ".join("%.2f: %.1f -> %.1f (%.1f)" % x for x in zip(kd, base, m[0.10], wid[0.10])))
        out.update({"KDF_" + t: S["KDF_" + t], "margin_" + t: m[0.10], "base_" + t: base, "check005_" + t: m[0.05], "width_" + t: wid[0.10]})
    np.savez(results.path(tmp, "vehicle_covC010"), **out)
    with open(results.path(tmp, "vehicle_covC010")[:-4] + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    results.check_model()
    if len(sys.argv) > 2 and sys.argv[2] == "run":
        run(sys.argv[1], *[int(x) for x in sys.argv[3:]])
    evaluate(sys.argv[1])
