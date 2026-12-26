"""Accuracy of the surrogate-based reliability frontiers in the tail (V/Vc = 0.8, vehicle-level variables).

Usage:  python tail_check.py <results dir> [n_direct] [n_processes] [n_tail] [n_tail_max]
        (n_direct = 0 repeats only check 2 and keeps the direct results of an earlier run)

Two checks on three Kd rows (rising branch, upper part of the rising branch, returning upper branch):

1. Direct Monte Carlo.  n_direct samples of the vehicle-level variables are classified with the Hill
   classifier itself (no surrogate); the empirical quantiles of Kp* at Phi(-2) and Phi(-3) are compared
   with the surrogate frontiers, with distribution-free 95 % intervals from the order statistics.
2. Tail points.  Of the 4e6 surrogate samples used for the frontiers, the n_tail samples with the lowest
   predicted Kp* on each row are re-evaluated with the classifier; the number is doubled until the corrected
   quantiles lie below every sample that was not re-evaluated, by more than the largest surrogate error found.  This gives the surrogate error where
   it matters and corrected quantiles at Phi(-3) and Phi(-4) (the true values replace the predictions
   for all samples that can fall below the quantile).

Output: <results>/tail_check_v080.npz and a printed summary.
"""
import sys, os, time
import numpy as np
from scipy.stats import norm, binom
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
sys.path.insert(0, os.path.join(here, "legacy"))

ROWS = np.array([2.5e5, 3.2e5, 5.5e5])


def work(args):
    import reliability as rl
    table, U, kd = args
    tab = dict(np.load(table))
    out = np.empty((len(U), len(kd)))
    for s, u in enumerate(U):
        out[s], _ = rl.boundary(tab, rl.vehicle_params(u), kd)
    return out


def evaluate(table, U, kd, nproc):
    parts = np.array_split(U, max(nproc * 8, 1))
    with Pool(nproc) as pool:
        res = pool.map(work, [(table, P, kd) for P in parts])
    return np.vstack(res)


def order_ci(n, p, level=0.95):
    """Ranks (0-based) of the order statistics that bracket the p-quantile with the given confidence."""
    lo = int(binom.ppf((1 - level) / 2, n, p))
    hi = int(binom.ppf(1 - (1 - level) / 2, n, p))
    return max(lo - 1, 0), min(hi, n - 1)


def main(tmp, n_direct=100000, nproc=2, n_tail=8000, n_tail_max=128000):
    import reliability as rl
    import frontier_analysis as fa
    table = os.path.join(tmp, "gamma_table_v080.npz")
    fv = np.load(results.path(tmp, "frontier_vehicle_v080"))
    KDF, betas = fv["KDF"], list(fv["betas"])
    jr = np.array([int(np.argmin(abs(KDF - k))) for k in ROWS])
    assert fv["valid"][jr].all()
    coef = fv["coef"][:, jr]
    out = dict(rows=KDF[jr], n_direct=n_direct, n_tail=n_tail)
    t0 = time.time()

    # --- check 2: tail points of the surrogate population ---
    Y, U = fa.sample(coef, rl.VEHICLE, 4_000_000, seed=7, return_u=True)
    sur = {b: np.exp(np.quantile(Y, norm.cdf(-b), axis=0)) for b in (2.0, 3.0, 4.0)}
    for b in (2.0, 3.0, 4.0):
        d = sur[b] / fv["frontier"][betas.index(b), jr] - 1
        print("surrogate frontier re-sampled vs stored, beta=%g: %s" % (b, np.round(d, 5)))
    corr, lower, err_tail, n_used = {3.0: [], 4.0: []}, {3.0: [], 4.0: []}, [], []
    for c in range(len(jr)):
        order = np.argsort(Y[:, c])
        n, true = 0, np.empty(0)
        while True:
            # re-evaluate the next block of lowest-predicted samples (doubling) until the corrected
            # quantiles are provably unaffected by the samples that were not re-evaluated
            m = n_tail if n == 0 else n
            idx = order[n:n + m]
            true = np.concatenate([true, np.log(evaluate(table, U[idx].astype(float), KDF[jr[c]:jr[c] + 1], nproc)[:, 0])])
            n += m
            e = np.exp(Y[order[:n], c] - true) - 1                 # surrogate / classifier - 1
            rest_min = Y[order[n], c]                              # lowest prediction not re-evaluated
            q = {b: np.sort(true)[int(np.floor(norm.cdf(-b) * len(Y)))] for b in (3.0, 4.0)}
            safe = all(q[b] < rest_min - np.log1p(np.abs(e).max()) for b in (3.0, 4.0))
            if safe or n >= n_tail_max:
                break
        err_tail.append(e[:n_tail])
        n_used.append(n)
        for b in (3.0, 4.0):
            corr[b].append(np.exp(q[b]))
            # guaranteed bracket of the true quantile: it cannot lie above the corrected value, nor below the
            # lowest value that a sample not re-evaluated could take given the largest surrogate error found
            lower[b].append(np.exp(min(q[b], rest_min - np.log1p(np.abs(e).max()))))
            print("Kd=%.3g beta=%g: surrogate %.5g, corrected %.5g (%+.2f%%), %d samples re-evaluated%s" % (
                KDF[jr[c]], b, sur[b][c], np.exp(q[b]), 100 * (np.exp(q[b]) / sur[b][c] - 1), n,
                "" if safe else "  [not proven; true value in [%.5g, %.5g]]" % (lower[b][-1], np.exp(q[b]))))
        print("Kd=%.3g: surrogate error at the %d lowest samples: mean %+.3f%%, max |.| %.3f%%  (%.0f s)" % (
            KDF[jr[c]], n, 100 * e.mean(), 100 * np.abs(e).max(), time.time() - t0), flush=True)
    out["n_tail_used"] = np.array(n_used)
    out.update(lower3=np.array(lower[3.0]), lower4=np.array(lower[4.0]))
    out.update(sur2=sur[2.0], sur3=sur[3.0], sur4=sur[4.0], corr3=np.array(corr[3.0]), corr4=np.array(corr[4.0]),
               err_tail=np.array(err_tail))
    del Y, U

    # --- check 1: direct Monte Carlo (n_direct = 0: keep the results of an earlier run) ---
    if n_direct == 0:
        old = dict(np.load(results.path(tmp, "tail_check_v080")))
        out.update({k: v for k, v in old.items() if k.startswith("direct")}, n_direct=old["n_direct"])
        out["seconds"] = time.time() - t0
        np.savez(results.path(tmp, "tail_check_v080"), **out)
        print("tail check updated, direct results kept, %.0f s" % (time.time() - t0))
        return
    rng = np.random.default_rng(424242)
    Ud = rng.standard_normal((n_direct, len(rl.VEHICLE)))
    K = evaluate(table, Ud, KDF[jr], nproc)
    out["direct"] = K.astype(np.float32)
    for b in (2.0, 3.0):
        p = norm.cdf(-b)
        lo, hi = order_ci(n_direct, p)
        S = np.sort(K, axis=0)
        q = S[int(np.floor(p * n_direct))]
        out["direct%d" % b] = q
        out["direct%d_ci" % b] = np.array([S[lo], S[hi]])
        for c in range(len(jr)):
            print("Kd=%.3g beta=%g: direct MC %.5g [%.5g, %.5g], surrogate %.5g (%+.2f%%)" % (
                KDF[jr[c]], b, q[c], S[lo, c], S[hi, c], sur[b][c], 100 * (sur[b][c] / q[c] - 1)))
    out["seconds"] = time.time() - t0
    np.savez(results.path(tmp, "tail_check_v080"), **out)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 100000, int(a[3]) if len(a) > 3 else 2, int(a[4]) if len(a) > 4 else 8000,
         int(a[5]) if len(a) > 5 else 128000)
