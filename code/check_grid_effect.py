"""Effect of the frequency grid of the compliances on the pooled frontiers (reference guideway, single mass, rows shared by both runs).

Usage (from the code folder):   python check_grid_effect.py <results dir>          (seconds)

The double loops of the paper (double_loop_pack*.npz, values of the classifier at the design points) use the uniform grid of 12001 points, those
of run_speedrange.py the grid of gamma_fast.py, which is refined at low frequencies; guideway samples, vehicles and rows are the same.  Printed: the guideway samples whose upper
ends differ by more than 1 % and carry more than 1e-4 of the weight, and the change of the pooled beta = 2 and 3 frontiers.
Last lines: nominal upper ends at 0.10 Vc with N = 12 harmonics (run_speedrange.py uses 8) against those at 0.15 Vc on the rows Kd >= 5e5.
Output: check_grid_effect.txt.
"""
import os
import sys

import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import analyse_lowgain as al  # noqa: E402
import pooled_tail_mis as pm  # noqa: E402
import results  # noqa: E402


def quantile(x, w, p):
    o = np.argsort(x, axis=None)
    c = np.cumsum(np.repeat(w, x.shape[1])[o]) / (x.shape[1] * w.sum())
    return x.ravel()[o][np.searchsorted(c, p, side="right")]


def main(tmp):
    L = []
    for case, v in (("v030", 0.3), ("v080", 0.8)):
        A, B, fac, which = [], [], [], []
        for k, tag in enumerate(("", "tailIS")):
            name = lambda s: os.path.join(tmp, "_".join(x for x in s + (tag,) if x))
            pk = np.load(results.path(tmp, "double_loop_pack", pm.sub_name(case, tag)))
            K, U, F = pk["K_fit"], pk["U_fit"], pk["factors"]
            for g in range(200):
                x = np.load(os.path.join(name(("speedrange", results.TAG)), "g_%04d.npz" % g))
                assert np.allclose(x["U"][1:49], U[g]) and np.allclose(x["factors"], F[g])
                pairs = [(j, m[0]) for j, kd in enumerate(x["rows"]) for m in [np.where(np.isclose(pk["KDF"], kd))[0]] if len(m)]
                i = int(np.argmin(np.abs(x["speeds"] - v)))
                A.append(K[g][:, [q[1] for q in pairs]])
                B.append(x["hi"][i][1:49, [q[0] for q in pairs]])
                fac.append(x["factors"])
                which.append(k)
        rows = x["rows"][[q[0] for q in pairs]]
        A, B, fac, which = np.array(A), np.array(B), np.array(fac), np.array(which)
        w = pm.weights(fac, al.RUNS, which)
        d = np.nanmax(np.abs(A / B - 1), axis=1)                                  # (guideway, row)
        for g in np.where((d.max(axis=1) > 1e-2) & (w / w.sum() > 1e-4))[0]:
            L.append("%s: loop %d, sample %d: factors ks %.2f EI %.2f rhoA %.2f zeta %.2f; weight share %.1e; largest difference per row (%%): %s"
                     % (case, which[g], g % 200, *fac[g][:4], w[g] / w.sum(), " ".join("%.2f" % (100 * z) for z in d[g])))
        for j, kd in enumerate(rows):
            q = [[quantile(np.where(np.isnan(z[:, :, j]), 0.0, z[:, :, j]), w, norm.cdf(-b)) for z in (A, B)] for b in (2.0, 3.0)]
            m = np.average(np.where((d[:, j] > 1e-3), 1.0, 0.0), weights=w)
            L.append("%s: Kd %.2fe5: pooled frontier, uniform against refined grid: beta = 2 %+.3f %%, beta = 3 %+.3f %% | weight of the guideways that differ by more than 0.1 %%: %.1e" % (case, kd / 1e5, *(100 * (a / b - 1) for a, b in q), m))
    import gamma_fast as gf
    import two_mass as tm
    from karel_hill import KarelParameters
    p, R = KarelParameters(), np.array([5.0, 5.5, 6.0, 7.0]) * 1e5
    h = {(v, N): tm.windows(p, gf.build(p, v * p.Vc, N=N), R, 2.0e5, None)[1] for v, N in ((0.10, 12), (0.15, 8), (0.15, 12))}
    for j, kd in enumerate(R):
        L.append("nominal, Kd %.1fe5: upper end at 0.10 Vc (N = 12) %.3e, at 0.15 Vc (N = 8) %.3e, (N = 12) %.3e; ratio 0.10/0.15: %.4f" % (kd / 1e5, h[0.10, 12][j], h[0.15, 8][j], h[0.15, 12][j], h[0.10, 12][j] / h[0.15, 8][j]))
    with open(os.path.join(tmp, "check_grid_effect.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
