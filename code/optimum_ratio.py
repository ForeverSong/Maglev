"""Failure probability at the pooled beta = 3 optimum and at the deterministic optimum, same proportional gain, V/Vc = 0.8.

Usage:  python optimum_ratio.py <results dir>        a few seconds, no classifier runs
The two rows (Kd = 4.0 and 4.3e5 V s/m) come from the direct double loops combined as in pooled_direct_mis.py; the bootstrap
resamples the guideway samples of each loop, the same resample for both rows, so that the ratio is a paired estimate.
Two ways to choose the gain: at the pooled beta = 3 optimum of the full sample (fixed), and at that of each resample.
Output: optimum_ratio[_TAG].txt
"""
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import analyse_double_loop_direct as ad
import pooled_direct_mis as pdm
import pooled_tail_mis as pm
import results


def main(tmp, n_boot=2000):
    subs, _ = pdm.CASES["v080"]
    D = [pdm.read(tmp, s) for s in subs]
    Kp, rows = D[0]["Kp"], (4.0e5, 4.3e5)
    P = np.concatenate([d["p"][:, [int(np.argmin(np.abs(d["rows"] - r))) for r in rows]] for d in D])     # (guideway, row, Kp)
    fac = np.vstack([d["fac"] for d in D])
    which = np.concatenate([np.full(len(d["fac"]), k) for k, d in enumerate(D)])
    w = pm.weights(fac, [("baseline", {}), ("tailIS", pdm.WIDE)], which)

    def pf_at(idx, k=None):
        pf = np.tensordot(w[idx], P[idx], axes=(0, 0)) / w[idx].sum()
        k = ad.frontiers(pf, 1.0, Kp, (3.0,))[0, 0] if k is None else k
        return k, np.array([np.exp(np.interp(k, Kp, np.log(np.maximum(q, 1e-9)))) for q in pf])

    k0, p0 = pf_at(np.arange(len(w)))
    rng = np.random.default_rng(7)
    fixed, moving = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(np.where(which == k)[0], np.sum(which == k)) for k in range(len(D))])
        fixed.append(np.divide(*pf_at(idx, k0)[1][::-1]))
        moving.append(np.divide(*pf_at(idx)[1][::-1]))
    q = lambda a: tuple(np.quantile(a, [0.05, 0.95]))                                                    # noqa: E731
    line = ("Kp %.3fe7: Pf %.2e at Kd 4.0e5 and %.2e at Kd 4.3e5, ratio %.1f; 90 %% interval %.1f-%.1f (gain fixed), %.1f-%.1f (gain of each resample)"
            % ((k0 / 1e7, p0[0], p0[1], p0[1] / p0[0]) + q(fixed) + q(moving)))
    print(line)
    with open(results.path(tmp, "optimum_ratio").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write(line + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
