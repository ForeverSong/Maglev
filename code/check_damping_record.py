"""Record of the damping ratio omega_0 * zeta / 2 against a record of zeta itself with the same error (Section 6.6, Supplement S12).

Usage (from the code folder):   python check_damping_record.py <results dir> [n_processes]                          (about 1.5 min, 8 processes)

The damping ratio of the first mode contains the frequency, so that its record also informs on the support stiffness and the mass.  Same
emulator, lines and error variates as measurement_update.py; medians of the beta = 3 margin of the median line over the rows.
Output: check_damping_record.txt
"""
import os
import sys

import numpy as np
from multiprocessing import Pool
from scipy.stats import norm, qmc

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import measurement_update as mu  # noqa: E402

SC = {"damping ratio, error 0.20": mu.scen(x=0.20), "zeta, error 0.20": mu.scen(z=0.20), "damping ratio, error 0.03": mu.scen(x=0.03), "zeta, error 0.03": mu.scen(z=0.03)}


def run(tmp, case, pool):
    _, _, P, _, tasks, _ = mu.vm.load(tmp, case)
    k, emu = P["kdet"], []
    for z, Y, w, m, sd, _ in tasks:
        fits = [mu.vm.fit(z, Y, w, m, sd, d) for d in (2, 3)]
        d = int(np.argmin([f[2] for f in fits]))
        emu.append((fits[d][0], fits[d][1], d + 2, m, sd, w / w.sum(), Y.min() - 1.0, Y.max() + 0.2))
    q = np.clip(qmc.Sobol(6, seed=7).random(mu.N_PRIOR), 1e-9, 1 - 1e-9)
    xi, ru = norm.ppf(q[:, :5])[:mu.N_POST], q[:mu.N_POST, 5]
    ft = mu.factors(norm.ppf(qmc.LatinHypercube(d=5, seed=11).random(mu.N_LINE)))
    eps, ot = norm.ppf(qmc.LatinHypercube(d=5, seed=12).random(mu.N_LINE)), mu.observables(ft)
    eps[:, 4] = eps[:, 2]                                                          # the two records share their error variates
    L = []
    for name, e in SC.items():
        e = np.array(e)
        rec = ot + eps * np.where(np.isfinite(e), e, 0)
        F = np.concatenate([r[0] for r in pool.map(mu.update_task, [(rec[b], e, emu, xi, ru) for b in np.array_split(np.arange(mu.N_LINE), 10)], chunksize=1)], axis=1)
        L.append("%s record of %-26s median margin %.1f %%" % (case, name + ":", 100 * np.median(1 - np.median(F, axis=1) / k)))
    return L


if __name__ == "__main__":
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as p:
        lines = [x for c in ("v030", "v080", "v125") for x in run(sys.argv[1], c, p)]
    open(os.path.join(sys.argv[1], "check_damping_record.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
