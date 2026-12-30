"""Nominal stable interval over the speeds passed during acceleration, with FE Floquet multipliers for the gains of the example in Supplement S6.

Usage (from the code folder):   python speed_range_nominal.py <results dir> [n_processes]          (about 3 min with 16 processes)

For every speed ratio the upper end of the first stable interval in Kp above the divergence boundary is computed on the rows ROWS with
the full count of unstable exponents (two_mass.windows without suspension), and the gain pairs DESIGN are checked with the FE Floquet
multiplier (fe_floquet.py): the optimum of the pooled beta = 3 frontier at 0.8 Vc, the pooled frontier at the deterministic optimum, and a
pair at small gains.  Speeds start at 0.15 Vc: below, more harmonics than the N = 5 used here are needed.
Output: speed_range_nominal.txt (nominal parameters, no result tag).
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

SPEEDS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)
ROWS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.3, 5.0]) * 1e5
ANCHOR = 2.0e5
DESIGN = ((4.0e5, 4.3e7), (4.3e5, 3.6e7), (2.0e5, 6.0e6))


def interval(v):
    import two_mass as tm
    from karel_hill import KarelParameters
    p = KarelParameters()
    return tm.windows(p, tm.table(p, v * p.Vc)[0], np.append(ROWS, [d[0] for d in DESIGN]), ANCHOR, None)


def multiplier(a):
    v, kd, kp = a
    import fe_floquet as ff
    m, S, _ = ff.make_model(speed_ratio=v, elements_per_span=4, sponge=40.0, sponge_start=0.5)
    steps = int(round(960 * max(1.0, 0.3 / v)))
    dt, eye = m.p.L / m.V / steps, np.eye(m.nx)
    Phi = eye.copy()
    for j in range(steps):
        A = m.state_matrix((j + 0.5) * dt, kp, kd)
        Phi = np.linalg.solve(eye - 0.5 * dt * A, (eye + 0.5 * dt * A) @ Phi)
    return float(np.max(np.abs(np.linalg.eigvals(S @ Phi))))


def main(tmp, nproc=16):
    t0, n = time.time(), len(ROWS)
    with Pool(nproc) as pool:
        w = pool.map(interval, SPEEDS, chunksize=1)
        rho = np.array(pool.map(multiplier, [(v, *d) for v in SPEEDS for d in DESIGN], chunksize=1)).reshape(len(SPEEDS), -1)
    hi = np.array([x[1] for x in w])
    L = ["upper end of the nominal stable interval in 1e7 V/m (inf: none); rows Kd/1e5: " + " ".join("%.1f" % (x / 1e5) for x in ROWS)]
    L += ["V/Vc %.2f: %s" % (v, " ".join("%.3f" % (h / 1e7) for h in x[:n])) for v, x in zip(SPEEDS, hi)]
    s = [i for i, v in enumerate(SPEEDS) if v <= 0.8]
    L.append("smallest value over 0.15-0.80: " + "; ".join("Kd %.1fe5: %.3f at V/Vc %.2f (at 0.80: %.3f)" % (ROWS[j] / 1e5, hi[s, j].min() / 1e7, SPEEDS[s[int(hi[s, j].argmin())]], hi[SPEEDS.index(0.8), j] / 1e7)
                                                                       for j in range(n)))
    agree = 0
    for d, (kd, kp) in enumerate(DESIGN):
        stable = hi[:, n + d] > kp
        agree += (stable == (rho[:, d] < 1)).sum()
        L.append("Kd %.1e, Kp %.1e: unstable at V/Vc %s; FE multipliers %s" % (kd, kp, " ".join("%.2f" % v for v, q in zip(SPEEDS, stable) if not q) or "none",
                                                                                " ".join("%.2f:%.3f" % (v, r) for v, r in zip(SPEEDS, rho[:, d]))))
    L.append("classifier and FE agree on the stability of %d of %d pairs of speed and gains; largest multiplier %.2f" % (agree, rho.size, rho.max()))
    with open(os.path.join(tmp, "speed_range_nominal.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
