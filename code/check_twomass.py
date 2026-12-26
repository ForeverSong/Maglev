"""FE check of the classifier for a vehicle with secondary suspension (two_mass.py), nominal parameters.

Usage (from the code folder):   python check_twomass.py <results dir> [n_processes]     (about 3 min with 22 processes)

The ring model of fe_floquet.py carries the levitation frame; the displacement and velocity of the cabin are two additional states.  For
every configuration and row ln rho is evaluated at 0.96 and 1.04 times the classifier boundary, which gives the FE boundary by linear
interpolation, and at the geometric mean of the two ends of the stable interval, where rho must be below 1.  Output: check_twomass.txt.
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

ROWS = {0.3: (1.0e5, 1.8e5, 2.4e5), 0.8: (1.4e5, 2.6e5, 4.2e5, 5.5e5), 1.25: (1.6e5, 2.5e5, 3.5e5)}
ANCHOR = {0.3: 2.0e5, 0.8: 2.4e5, 1.25: 2.2e5}
FACT = (0.96, 1.04)


def spectral_radius(model, shift, dyn, Kp, Kd, steps):
    """Largest Floquet multiplier of the FE ring with the frame as moving mass and the cabin as states n (z2) and n + 1 (dz2/dt)."""
    n, M = model.nx, model.p.M
    m2, r, dt = M - dyn.m1, M / dyn.m1, model.p.L / model.V / steps
    eye = np.eye(n + 2)
    S = eye.copy()
    S[:n, :n] = shift
    z1, v1, z2, v2 = n - 3, n - 2, n, n + 1
    Phi = eye.copy()
    for j in range(steps):
        A = np.zeros((n + 2, n + 2))
        A[:n, :n] = model.state_matrix((j + 0.5) * dt, Kp, Kd)
        A[v1, :n] *= r                                            # -dF / m1 instead of -dF / M
        for col, k in ((z1, dyn.k2), (v1, dyn.c2)):
            A[v1, col] -= k / dyn.m1
            A[v2, col] += k / m2
        for col, k in ((z2, dyn.k2), (v2, dyn.c2)):
            A[v1, col] += k / dyn.m1
            A[v2, col] -= k / m2
        A[z2, v2] = 1.0
        Phi = np.linalg.solve(eye - 0.5 * dt * A, (eye + 0.5 * dt * A) @ Phi)
    return float(np.max(np.abs(np.linalg.eigvals(S @ Phi))))


def table(v):
    import two_mass as tm
    from karel_hill import KarelParameters
    p = KarelParameters()
    return tm.table(p, v * p.Vc)


def rho(a):
    v, c, kd, kp = a
    import fe_floquet as ff
    import two_mass as tm
    m, S, _ = ff.make_model(speed_ratio=v, elements_per_span=4, sponge=40.0, sponge_start=0.5)
    return spectral_radius(m, S, tm.Dyn(tm.CONFIGS[c], m.p.M), kp, kd, 640 if v > 0.5 else 960)


def main(tmp, nproc=22):
    import two_mass as tm
    from karel_hill import KarelParameters
    p, t0, cases, L = KarelParameters(), time.time(), [], []
    with Pool(nproc) as pool:
        for v, (tab, masks) in zip(ROWS, pool.map(table, ROWS, chunksize=1)):
            for c, cfg in enumerate(tm.CONFIGS):
                lo, hi, fr, _ = tm.windows(p, tm.select(tab, masks[c]), np.array(ROWS[v]), ANCHOR[v], tm.Dyn(cfg, p.M))
                cases += [(v, c, kd, a, b, f) for kd, a, b, f in zip(ROWS[v], lo, hi, fr)]
        jobs = [(v, c, kd, x) for v, c, kd, a, b, _ in cases for x in (FACT[0] * b, FACT[1] * b, np.sqrt(a * b))]
        r = np.array(pool.map(rho, jobs, chunksize=1)).reshape(-1, 3)
    y = np.log(r[:, :2])
    k = FACT[0] - y[:, 0] * (FACT[1] - FACT[0]) / (y[:, 1] - y[:, 0])
    ok = (y[:, 0] < 0) & (y[:, 1] > 0)
    for (v, c, kd, a, b, f), q, s, z in zip(cases, k, ok, r):
        L.append("V/Vc %.2f, configuration %d, Kd %.1fe5: stable %.3e-%.3e, Omega*/omega1 %.2f, FE boundary %s, rho at the geometric mean %.4f"
                 % (v, c, kd / 1e5, a, b, f, "%+.2f %%" % (100 * (q - 1)) if s else "not between 0.96 and 1.04 (rho %.4f, %.4f)" % tuple(z[:2]), z[2]))
    d = 100 * (k[ok] - 1)
    L.append("%d rows: FE against classifier %+.2f to %+.2f %% (median %+.2f), not bracketed %d; largest rho inside %.4f"
             % (len(k), d.min(), d.max(), np.median(d), (~ok).sum(), r[:, 2].max()))
    with open(os.path.join(tmp, "check_twomass.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 22)
