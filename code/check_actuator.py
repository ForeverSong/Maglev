"""FE check of the classifier with a lagging actuator (actuator.py), nominal parameters.

Usage (from the code folder):   python check_actuator.py <results dir> [n_processes] [lag|current]     (about 6 min with 20 processes)

The ring model of fe_floquet.py is extended by the control voltage u as a state, tau du/dt = -u + Kp D + Kd dD/dt, and the current
equation receives f4 u instead of the control terms.  For the PD current command (mode current) the current equation of the ring model
becomes tau dI/dt = Kp D + Kd dD/dt - I, and no state is added.  On every row the FE boundary is found by interpolating ln rho = 0 between gains
of 0.94-1.06 times the classifier boundary; rho is also evaluated at the geometric mean of the two ends of the stable interval, which
confirms that the interval counted as stable is stable.  Output: check_actuator.txt, check_actuator_current.txt.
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

ROWS = {0.3: (0.5e4, 1.0e4, 1.0e5, 2.4e5), 0.8: (0.5e4, 1.0e4, 2.4e5, 3.2e5, 4.3e5, 5.3e5), 1.25: (0.5e4, 1.0e4, 2.2e5, 3.0e5)}
TAUS = (0.2e-3, 0.5e-3)
FACT = np.array([0.94, 0.98, 1.0, 1.02, 1.06])


def spectral_radius_current(model, shift, Kp, Kd, tau, steps):
    """Largest Floquet multiplier with the PD current command and a loop lag tau."""
    n, dt = model.nx, model.p.L / model.V / steps
    eye = np.eye(n)
    Phi = eye.copy()
    for j in range(steps):
        t = (j + 0.5) * dt
        A = model.state_matrix(t, 0.0, 0.0)
        A[n - 1, :] = (model.state_matrix(t, Kp, Kd)[n - 1] - A[n - 1]) / model.f4 / tau      # (Kp D + Kd dD/dt) / tau
        A[n - 1, n - 1] = -1.0 / tau
        Phi = np.linalg.solve(eye - 0.5 * dt * A, (eye + 0.5 * dt * A) @ Phi)
    return float(np.max(np.abs(np.linalg.eigvals(shift @ Phi))))


def spectral_radius(model, shift, Kp, Kd, tau, steps):
    """Largest Floquet multiplier of the FE ring with the control voltage as additional (last) state."""
    n, p = model.nx, model.p
    dt = p.L / model.V / steps
    eye = np.eye(n + 1)
    S = np.eye(n + 1)
    S[:n, :n] = shift
    Phi = eye.copy()
    for j in range(steps):
        t = (j + 0.5) * dt
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = model.state_matrix(t, 0.0, 0.0)
        c = model.state_matrix(t, Kp, Kd)[n - 1] - A[n - 1, :n]                       # f4 (Kp D + Kd dD/dt)
        A[n, :n] = c / tau
        A[n, n] = -1.0 / tau
        A[n - 1, n] = 1.0                                                             # the state is f4 u
        Phi = np.linalg.solve(eye - 0.5 * dt * A, (eye + 0.5 * dt * A) @ Phi)
    return float(np.max(np.abs(np.linalg.eigvals(S @ Phi))))


def one(a):
    v, kd, tau, lo, hi, steps, kind = a
    rho = spectral_radius_current if kind == "current" else spectral_radius
    import fe_floquet as ff
    m, S, _ = ff.make_model(speed_ratio=v, elements_per_span=4, sponge=40.0, sponge_start=0.5)
    y = np.array([np.log(rho(m, S, f * hi, kd, tau, steps)) for f in FACT])
    i = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    k = FACT[i[0]] - y[i[0]] * (FACT[i[0] + 1] - FACT[i[0]]) / (y[i[0] + 1] - y[i[0]]) if len(i) else np.nan
    return k, rho(m, S, np.sqrt(lo * hi), kd, tau, steps)


def main(tmp, nproc=18, kind="lag"):
    import actuator as ac
    import build_gamma_table as bg
    from karel_hill import KarelParameters
    p, t0, jobs, L = KarelParameters(), time.time(), [], []
    k0 = np.sqrt(p.M * p.g / p.C)                                                     # I0/gap
    cases = {v: r for v, r in ROWS.items()} if kind == "lag" else {v: tuple(x * 1e-3 * k0 for x in (5, 10, 20, 50)) for v in ROWS}
    taus = TAUS if kind == "lag" else (1.0e-3, 2.0e-3)
    with Pool(nproc) as pool:
        tabs = pool.starmap(bg.build, [(p, v * p.Vc, 60, 12001) for v in ROWS])
        for v, tab in zip(ROWS, tabs):
            for tau in taus:
                for kd, cr in zip(cases[v], ac.rows(tab, p, cases[v], tau, kind)):
                    lo, hi, fr = ac.window(cr)
                    if np.isfinite(hi) and hi > 1.02 * lo:
                        jobs.append((v, kd, tau, lo, hi, 640 if v > 0.5 else 960, kind))
                    else:
                        L.append("V/Vc %.2f, tau %.1f ms, Kd %.2e: no stable interval in the classifier" % (v, 1e3 * tau, kd))
        res = pool.map(one, jobs, chunksize=1)
    for (v, kd, tau, lo, hi, _, _), (k, r) in zip(jobs, res):
        L.append("V/Vc %.2f, tau %.1f ms, Kd %.2e: stable %.3e-%.3e, FE boundary %+.2f %%, rho at the geometric mean %.4f" % (v, 1e3 * tau, kd, lo, hi, 100 * (k - 1), r))
    d = np.array([100 * (r[0] - 1) for r in res])
    L.append("%d rows: FE against classifier %+.2f to %+.2f %%, not bracketed %d; largest rho inside %.4f" % (len(d), np.nanmin(d), np.nanmax(d), np.isnan(d).sum(), max(r[1] for r in res)))
    with open(os.path.join(tmp, "check_actuator%s.txt" % ("" if kind == "lag" else "_" + kind)), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 18, sys.argv[3] if len(sys.argv) > 3 else "lag")
