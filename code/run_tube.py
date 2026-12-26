"""Double loops for the equivalent beam of a steel Hyperloop tube (gamma_fast.tube) at 1000 km/h.

Usage (from the code folder):   python run_tube.py <results dir> [n_processes] [n_guideways per loop, for a trial]          about 15 min with 22 processes

Configurations (CONFIGS): the single mass with ideal PD voltage control of the paper; secondary suspension (two_mass.CONFIGS[1]) with an
amplifier lag of 0.2 ms; the same vehicle with a current command and an inner loop of 1 ms.  The coefficients of variation, the guideway
samples (as factors on the tube parameters), the design points and the held-out points are those of run_lowgain.py.
Stored per configuration c, point and row (first point: nominal vehicle): lo_c, hi_c, fr_c, n0_c as in run_actuator.py.
With RESS_TUBE=vacuum in the environment the pre-stress due to the vacuum is included (gamma_fast.tube) and tube becomes tubevac in all file names.
Output: <results>/tube_<TAG>[_tailIS]/g_XXXX.npz; a run can be interrupted and resumed.  Evaluate with analyse_tube.py.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from dataclasses import replace  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
from run_actuator import K0  # noqa: E402
from run_lowgain import N_FIT  # noqa: E402
from run_speedrange import points, run  # noqa: E402

NAME = "tubevac" if os.environ.get("RESS_TUBE", "") == "vacuum" else "tube"
SPEED = 1000.0 / 3.6                                                                         # m/s
CONFIGS = ((-1, "lag", 0.0), (1, "lag", 0.2e-3), (1, "current", 1.0e-3))                     # index in two_mass.CONFIGS (-1: single mass), actuator, time constant
ROWS = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]) * 1e4                        # V s/m
ROWS_CURRENT = np.array([5, 7, 10, 15, 20, 30]) * 1e-3 * K0                                  # A s/m
GRID = dict(step=3.0e-4, scale=3.0)                                                          # frequency grid of gamma_fast for the weakly damped tube


def table(p, V):
    import gamma_fast as gf
    import two_mass as tm
    fr, _ = tm.fractions(V, p.L, (tm.CONFIGS[1],))
    return gf.build(p, V, frac=fr, **GRID)


def setting(c, M0):
    """Rows, anchor row and arguments of two_mass.windows for configuration c."""
    import two_mass as tm
    i, kind, tau = CONFIGS[c]
    dyn = tm.Dyn(tm.CONFIGS[i], M0) if i >= 0 else None
    return ((ROWS_CURRENT, 20e-3 * K0) if kind == "current" else (ROWS, 2.0e4)) + (dyn, tau, kind)


def one(a):
    path, g, ug, spec = a
    if os.path.exists(path):
        return 0.0
    import gamma_fast as gf
    import reliability as rl
    import two_mass as tm
    from run_double_loop import guideway_rvs
    t0 = time.time()
    p0 = gf.tube()
    fac = {rv.name: float(rv.x_factor(u)) for rv, u in zip(guideway_rvs(spec), ug)}
    pg = replace(p0, **{k: getattr(p0, k) * f for k, f in fac.items() if k != "V"})
    U = points(g)
    P = [rl.vehicle_params(u, p0=pg) for u in U]
    tab, out = table(pg, SPEED * fac["V"]), {}
    for c in range(len(CONFIGS)):
        s = setting(c, p0.M)
        r = [tm.windows(pp, tab, *s) for pp in P]
        out.update({"%s_%d" % (k, c): np.array([x[i] for x in r]) for i, k in enumerate(("lo", "hi", "fr", "n0"))})      # (point, row)
    tmpf = path[:-4] + ".part.npz"
    np.savez(tmpf, g=g, factors=np.array([fac[rv.name] for rv in rl.GUIDEWAY]), cov_spec=spec, speed=SPEED, rows=ROWS, rows_current=ROWS_CURRENT, U=U,
             n_fit=N_FIT, **out, m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(), seconds=time.time() - t0)
    os.replace(tmpf, path)
    return time.time() - t0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    run(sys.argv[1], NAME, one, int(sys.argv[2]) if len(sys.argv) > 2 else 22, int(sys.argv[3]) if len(sys.argv) > 3 else 0)
