"""Double loops with a lagging actuator (actuator.py): PD voltage control with an amplifier lag, on rows at large derivative gains, and
PD current command with a lagging inner loop.

Usage (from the code folder):   python run_actuator.py <results dir> <v030|v080|v125> [n_processes] [n_guideways per loop, for a trial]
e.g.  python run_actuator.py ../results v080 14

The guideway samples, the design points and the held-out points are those of run_lowgain.py and of the double loops of the paper: 200
guideway samples from the assumed distribution and the first 200 of the widened one (tag tailIS).  Rows: a subset of those with an
accurate vehicle-level surrogate in the pooled analysis (pooled_tail_mis.py) for the voltage control, and Kd = 5-50 ms times I0/gap
(nominal) for the current command.  Stored per configuration c (CONFIGS), point and row (first point: nominal vehicle): lo, hi, fr and
n0 as in run_lowgain.py, n0 being the row reference from a second count along the column at 1.05 times the static limit,
R sqrt(Mg/C) or sqrt(Mg/C).  The compliance tables are kept in single precision (actuator_tables_<TAG>_<case>, about 0.2 MB each).
Output: <results>/actuator_<TAG>_<case>[_tailIS]/g_XXXX.npz; a run can be interrupted and resumed.  Evaluate with analyse_actuator.py.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
from run_lowgain import LOOPS, N_FIT, N_CHECK, REF, low_priority  # noqa: E402

CONFIGS = (("lag", 0.2e-3), ("lag", 0.5e-3), ("current", 1.0e-3), ("current", 2.0e-3))        # kind of actuator.py, time constant (s)
K0 = 1225.0                                                                                  # nominal I0/gap, A/m
ROWS_CURRENT = np.array([5, 7, 10, 15, 20, 35, 50]) * 1e-3 * K0                              # A s/m
# case -> speed ratio, Kd of the anchor row (count N_0 = 1), rows of the voltage control
CASES = {"v030": (0.3, 2.0e5, np.array([2.0, 2.1, 2.2, 2.3, 2.4, 2.5]) * 1e5),
         "v080": (0.8, 2.4e5, np.array([1.0, 1.2, 1.4, 2.4, 2.8, 3.2, 3.6, 3.9, 4.8, 5.2, 5.6, 6.0]) * 1e5),
         "v125": (1.25, 2.2e5, np.array([1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.8, 3.1]) * 1e5)}


def windows(pp, tab, rows, anchor, tau, kind="lag"):
    """First stable interval in Kp, frequency of its upper end and row reference for every row."""
    import actuator as ac
    ref = REF * (1.0 if kind == "current" else pp.R) * np.sqrt(pp.M * pp.g / pp.C)
    cr = ac.rows(tab, pp, np.append(rows, anchor), tau, kind)
    at = [1 + sum(c[1] * c[2] for c in x if c[0] < ref) for x in cr]                       # counts at the reference gain with N_0 = 1
    col = ac.column(tab, pp, ref, tau, kind)

    def cum(kd):
        return sum(c[1] * c[2] for c in col if c[0] < kd)

    n0 = np.array([1 + at[-1] + cum(kd) - cum(anchor) - at[j] for j, kd in enumerate(rows)])
    w = np.array([ac.window(x, None, n) for x, n in zip(cr[:-1], n0)])
    return w[:, 0], w[:, 1], w[:, 2], n0


def one(a):
    path, g, ug, spec, case = a
    if os.path.exists(path):
        return 0.0
    import build_gamma_table as bg
    import reliability as rl
    import surrogate as sg
    from karel_hill import KarelParameters
    from run_double_loop import guideway_rvs
    t0 = time.time()
    speed, anchor, rows = CASES[case]
    p0 = KarelParameters()
    fac = {rv.name: float(rv.x_factor(u)) for rv, u in zip(guideway_rvs(spec), ug)}
    pg = replace(p0, **{k: getattr(p0, k) * f for k, f in fac.items() if k != "V"})
    tab = bg.build(pg, speed * p0.Vc * fac["V"], n_interior=60, nfreq=12001)
    U = np.vstack([np.zeros((1, 4)), sg.design(N_FIT, umax=4.0, seed=1000 + g), sg.design(N_CHECK, umax=3.0, seed=5000 + g)])
    P = [rl.vehicle_params(u, p0=pg) for u in U]
    out = {}
    for c, (kind, tau) in enumerate(CONFIGS):
        rw, an = (ROWS_CURRENT, 20e-3 * K0) if kind == "current" else (rows, anchor)
        r = [windows(pp, tab, rw, an, tau, kind) for pp in P]
        out.update({"%s_%d" % (k, c): np.array([x[i] for x in r]) for i, k in enumerate(("lo", "hi", "fr", "n0"))})      # (point, row)
    td = os.path.join(os.path.dirname(os.path.dirname(path)), "actuator_tables_" + os.path.basename(os.path.dirname(path))[len("actuator_"):])
    np.savez_compressed(os.path.join(td, os.path.basename(path)), **{k: v.astype(np.complex64) if k in ("H", "cp") else v for k, v in tab.items()})
    np.savez(path, g=g, factors=np.array([fac[rv.name] for rv in rl.GUIDEWAY]), cov_spec=spec, speed=speed, rows=rows, rows_current=ROWS_CURRENT, U=U,
             n_fit=N_FIT, **out, m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(), seconds=time.time() - t0)
    return time.time() - t0


def main(tmp, case, nproc=14, trial=0):
    import results
    results.check_model()
    jobs = []
    for tag, seed, ng, use, spec in LOOPS:
        d = os.path.join(tmp, "_".join(x for x in ("actuator", results.TAG, case, tag) if x))
        os.makedirs(d, exist_ok=True)
        os.makedirs(os.path.join(tmp, "actuator_tables_" + os.path.basename(d)[len("actuator_"):]), exist_ok=True)
        Ug = np.random.default_rng(seed).standard_normal((ng, 5))
        jobs += [(os.path.join(d, "g_%04d.npz" % g), g, Ug[g], spec, case) for g in range(trial or use)]
    t0, sec = time.time(), []
    with Pool(nproc, initializer=low_priority) as pool:
        for k, s in enumerate(pool.imap_unordered(one, jobs)):
            sec.append(s)
            if (k + 1) % 100 == 0 or k + 1 == len(jobs):
                print("%s: %d of %d, %.0f s, %.1f s per guideway sample" % (case, k + 1, len(jobs), time.time() - t0, np.mean(sec)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[2] not in CASES:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 14, int(sys.argv[4]) if len(sys.argv) > 4 else 0)
