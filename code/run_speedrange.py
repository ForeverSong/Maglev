"""Double loops over the speeds passed during acceleration, V/Vc = 0.10-0.80 (PD voltage control, single mass).

Usage (from the code folder):   python run_speedrange.py <results dir> [n_processes] [n_guideways per loop, for a trial]
About 30 min with 22 processes.

Every guideway sample keeps its properties over the whole speed range.  The guideway samples, the design points and the held-out points are
those of run_lowgain.py: 200 guideway samples from the assumed distribution and the first 200 of the widened one (tag tailIS).  Compliance
tables from gamma_fast.py.  Stored per speed, point and row (first point: nominal vehicle): lo, hi, fr and n0 as in run_lowgain.py.
Output: <results>/speedrange_<TAG>[_tailIS]/g_XXXX.npz; a run can be interrupted and resumed.  Evaluate with analyse_speedrange.py.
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
from run_lowgain import LOOPS, N_FIT, N_CHECK, low_priority  # noqa: E402

SPEEDS = np.round(np.arange(0.10, 0.801, 0.05), 2)
ROWS = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0]) * 1e5
ANCHOR = 2.0e5


def harmonics(v):
    """Largest harmonic N: more are needed at low speeds, where the critical frequency is a larger multiple of omega1."""
    return 8 if v < 0.19 else 5


def points(g):
    import surrogate as sg
    return np.vstack([np.zeros((1, 4)), sg.design(N_FIT, umax=4.0, seed=1000 + g), sg.design(N_CHECK, umax=3.0, seed=5000 + g)])


def one(a):
    path, g, ug, spec = a
    if os.path.exists(path):
        return 0.0
    import conditional_tail as ct
    import gamma_fast as gf
    import reliability as rl
    from karel_hill import KarelParameters
    from run_double_loop import guideway_rvs
    t0 = time.time()
    p0 = KarelParameters()
    fac = {rv.name: float(rv.x_factor(u)) for rv, u in zip(guideway_rvs(spec), ug)}
    pg = replace(p0, **{k: getattr(p0, k) * f for k, f in fac.items() if k != "V"})
    U = points(g)
    P = [rl.vehicle_params(u, p0=pg) for u in U]
    out = {k: np.empty((len(SPEEDS), len(U), len(ROWS))) for k in ("lo", "hi", "fr", "n0")}
    for i, v in enumerate(SPEEDS):
        tab = gf.build(pg, v * p0.Vc * fac["V"], N=harmonics(v))
        for j, pp in enumerate(P):
            for k, x in zip(("lo", "hi", "fr", "n0"), ct.evaluate(pp, tab, ROWS, ANCHOR, full=True)):
                out[k][i, j] = x
    tmpf = path[:-4] + ".part.npz"
    np.savez(tmpf, g=g, factors=np.array([fac[rv.name] for rv in rl.GUIDEWAY]), cov_spec=spec, speeds=SPEEDS, rows=ROWS, U=U, n_fit=N_FIT, **out,
             m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(), seconds=time.time() - t0)
    os.replace(tmpf, path)
    return time.time() - t0


def run(tmp, name, func, nproc, trial=0):
    """Both loops of guideway samples with one task per sample; also used by run_tube.py."""
    import results
    results.check_model()
    jobs = []
    for tag, seed, ng, use, spec in LOOPS:
        d = os.path.join(tmp, "_".join(x for x in (name, results.TAG, tag) if x))
        os.makedirs(d, exist_ok=True)
        Ug = np.random.default_rng(seed).standard_normal((ng, 5))
        jobs += [(os.path.join(d, "g_%04d.npz" % g), g, Ug[g], spec) for g in range(trial or use)]
    t0, sec = time.time(), []
    with Pool(nproc, initializer=low_priority) as pool:
        for k, s in enumerate(pool.imap_unordered(func, jobs)):
            sec.append(s)
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print("%s: %d of %d, %.0f s elapsed, %.1f s per guideway sample" % (name, k + 1, len(jobs), time.time() - t0, np.mean(sec)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    run(sys.argv[1], "speedrange", one, int(sys.argv[2]) if len(sys.argv) > 2 else 22, int(sys.argv[3]) if len(sys.argv) > 3 else 0)
