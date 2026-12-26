"""Double loops for a vehicle with secondary suspension (two_mass.py), PD voltage control.

Usage (from the code folder):   python run_twomass.py <results dir> <v030|v080|v125> [n_processes] [n_guideways per loop, for a trial]
e.g.  python run_twomass.py ../results v080 22

The guideway samples, the design points and the held-out points are those of run_actuator.py: 200 guideway samples from the assumed
distribution and the first 200 of the widened one (tag tailIS), whose compliance tables were stored by that run
(actuator_tables_<TAG>_<case>).  The tables are interpolated by splines to the additional frequencies around the resonance of the
cabin.  Configurations: those of two_mass.CONFIGS and, as reference on the same rows, the single mass of the paper (last one).
Stored per configuration c, point and row (first point: nominal vehicle): lo, hi, fr and n0 as in run_actuator.py.
Output: <results>/twomass_<TAG>_<case>[_tailIS]/g_XXXX.npz; a run can be interrupted and resumed.  Evaluate with analyse_twomass.py.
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

# case -> speed ratio, Kd of the anchor row (count N_0 = 1), rows
CASES = {"v030": (0.3, 2.0e5, np.array([1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5]) * 1e5),
         "v080": (0.8, 2.4e5, np.array([1.0, 1.2, 1.4, 1.8, 2.2, 2.4, 2.8, 3.2, 3.6, 3.9, 4.3, 4.8, 5.2, 5.6, 6.0]) * 1e5),
         "v125": (1.25, 2.2e5, np.array([1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.8, 3.1, 3.5, 4.0]) * 1e5)}


def refine(st, V, L):
    """Stored table (63 frequencies) interpolated to the refined grid, and the masks of the configurations; last mask: stored grid."""
    from scipy.interpolate import CubicSpline
    import two_mass as tm
    fr, masks = tm.fractions(V, L)
    tab = dict(H=CubicSpline(st["frac"], st["H"].astype(complex), axis=0)(fr), cp=st["cp"].astype(complex), frac=fr, V=float(V), N=int(st["N"]),
               gamma_order=int(st["gamma_order"]), cp_order=int(st["cp_order"]))
    return tab, masks + [np.isin(fr, st["frac"])]


def one(a):
    path, tpath, g, ug, spec, case = a
    if os.path.exists(path):
        return 0.0
    import reliability as rl
    import surrogate as sg
    import two_mass as tm
    from karel_hill import KarelParameters
    from run_double_loop import guideway_rvs
    t0 = time.time()
    speed, anchor, rows = CASES[case]
    p0 = KarelParameters()
    fac = {rv.name: float(rv.x_factor(u)) for rv, u in zip(guideway_rvs(spec), ug)}
    pg = replace(p0, **{k: getattr(p0, k) * f for k, f in fac.items() if k != "V"})
    V = speed * p0.Vc * fac["V"]
    with np.load(tpath) as st:
        assert abs(float(st["V"]) / V - 1) < 1e-9 and abs(float(st["ks"]) / pg.ks - 1) < 1e-9 and abs(float(st["zeta"]) / pg.zeta - 1) < 1e-9
        tab, masks = refine(st, V, pg.L)
    U = np.vstack([np.zeros((1, 4)), sg.design(N_FIT, umax=4.0, seed=1000 + g), sg.design(N_CHECK, umax=3.0, seed=5000 + g)])
    P = [rl.vehicle_params(u, p0=pg) for u in U]
    out = {}
    for c, mask in enumerate(masks):
        dyn = tm.Dyn(tm.CONFIGS[c], p0.M) if c < len(tm.CONFIGS) else None
        r = [tm.windows(pp, tm.select(tab, mask), rows, anchor, dyn) for pp in P]
        out.update({"%s_%d" % (k, c): np.array([x[i] for x in r]) for i, k in enumerate(("lo", "hi", "fr", "n0"))})      # (point, row)
    tmpf = path[:-4] + ".part.npz"
    np.savez(tmpf, g=g, factors=np.array([fac[rv.name] for rv in rl.GUIDEWAY]), cov_spec=spec, speed=speed, rows=rows, U=U, n_fit=N_FIT, **out,
             configs=np.array(tm.CONFIGS), m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(), seconds=time.time() - t0)
    os.replace(tmpf, path)
    return time.time() - t0


def main(tmp, case, nproc=22, trial=0):
    import results
    results.check_model()
    jobs = []
    for tag, seed, ng, use, spec in LOOPS:
        sub = "_".join(x for x in (results.TAG, case, tag) if x)
        d = os.path.join(tmp, "twomass_" + sub)
        os.makedirs(d, exist_ok=True)
        Ug = np.random.default_rng(seed).standard_normal((ng, 5))
        jobs += [(os.path.join(d, "g_%04d.npz" % g), os.path.join(tmp, "actuator_tables_" + sub, "g_%04d.npz" % g), g, Ug[g], spec, case) for g in range(trial or use)]
    t0, sec = time.time(), []
    with Pool(nproc, initializer=low_priority) as pool:
        for k, s in enumerate(pool.imap_unordered(one, jobs)):
            sec.append(s)
            if (k + 1) % 50 == 0 or k + 1 == len(jobs):
                print("twomass %s: %d of %d, %.0f s elapsed, %.1f s per guideway sample" % (case, k + 1, len(jobs), time.time() - t0, np.mean(sec)), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[2] not in CASES:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 22, int(sys.argv[4]) if len(sys.argv) > 4 else 0)
