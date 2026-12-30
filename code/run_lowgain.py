"""Double loops at small derivative gains, Kd = 0.3-2.0e4 V s/m, where the stable window approaches that of a rigid guideway,
    R sqrt(Mg/C) < Kp < R sqrt(Mg/C) + R gap Kd / (2C).

Usage (from the code folder):   python run_lowgain.py <results dir> <v030|v080|v125> [n_processes] [n_guideways per loop, for a trial]
e.g.  python run_lowgain.py ../results v080 14
About 9 min per speed with 14 processes (one compliance table of about 12 s and 60 classifier sweeps per guideway sample).

The guideway samples are those of the double loops of the paper (run_double_loop.py): 200 from the assumed distribution
(seed 2026) and the first 200 from the widened one (seed 3031, tag tailIS).  Each is combined with the 48 design points and the
12 held-out points of the paper for the vehicle-level surrogates.  Stored per point and row (first point: nominal vehicle):
  lo, hi  lower and upper end of the first stable interval in Kp (nan: no stable gain; inf: no upper end)
  fr      Omega*/omega1 of the crossing at the upper end
  n0      row reference N_0 from a second count along the column Kp = 1.05 R sqrt(Mg/C), just above the divergence boundary,
          relative to the anchor row; 1 unless an instability exists for every Kp
Output: <results>/lowgain_<TAG>_<case>[_tailIS]/g_XXXX.npz; a run can be interrupted and resumed.  Evaluate with analyse_lowgain.py.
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

ROWS = np.array([0.3, 0.5, 0.7, 1.0, 1.5, 2.0]) * 1e4
CASES = {"v030": (0.3, 2.4e5), "v080": (0.8, 3.2e5), "v125": (1.25, 2.5e5)}         # speed ratio, Kd of the anchor row
LOOPS = (("", 2026, 200, 200, ""), ("tailIS", 3031, 400, 200, "ks=0.45,zeta=0.70,rhoA=0.10"))
N_FIT, N_CHECK, REF = 48, 12, 1.05


def low_priority():
    if os.name == "nt":                                     # do not slow down other work on the machine
        import ctypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
        if os.environ.get("RESS_CORES"):                    # logical processors to use, for example 16-31
            a, b = map(int, os.environ["RESS_CORES"].split("-"))
            k.SetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.c_size_t((1 << b + 1) - (1 << a)))


def windows(pp, tab, rows, anchor):
    """First stable interval in Kp, frequency of its upper end and row reference for every row."""
    import prob_stability as ps
    frac, V = tab["frac"], float(tab["V"])
    N, co, go = int(tab["N"]), int(tab["cp_order"]), int(tab["gamma_order"])
    om = frac * 2.0 * np.pi * V / pp.L
    ref = REF * pp.R * np.sqrt(pp.M * pp.g / pp.C)
    ev = ps.eig_sweep(pp, V, om, tab["H"], tab["cp"], np.append(rows, anchor), N, co, go)
    cr = [ps.crossings(ps.track_branches(e), frac) for e in ev]
    at = [1 + sum(c[1] * c[2] for c in x if c[0] < ref) for x in cr]                       # counts at the reference gain with N_0 = 1
    col = ps.crossings(ps.track_branches(ps.eig_sweep_kd(pp, V, om, tab["H"], tab["cp"], ref, N, co, go)), frac)

    def cum(kd):
        return sum(c[1] * c[2] for c in col if c[0] < kd)

    lo, hi, fr = (np.full(len(rows), np.nan) for _ in range(3))
    n0 = np.array([1 + at[-1] + cum(kd) - cum(anchor) - at[j] for j, kd in enumerate(rows)])
    for j in range(len(rows)):
        n = n0[j] + sum(c[1] * c[2] for c in cr[j] if c[0] <= 0)                              # pairs that are unstable already at Kp = 0
        for c in cr[j]:
            if c[0] <= 0:
                continue
            m = n + c[1] * c[2]
            if n != 0 and m == 0 and np.isnan(lo[j]):
                lo[j], hi[j] = c[0], np.inf
            elif n == 0 and m > 0:
                hi[j], fr[j] = c[0], c[3]
                break
            n = m
    return lo, hi, fr, n0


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
    speed, anchor = CASES[case]
    p0 = KarelParameters()
    fac = {rv.name: float(rv.x_factor(u)) for rv, u in zip(guideway_rvs(spec), ug)}
    pg = replace(p0, **{k: getattr(p0, k) * f for k, f in fac.items() if k != "V"})
    tab = bg.build(pg, speed * p0.Vc * fac["V"], n_interior=60, nfreq=12001)
    U = np.vstack([np.zeros((1, 4)), sg.design(N_FIT, umax=4.0, seed=1000 + g), sg.design(N_CHECK, umax=3.0, seed=5000 + g)])
    r = [windows(rl.vehicle_params(u, p0=pg), tab, ROWS, anchor) for u in U]
    np.savez(path, g=g, factors=np.array([fac[rv.name] for rv in rl.GUIDEWAY]), cov_spec=spec, speed=speed, rows=ROWS, U=U, n_fit=N_FIT,
             lo=np.array([x[0] for x in r]), hi=np.array([x[1] for x in r]), fr=np.array([x[2] for x in r]), n0=np.array([x[3] for x in r]),
             m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(), seconds=time.time() - t0)
    return time.time() - t0


def main(tmp, case, nproc=14, trial=0):
    import results
    results.check_model()
    jobs = []
    for tag, seed, ng, use, spec in LOOPS:
        d = os.path.join(tmp, "_".join(x for x in ("lowgain", results.TAG, case, tag) if x))
        os.makedirs(d, exist_ok=True)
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
