"""Evacuated steel tube at 1000 km/h with the loss factor of bare steel (wall of 22 mm, vehicle with suspension and an amplifier lag of 0.2 ms):
simulated commissioning test, frontier for a year of operation of a line, and feedback of the current (Section 6.1, Supplement S11).

Usage (from the code folder):   python tube_steel.py <results dir> pool [n_processes] [n]            guideway samples of the pool, N_P by default
                                python tube_steel.py <results dir> feedback [n_processes] [n]        the 400 guideway samples of the double loops
                                python tube_steel.py <results dir> report [n_processes]              writes tube_steel_<TAG>.npz and .txt
Runs can be interrupted and resumed; a number n gives a trial or a larger pool.

  pool       N_P guideway samples of the widened distribution of tube_lines.py (the first of the same sequence) with 32 vehicles each; the update with the
             records of a line is that of tube_lines.py, with lines, records and boundaries for the loss factor.  The factor of the damping multiplies
             the loss factor and the viscous damping of the columns, as in tube_loss.py.
  feedback   the voltage contains -Kc (I - Iss) in addition to the terms of the gap, filtered by the amplifier: Kc of KC (ohm), N_K vehicles per guideway
             sample and N_KN on the nominal guideway, importance sampling of conditional_tail.py.  The vehicles of tube_event.py are evaluated on the same
             tables without current feedback.
  year       probability that a line drawn at random has an unstable run in 10^4 runs, from the samples of tube_loss.py; the frontier keeps it at YEAR.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy.stats import norm, qmc  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import tube_lines as tl  # noqa: E402

H, ETA, TOL_Q = 22, 0.002, 1.0e-3
N_P = 2048
KC, N_K, N_KN = (50.0, 200.0, 1000.0), 128, 4096
N_E, SIG_E = 64, 1.5                                                    # vehicles and offsets of tube_event.py: number, standard deviation of the sampled values
RUNS_YEAR, YEAR = 1.0e4, (1.0e-1, 1.0e-2)


def steel(fac=(1.0,) * 5):
    import tube_shell as ts
    p = tl.shell(H, fac)
    return replace(p, eta=ETA * p.zeta / ts.ZETA)


def event_points(i):
    """Standard normal values of M, C, R, gap and the initial offset for guideway sample i."""
    return SIG_E * norm.ppf(np.clip(qmc.Sobol(5, seed=70000 + i).random(N_E), 1e-12, 1 - 1e-12))


def one(a):
    """Boundaries of the vehicles U[k] with the current feedback kc[k] on one guideway."""
    path, fac, sets = a
    if os.path.exists(path):
        return 0.0
    import conditional_tail as ct
    import reliability as rl
    import tube_quad as tq
    import tube_shell as ts
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell%d" % H
    import run_tube as rt
    t0 = time.time()
    p = steel(fac)
    rows, anchor, dyn, tau, _ = rt.setting(tl.CF, ts.tube(h=1e-3 * H).M)
    out, bad = {}, 0
    ok = ts.reserve(p) > 1.0
    if ok:
        V = rt.SPEED * fac[4]
        tab = tq.build(p, V, tm.fractions(V, p.L, (tm.CONFIGS[1],))[0], N=rt.N_SHELL[tl.CF], tol=TOL_Q)
    t1 = time.time()
    for name, kc, U in sets:
        K = np.full((len(U), len(rows)), np.nan)
        for i, u in enumerate(U if ok else []):
            try:
                _, K[i], _, n0 = ct.evaluate(rl.vehicle_params(u[:4], p0=p), tab, rows, anchor, full=True, tau=tau, dyn=dyn, kc=kc)
                bad += int((n0 != 1).sum())
            except FloatingPointError:                                  # steady air gap not positive
                pass
        out["U" + name], out["K" + name] = U, K
    with open(path[:-4] + ".part.npz", "wb") as fh:
        np.savez(fh, factors=fac, rows=rows, bad=bad, seconds=(t1 - t0, time.time() - t1), **out)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(path[:-4] + ".part.npz", path)
    return time.time() - t0


def run(tmp, kind, nproc=20, n=0):
    import analyse_tube_shell as at
    import conditional_tail as ct
    import results
    from run_lowgain import low_priority
    results.check_model()
    d = tl.folder(tmp, "steel_" + kind, H)
    os.makedirs(d, exist_ok=True)
    if kind == "pool":
        jobs = [(os.path.join(d, "g_%04d.npz" % i), f, [("", 0.0, tl.SIGMA * norm.ppf(np.clip(qmc.Sobol(4, seed=90000 + i).random(tl.N_V), 1e-12, 1 - 1e-12)))])
                for i, f in enumerate(tl.pool_factors(n or N_P))]
    else:
        fac, Un = at.load(tmp, H)[2], ct.points(tl.N_NOM, 720)[:N_KN]
        jobs = [(os.path.join(d, "nominal_%02d.npz" % i), np.ones(5), [("_%g" % kc, kc, Un[i * 512:(i + 1) * 512]) for kc in KC]) for i in range(1 if n else N_KN // 512)]
        jobs += [(os.path.join(d, "g_%04d.npz" % i), f, [("_%g" % kc, kc, ct.points(tl.N_T, 60000 + i)[:N_K]) for kc in KC] + [("_event", 0.0, event_points(i))])
                 for i, f in enumerate(fac[:n or None])]
    jobs = [a for a in jobs if not os.path.exists(a[0])]
    t0, work = time.time(), 0.0
    with Pool(nproc, initializer=low_priority) as pool:
        for k, s in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            work += s
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print("%s: %d of %d, %.0f s elapsed, %.0f core-s" % (kind, k + 1, len(jobs), time.time() - t0, work), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    if sys.argv[2] == "report":
        import tube_steel_report as tr
        tr.report(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
    else:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20, int(sys.argv[4]) if len(sys.argv) > 4 else 0)
