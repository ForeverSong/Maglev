"""Double loop with direct Monte Carlo on the rows where the vehicle-level surrogate cannot be used
(2T band and tip of the stable domain at V/Vc = 0.8).

Usage (from the code folder):
    python run_double_loop_direct.py <results dir> [n_guideway] [n_processes] [n_vehicle] [seed] [tag]
e.g.  python run_double_loop_direct.py ../results 200 8 500

The guideway samples are the same as in run_double_loop.py (same seed).  For each of them the compliance
table is built and n_vehicle samples of the vehicle-level variables are classified directly on the rows
ROWS and on a grid of Kp: the number of unstable Floquet exponents is counted, so that failure sets that
are not half-lines (a 2T zone followed by a stable interval) are treated correctly.
Results: <results>/double_loop_direct[_tag]/g_XXXX.npz with n_fail[row, kp], the boundary positions Kp*, the
vehicle samples U and, per sample, the failure flags packed along Kp (fail_bits, twoT_bits; unpack with
np.unpackbits(..., axis=-1, count=len(Kp))), so that the probabilities can be reweighted later for another
vehicle-level distribution without new classifier runs.  Every file records the vehicle mass model; the run
refuses to add samples to a folder that holds results of another mass model.
Summarise with analyse_double_loop_direct.py.  Cost: about 3 min per guideway sample and core for
n_vehicle = 500.

Usage with a tag (corrected vehicle mass model):
    python run_double_loop_direct.py ../results 200 8 500 2026 M075
Further arguments: a cov spec for the guideway level as in run_double_loop.py, the speed ratio (0.8 or 0.3) and the name
of a set of rows (ROW_SETS), e.g. the tip of the stable domain with the widened distribution, and rows at V/Vc = 0.3:
    python run_double_loop_direct.py ../results 400 8 500 3031 M075_tailIS ks=0.45,zeta=0.70,rhoA=0.10 0.8 tip
    python run_double_loop_direct.py ../results 200 8 500 2026 M075_v030 "" 0.3 v030
The guideway samples are those of the run of run_double_loop.py with the same seed and cov spec (the first n_guideway of
them), so that the results of both can be combined; summarise and combine with pooled_direct_mis.py.
"""
import sys, os, time
import numpy as np
from dataclasses import replace
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

ROWS = np.round(np.concatenate([np.arange(1.5e5, 2.2001e5, 1.0e4), np.arange(4.0e5, 4.7001e5, 1.0e4)]), 1)
KP = np.round(np.arange(2.5e5, 7.0001e7, 5.0e5), 1)
# name -> (speed ratio, Kd rows, Kp grid).  At V/Vc = 0.3: ten of the 28 rows on which the double loop has no surrogate.
ROW_SETS = {"all": (0.8, ROWS, KP),
            "tip": (0.8, ROWS[ROWS >= 4.0e5], KP),
            "v030": (0.3, np.round(np.array([0.70, 0.85, 1.00, 1.15, 1.30, 1.45, 1.60, 1.70, 1.80, 1.90]) * 1e5, 1),
                     np.round(np.concatenate([np.arange(1.0e5, 1.60001e7, 1.0e5), np.arange(1.65e7, 3.50001e7, 5.0e5)]), 1))}


def classify(pp, tab, kp_grid, rows):
    """Exponent count, 2T part of it (n_rows, n_kp) and boundary position (n_rows,) from one eigenvalue sweep.

    Same results as prob_stability.stability_map and reliability.boundary, which would each repeat the sweep."""
    import prob_stability as ps
    frac, V = tab["frac"], float(tab["V"])
    ev = ps.eig_sweep(pp, V, frac * 2.0 * np.pi * V / pp.L, tab["H"], tab["cp"], rows, int(tab["N"]), int(tab["cp_order"]),
                      int(tab["gamma_order"]))
    kdiv = pp.R * np.sqrt(pp.M * pp.g / pp.C)
    nu, two = np.ones((len(rows), len(kp_grid)), int), np.zeros((len(rows), len(kp_grid)), int)
    ks = np.full(len(rows), np.nan)
    for j in range(len(rows)):
        cr = ps.crossings(ps.track_branches(ev[j]), frac)                          # sorted by Kp
        if not cr:
            continue
        kp, wt, fr = np.array([x[0] for x in cr]), np.array([x[1] * x[2] for x in cr]), np.array([x[3] for x in cr])
        i = np.searchsorted(kp, kp_grid, side="left")                              # number of crossings below each gain
        nu[j] += np.concatenate([[0], np.cumsum(wt)])[i]
        two[j] = np.concatenate([[0], np.cumsum(wt * (fr == 0.5))])[i]
        up = [x[0] for x in cr if x[1] > 0 and x[0] > 1.5 * kdiv]
        if up:
            ks[j] = min(up)
    return nu, two, ks


def one(args):
    g, ug, outdir, nv, spec, rowset = args
    speed, ROWS, KP = ROW_SETS[rowset]
    path = os.path.join(outdir, "g_%04d.npz" % g)
    if os.path.exists(path):
        return g, "exists"
    import build_gamma_table as bg
    import reliability as rl
    from karel_hill import KarelParameters
    from run_double_loop import guideway_rvs
    gw = guideway_rvs(spec)
    t0 = time.time()
    p0 = KarelParameters()
    fac = {rv.name: float(rv.x_factor(u)) for rv, u in zip(gw, ug)}
    pg = replace(p0, **{k: getattr(p0, k) * f for k, f in fac.items() if k != "V"})
    tab = bg.build(pg, speed * p0.Vc * fac["V"], n_interior=60, nfreq=12001)
    U = np.random.default_rng(7000 + g).standard_normal((nv, len(rl.VEHICLE)))
    n_fail = np.zeros((len(ROWS), len(KP)), np.int32)
    n_2t = np.zeros_like(n_fail)
    kstar = np.zeros((nv, len(ROWS)), np.float32)
    fail = np.zeros((nv, len(ROWS), len(KP)), bool)
    twot = np.zeros_like(fail)
    for s, u in enumerate(U):
        pp = rl.vehicle_params(u, p0=pg)
        nu, two, kstar[s] = classify(pp, tab, KP, ROWS)
        fail[s] = nu > 0
        twot[s] = (nu > 0) & (two > 0)
    n_fail[:] = fail.sum(axis=0)
    n_2t[:] = twot.sum(axis=0)
    np.savez(path, g=g, factors=np.array([fac[rv.name] for rv in gw]), cov_spec=spec, speed=speed, rows=ROWS, Kp=KP, n_vehicle=nv,
             n_fail=n_fail, n_2t=n_2t, kstar=kstar, U=U.astype(np.float32),
             fail_bits=np.packbits(fail, axis=-1), twoT_bits=np.packbits(twot, axis=-1),
             m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(), seconds=time.time() - t0)
    return g, "%.0f s" % (time.time() - t0)


def main(tmp, ng=200, nproc=2, nv=500, seed=2026, tag="", spec="", speed=0.8, rowset="all"):
    import reliability as rl
    from run_double_loop import guideway_rvs
    guideway_rvs(spec)                                                              # stops here if the cov spec is wrong
    if abs(ROW_SETS[rowset][0] - speed) > 1e-9:
        raise SystemExit("row set '%s' belongs to V/Vc = %.2f" % (rowset, ROW_SETS[rowset][0]))
    outdir = os.path.join(tmp, "double_loop_direct" + ("_" + tag if tag else ""))
    os.makedirs(outdir, exist_ok=True)
    rl.check_result_dir(outdir)
    print("vehicle level: %s" % rl.vehicle_spec(), flush=True)
    Ug = np.random.default_rng(seed).standard_normal((ng, 5))
    t0 = time.time()
    with Pool(nproc) as pool:
        for k, (g, msg) in enumerate(pool.imap_unordered(one, [(g, Ug[g], outdir, nv, spec, rowset) for g in range(ng)])):
            print("%4d/%d  sample %4d: %s  (elapsed %.0f s)" % (k + 1, ng, g, msg, time.time() - t0), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 200, int(a[3]) if len(a) > 3 else 2, int(a[4]) if len(a) > 4 else 500,
         int(a[5]) if len(a) > 5 else 2026, a[6] if len(a) > 6 else "", a[7] if len(a) > 7 else "",
         float(a[8]) if len(a) > 8 else 0.8, a[9] if len(a) > 9 else "all")
