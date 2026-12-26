"""Direct Monte Carlo of the stability classifier on a fine gain grid: failure probability and
failure mechanism at every gain pair (V/Vc = 0.8, vehicle-level variables of the random-variable table).

Usage:  python run_mechanism_map.py <table.npz> <out.npz> [n_samples] [n_processes] [seed]

For every sample the number of unstable Floquet exponents is counted on the whole grid, split by the
frequency of the crossings that produced them: Omega = 0 (static / T-type), interior Omega (Hopf-type)
and Omega = omega1/2 (2T parametric resonance).  The output holds, per grid cell,
  n_fail                 number of samples with N_u > 0
  n_mech[k]              number of failed samples with an unstable exponent of type k (k = static, Hopf, 2T)
  n_only[k]              number of failed samples whose unstable exponents are all of type k
"""
import sys, os, time
import numpy as np
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

KD = np.round(np.arange(5.0e4, 6.0001e5, 1.0e4), 1)
KP = np.round(np.arange(2.5e5, 7.0001e7, 5.0e5), 1)


def chunk(args):
    import prob_stability as ps
    import reliability as rl
    from karel_hill import KarelParameters
    table, U = args
    tab = dict(np.load(table))
    p0 = KarelParameters()
    n_fail = np.zeros((len(KD), len(KP)), np.int32)
    n_mech = np.zeros((3, len(KD), len(KP)), np.int32)
    n_only = np.zeros((3, len(KD), len(KP)), np.int32)
    for u in U:
        pp = rl.vehicle_params(u, p0)
        nu, parts, _ = ps.stability_map(pp, float(tab["V"]), tab["frac"], tab["H"], tab["cp"], KP, KD,
                                        N=int(tab["N"]), cp_order=int(tab["cp_order"]),
                                        gamma_order=int(tab["gamma_order"]))
        fail = nu > 0
        pos = np.moveaxis(parts, -1, 0) > 0                       # (3, nKd, nKp)
        n_fail += fail
        n_mech += pos & fail[None]
        n_only += pos & fail[None] & (pos.sum(axis=0) == 1)[None]
    return n_fail, n_mech, n_only


def main(table, out, n=2000, nproc=2, seed=20261206):
    import reliability as rl
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, len(rl.VEHICLE)))
    t0 = time.time()
    parts = np.array_split(U, max(nproc * 4, 1))
    tot = None
    with Pool(nproc) as pool:
        for k, res in enumerate(pool.imap_unordered(chunk, [(table, P) for P in parts])):
            tot = res if tot is None else tuple(a + b for a, b in zip(tot, res))
            print("%d/%d chunks, %.0f s" % (k + 1, len(parts), time.time() - t0), flush=True)
    n_fail, n_mech, n_only = tot
    np.savez(out, Kp=KP, Kd=KD, n=n, n_fail=n_fail, n_mech=n_mech, n_only=n_only, seed=seed, m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(),
             mechanisms=np.array(["static/T", "Hopf", "2T"]), seconds=time.time() - t0, nproc=nproc)
    print("done: %d samples on %d x %d cells in %.0f s with %d processes" % (n, len(KD), len(KP), time.time() - t0, nproc))


if __name__ == "__main__":
    a = sys.argv
    sys.path.insert(0, here)
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 2000, int(a[4]) if len(a) > 4 else 2,
         int(a[5]) if len(a) > 5 else 20261206)
