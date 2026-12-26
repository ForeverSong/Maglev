"""Direct Monte Carlo of the stability classifier on the 16 x 12 gain grid.

Usage:  python run_mc.py <table.npz> <out.npz> [n_samples] [seed]

Vehicle-level variables (reliability.VEHICLE) are sampled for a fixed
guideway and speed (the table).  For every sample the full count N_u of
unstable Floquet exponents is stored for all 192 gain cells, together with the
boundary position Kp*(Kd) and its mechanism on the 12 Kd rows.  The file is the
reference against which the surrogate-based probabilities are checked.
"""
import sys, os, time
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import prob_stability as ps
import reliability as rl
from karel_hill import KarelParameters

KD = 2.5e4 + 5.0e4 * np.arange(12)
KP = 2.5e6 + 5.0e6 * np.arange(16)


def main(table, out, n=2000, seed=20261205):
    tab = dict(np.load(table))
    p0 = KarelParameters()
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, len(rl.VEHICLE)))
    nus = np.zeros((n, 12, 16), np.int8)
    parts = np.zeros((n, 12, 16, 3), np.int8)
    kps = np.zeros((n, 12))
    frs = np.zeros((n, 12))
    t0 = time.time()
    for s in range(n):
        pp = rl.vehicle_params(U[s], p0)
        nus[s], parts[s], _ = ps.stability_map(pp, float(tab["V"]), tab["frac"], tab["H"], tab["cp"], KP, KD,
                                               N=int(tab["N"]), cp_order=int(tab["cp_order"]), gamma_order=int(tab["gamma_order"]))
        kps[s], frs[s] = rl.boundary(tab, pp, KD)
        if s % 500 == 0:
            print("%d samples, %.0f s" % (s, time.time() - t0), flush=True)
    np.savez(out, Kp=KP, Kd=KD, U=U, n_unstable=nus, parts=parts, kp_star=kps, fr_star=frs, seed=seed, m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(),
             speed_ratio=float(tab["speed_ratio"]), variables=np.array([rv.name for rv in rl.VEHICLE]))
    # consistency of the row-wise limit state with the full count
    fail_count = nus > 0
    fail_row = (KP[None, None, :] >= kps[:, :, None])
    above_div = True
    agree = (fail_count == fail_row).mean()
    print("done: %d samples in %.0f s; row-limit-state vs full count agreement %.5f" % (n, time.time() - t0, agree), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else 2000, int(a[4]) if len(a) > 4 else 20261205)
