"""FE check of the current command on guideway samples of the double loops, on rows where the stability limit jumps between guideways.

Usage (from the code folder):   python check_actuator_guideways.py <results dir> [n_processes]          (about a minute)

On the rows JOBS the nominal system is stable far beyond Kp = 5 I0/gap, but for some guideways the stable interval ends below that gain,
near the limit Kd/tau of a rigid guideway.  Of the baseline loop, N samples with their limit (nominal vehicle) below 5 I0/gap and N samples
with a limit above it are drawn at random, and the spectral radius of the FE model of check_actuator.py is evaluated at Kp = 5 I0/gap:
it should exceed one for the former and stay below one for the latter.  Output: check_actuator_guideways.txt.
"""
import glob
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
import reliability as rl  # noqa: E402
import results  # noqa: E402
import run_actuator as ra  # noqa: E402

JOBS = (("v080", 3, 1), ("v125", 2, 1))                                 # case, configuration of run_actuator.CONFIGS, row of ROWS_CURRENT
LEVEL, N = 5.0, 6


def fe(a):
    case, tau, kd, f = a
    import check_actuator as ca
    import fe_floquet as ff
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    fac = dict(zip([rv.name for rv in rl.GUIDEWAY], f))
    pp = rl.vehicle_params(np.zeros(4), p0=replace(p0, **{k: getattr(p0, k) * x for k, x in fac.items() if k != "V"}))
    m, S, _ = ff.make_model(M=pp.M, R=pp.R, C=pp.C, gap=pp.gap, EI=pp.EI, rhoA=pp.rhoA, ks=pp.ks, zeta=pp.zeta, speed_ratio=ra.CASES[case][0] * fac["V"],
                            speed_reference_vc=p0.Vc, elements_per_span=4, sponge=40.0, sponge_start=0.5)
    return ca.spectral_radius_current(m, S, LEVEL * ra.K0, kd, tau, 640)


def main(tmp, nproc=6):
    t0, jobs, info, L = time.time(), [], [], []
    rs = np.random.default_rng(11)
    for case, c, j in JOBS:
        d = [np.load(f) for f in sorted(glob.glob(os.path.join(tmp, "_".join(x for x in ("actuator", results.TAG, case) if x), "g_*.npz")))]
        h = np.array([x["hi_%d" % c][0, j] for x in d]) / ra.K0
        for name, k in (("below", np.where(h < LEVEL)[0]), ("above", np.where(h > LEVEL)[0])):
            for g in rs.choice(k, min(N, len(k)), replace=False):
                jobs.append((case, ra.CONFIGS[c][1], ra.ROWS_CURRENT[j], d[g]["factors"]))
                info.append((case, c, j, name, g, h[g], (h < LEVEL).sum(), len(h)))
    with Pool(nproc) as p:
        r = p.map(fe, jobs, chunksize=1)
    ok = [(x > 1) == (i[3] == "below") for x, i in zip(r, info)]
    for i, job, x, o in zip(info, jobs, r, ok):
        f = job[3]
        L.append("%s, lag %.0f ms, Kd %.0f ms I0/gap (%d of %d samples below %g): sample %3d, ks %.2f rhoA %.2f zeta %.2f, classifier limit %.4g I0/gap, FE rho at %g I0/gap %.4f%s"
                 % (i[0], 1e3 * job[1], 1e3 * job[2] / ra.K0, i[6], i[7], LEVEL, i[4], f[0], f[2], f[3], i[5], LEVEL, x, "" if o else "   DISAGREES"))
    L.append("%d of %d samples: FE model and classifier agree on stability at %g I0/gap" % (sum(ok), len(ok), LEVEL))
    with open(os.path.join(tmp, "check_actuator_guideways.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
