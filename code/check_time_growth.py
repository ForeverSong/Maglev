"""Growth of the gap perturbation in the time-domain FE simulation at the two gain pairs on which it ends without contact (Supplement S2).

Usage (from the code folder):   python check_time_growth.py <results dir> [folder of finite_mission_transient.py]        (about a minute, 6 processes)

The linearised simulation of check_time_domain.py is repeated with time steps of 0.5 ms (that of the stored results), 0.25 and 0.125 ms.  The
growth per support period follows from the envelope of the gap deviation (largest absolute value per span): a least-squares line through its
logarithm over the last 100 spans, and the amplitude at which this line starts (its value at the first span over the initial offset).
Output: check_time_growth.txt
"""
import csv
import os
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
PAIRS, STEPS = ((5.25e7, 5.25e5), (5.25e7, 5.75e5)), (5e-4, 2.5e-4, 1.25e-4)
RHO = (1.037, 1.034)                                        # spectral radius of the FE Floquet model (Supplement S2)


def one(a):
    folder, kp, kd, dt = a
    sys.path.insert(0, folder)
    import finite_mission_transient as fmt
    with tempfile.TemporaryDirectory() as d, open(os.devnull, "w") as null:
        out, sys.stdout = sys.stdout, null
        try:
            m = fmt.simulate(fmt.Mission(kp=kp, kd=kd, nonlinear=False, dt_s=dt), Path(d) / "x.csv")
        finally:
            sys.stdout = out
        with open(Path(d) / "x.csv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    x = np.array([float(r["distance_m"]) for r in rows])
    g = np.array([float(r["gap_perturbation_m"]) for r in rows])
    return m["status"], x, g


def main(tmp, folder=None):
    folder = folder or os.path.join(here, "legacy")
    jobs = [(folder, kp, kd, dt) for kp, kd in PAIRS for dt in STEPS]
    with Pool(6) as pool:
        res = pool.map(one, jobs, chunksize=1)
    L = []
    for (_, kp, kd, dt), (status, x, g) in zip(jobs, res):
        d = np.abs(g)
        n = int(x.max() // 16)
        env = np.array([d[(x >= 16 * i) & (x < 16 * (i + 1))].max() for i in range(n)])
        i = np.arange(n)
        s, c = np.polyfit(i[-100:], np.log(env[-100:]), 1)
        L.append("Kp=%.3g Kd=%.4g dt=%.3f ms: %s, %d spans; largest gap perturbation %.2f mm; growth per span %.4f over the last 100 spans (FE Floquet %.3f); line starts at %.3f of the offset; envelope (micrometres) at spans 1, 25, 50, 100, 150, 200, last: %s"
                 % (kp, kd, 1e3 * dt, status, n, 1e3 * env.max(), np.exp(s), RHO[[p[1] for p in PAIRS].index(kd)], np.exp(c) / 1e-5, " ".join("%.3g" % (1e6 * env[min(k, n) - 1]) for k in (1, 25, 50, 100, 150, 200, n))))
    open(os.path.join(tmp, "check_time_growth.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
