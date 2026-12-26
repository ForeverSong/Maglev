"""Nominal stability boundary with a pure delay of the control voltage compared with a first-order lag of the same time constant.

Usage (from the code folder):   python check_actuator_delay.py <results dir>          (under a minute)
Rows of run_actuator.py (voltage control).  Printed: change of the upper end of the first stable interval against no lag for lag and delay,
and delay against lag, in %.  Output: check_actuator_delay.txt.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import analyse_lowgain as al  # noqa: E402
import reliability as rl  # noqa: E402
import run_actuator as ra  # noqa: E402

TAUS = (0.2e-3, 0.5e-3)


def one(a):
    tmp, case, tau, kind = a
    tab = dict(np.load(os.path.join(tmp, al.TABLES[case])))
    _, anchor, rows = ra.CASES[case]
    return np.array(ra.windows(rl.vehicle_params(np.zeros(4)), tab, rows, anchor, tau, kind)[1])


def main(tmp):
    cases = ("v030", "v080", "v125")
    jobs = [(tmp, c, 0.0, "lag") for c in cases] + [(tmp, c, t, k) for c in cases for t in TAUS for k in ("lag", "delay")]
    with Pool(8) as p:
        r = dict(zip([j[1:] for j in jobs], p.map(one, jobs, chunksize=1)))
    L = []
    for c in cases:
        L.append("V/Vc %g, rows (1e5 V s/m): %s" % (ra.CASES[c][0], " ".join("%.1f" % (k / 1e5) for k in ra.CASES[c][2])))
        for t in TAUS:
            z0, z1, z2 = r[(c, 0.0, "lag")], r[(c, t, "lag")], r[(c, t, "delay")]
            for name, y in (("lag against none", z1 / z0), ("delay against none", z2 / z0), ("delay against lag", z2 / z1)):
                L.append("   %.1f ms, %-18s %s" % (1e3 * t, name, " ".join("%+.1f" % x for x in 100 * (y - 1))))
    text = "\n".join(L)
    with open(os.path.join(tmp, "check_actuator_delay.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
