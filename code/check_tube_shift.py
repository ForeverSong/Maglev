"""Effect of the assumed critical speed of the tube with pre-stress on the results of run_tube.py (RESS_TUBE=vacuum).

Usage (from the code folder):   python check_tube_shift.py <results dir> [n_processes]          (about 1 min)

The support stiffness left by the pre-stress puts the critical speed of the beam at 284 m/s.  The stored guideway samples are reweighted to
other median support stiffnesses: ring theory (1 - p0 / p_cr = 0.163, 300 m/s), and values that put the critical speed at 270 m/s, below the
speed of 1000 km/h.  Weights and nominal guideway are replaced, everything else is analyse_tube.loops.  Output: check_tubevac_shift.txt.
"""
import os
import sys
import time

os.environ["RESS_TUBE"] = "vacuum"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

LEFT = (None, 0.163, (270.0 / 472.0) ** 4)                          # fraction of the support stiffness left (None: gamma_fast.VACUUM)


def one(a):
    tmp, c, left = a
    import analyse_tube as at
    import gamma_fast as gf
    import pooled_tail_mis as pm
    s = 1.0 if left is None else left / gf.VACUUM
    if left is not None:
        tube, logdens, p1 = gf.tube, pm.logdens, None
        gf.tube = lambda *x, **k: tube(vacuum=left)

        def shifted(fac, over):
            """Target density (no changed coefficients of variation) for the median support stiffness s; sampling densities unchanged."""
            f = np.array(fac, float)
            if not over and shifted.target:
                f[:, 0] /= s
                shifted.target = False
            return logdens(f, over)

        shifted.target = True                                       # pooled_tail_mis.weights evaluates the target first
        pm.logdens = shifted
    L, d = at.loops((tmp, c, 20))
    w = gf.tube()
    return c, w.Vc, s, d["m_dir_%d" % c], d["share_%d" % c], d["nom_%d" % c]


def main(tmp, nproc=9):
    import run_tube as rt
    t0, L = time.time(), []
    with Pool(nproc) as pool:
        R = pool.map(one, [(tmp, c, v) for v in LEFT for c in range(len(rt.CONFIGS))], chunksize=1)
    ref = {c: (m, sh, nom) for c, _, s, m, sh, nom in R if s == 1.0}
    for c, Vc, s, m, sh, nom in R:
        L.append("critical speed %.0f m/s (V/Vc %.2f, median support stiffness x %.2f), configuration %d: beta=3 margin median %.1f (rows %s), guideway share %.2f-%.2f, "
                 "largest change of a margin %.1f points, nominal boundary within %.1f %%"
                 % (Vc, rt.SPEED / Vc, s, c, np.median(m), " ".join("%.1f" % x for x in m), sh.min(), sh.max(), np.abs(m - ref[c][0]).max(), 100 * np.abs(nom / ref[c][2] - 1).max()))
    with open(os.path.join(tmp, "check_tubevac_shift.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 9)
