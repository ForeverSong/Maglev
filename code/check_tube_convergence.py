"""Convergence of the boundaries of run_tube.py, and comparison of the refined frequency grid with the uniform one in the stored double loops.

Usage (from the code folder):   python check_tube_convergence.py <results dir> [n_processes]          (about 1 min with 16 processes)

1. Tube at 1000 km/h, nominal guideway and guideways with ks and zeta halved, and with ks doubled: number of samples of Omega (60 as used,
   120, 240, 480), harmonics (N = 5 as used, 8) and step of the frequency grid (3e-4 as used, 1.5e-4), all configurations and rows.
2. Reference guideway: upper ends at 0.3 and 0.8 Vc from run_speedrange.py (refined grid) against run_twomass.py (single mass, uniform grid of
   12001 points) for the same guideway samples, vehicles and rows.
Output: check_tube_convergence.txt; with RESS_TUBE=vacuum part 1 only, for the tube with pre-stress: check_tubevac_convergence.txt.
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
import run_tube as rt  # noqa: E402

GUIDEWAYS = ((1.0, 1.0), (0.5, 0.5), (2.0, 1.0))                                  # factors on ks and zeta
USED = (60, 5, 3.0e-4)                                                            # samples of Omega, N, step of the grid
VARIANTS = ((120, 5, 3.0e-4), (240, 5, 3.0e-4), (480, 5, 3.0e-4), (120, 8, 3.0e-4), (120, 5, 1.5e-4))


def tube(a):
    (fk, fz), (n, N, step) = a
    import gamma_fast as gf
    import two_mass as tm
    p = gf.tube()
    p = replace(p, ks=p.ks * fk, zeta=p.zeta * fz)
    tab = gf.build(p, rt.SPEED, frac=tm.fractions(rt.SPEED, p.L, (tm.CONFIGS[1],), n)[0], N=N, step=step, scale=rt.GRID["scale"])
    return np.concatenate([tm.windows(p, tab, *rt.setting(c, p.M))[1] for c in range(len(rt.CONFIGS))])


def stored(a):
    tmp, tag, case, v = a
    import analyse_lowgain as al
    import pooled_tail_mis as pm
    import results
    name = lambda s: os.path.join(tmp, "_".join(x for x in s + (tag,) if x))
    out, fac = [], []
    for g in range(200):
        x, y = np.load(os.path.join(name(("speedrange", results.TAG)), "g_%04d.npz" % g)), np.load(os.path.join(name(("twomass", results.TAG, case)), "g_%04d.npz" % g))
        last = sorted(k for k in y.files if k.startswith("hi_"))[-1]
        i = int(np.argmin(np.abs(x["speeds"] - v)))
        assert np.allclose(x["U"], y["U"]) and np.allclose(x["factors"], y["factors"])
        pairs = [(j, m[0]) for j, kd in enumerate(x["rows"]) for m in [np.where(np.isclose(y["rows"], kd))[0]] if len(m)]
        p, q = x["hi"][i][:, [k[0] for k in pairs]], y[last][:, [k[1] for k in pairs]]
        with np.errstate(invalid="ignore"):
            out.append(np.nanmax(np.abs(p / q - 1)))
        fac.append(x["factors"])
    fac = np.array(fac)
    w = pm.weights(fac, al.RUNS, np.full(200, 1 if tag else 0))
    return np.array(out), fac, w


def main(tmp, nproc=16):
    t0, L = time.time(), []
    with Pool(nproc) as pool:
        q = pool.map_async(stored, [(tmp, tag, case, v) for tag in ("", "tailIS") for case, v in (("v030", 0.3), ("v080", 0.8)) if rt.NAME == "tube"], chunksize=1)
        r = pool.map(tube, [(g, v) for v in (USED,) + VARIANTS for g in GUIDEWAYS], chunksize=1)
        s = q.get()
    r = np.array(r).reshape(1 + len(VARIANTS), len(GUIDEWAYS), -1)
    for v, h in zip(VARIANTS, r[1:]):
        d = 100 * np.abs(r[0] / h - 1)
        L.append("tube, %d samples of Omega, N = %d, step %.1e against those used: largest change %s %% for the three guideways, median %.4f %%" % (*v, " ".join("%.3f" % x for x in d.max(axis=1)), np.median(d)))
    for (tag, case), (d, fac, w) in zip([(t, c) for t in ("baseline", "tailIS") for c in ("v030", "v080")], s):
        b = d > 1e-3
        L.append("reference guideway, %s, %s: largest difference per guideway sample between the two frequency grids: median %.1e, largest %.1e; above 0.1 %%: %d of %d samples (damping factors up to %.2f, share of the weight of the loop %.1e)"
                 % (tag, case, np.median(d), d.max(), b.sum(), len(d), fac[b, 3].max() if b.any() else 0.0, w[b].sum() / w.sum()))
    with open(os.path.join(tmp, "check_%s_convergence.txt" % rt.NAME), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
