"""Is the system stable just above the divergence boundary for the guideway samples of the double loops?

Usage (from the code folder):   python check_low_crossings.py <results dir> [n_processes]          (28 processes: about 8 min)

reliability.boundary returns the lowest destabilising crossing above 1.5 times the divergence boundary and takes the interval below it as
stable.  This fails if another pair of exponents has already become unstable at a smaller gain, possibly at Kp < 0.  Here the number of
unstable exponents just above the divergence boundary, N = 1 + (all signed crossings below it, negative gains included), is computed for
all 600 guideway samples at V/Vc = 1.25 and, at 0.3 and 0.8, for the N_SUB samples each with the lowest damping and the softest supports,
for five vehicles (nominal, C and M displaced by -1.5 and +1.5) and for all rows: the small gains Kd = 0.3-2.0e4 V s/m and the rows
of the reliability analysis.  N must be 0 wherever a boundary is used.  Output: check_low_crossings[_TAG].npz and .txt.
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

SPEED = {"v030": 0.3, "v080": 0.8, "v125": 1.25}
VEH = ((0, 0, 0, 0), (0, -1.5, 0, 0), (0, 1.5, 0, 0), (-1.5, 0, 0, 0), (1.5, 0, 0, 0))
N_SUB = 60


def one(a):
    case, i, f, rows = a
    import build_gamma_table as bg
    import prob_stability as ps
    import reliability as rl
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    fac = dict(zip([rv.name for rv in rl.GUIDEWAY], f))
    pg = replace(p0, **{k: getattr(p0, k) * x for k, x in fac.items() if k != "V"})
    tab = bg.build(pg, SPEED[case] * p0.Vc * fac["V"], n_interior=60, nfreq=12001)
    frac, V, out = tab["frac"], float(tab["V"]), []
    for u in VEH:
        pp = rl.vehicle_params(np.array(u, float), p0=pg)
        kdiv = pp.R * np.sqrt(pp.M * pp.g / pp.C)
        ev = ps.eig_sweep(pp, V, frac * 2.0 * np.pi * V / pp.L, tab["H"], tab["cp"], rows, int(tab["N"]), int(tab["cp_order"]), int(tab["gamma_order"]))
        for e in ev:
            cr = ps.crossings(ps.track_branches(e), frac)
            up = [c[0] for c in cr if c[1] > 0 and c[0] > 1.05 * kdiv]
            out.append((1 + sum(c[1] * c[2] for c in cr if c[0] < 1.05 * kdiv), min(up) if up else np.nan))
    return case, i, np.array(out).reshape(len(VEH), len(rows), 2)


def main(tmp, nproc=28):
    import pooled_tail_mis as pm
    import results
    from run_lowgain import ROWS, low_priority
    t0, jobs, D = time.time(), [], {}
    for case in SPEED:
        mis = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
        data = [np.load(results.path(tmp, "frontier_double_loop_v080", pm.sub_name(case, s))) for s in ("", "tailIS")]
        fac = np.vstack([d["factors"] for d in data])
        rows = np.append(ROWS, mis["KDF"])
        pick = np.arange(len(fac)) if case == "v125" else np.union1d(np.argsort(fac[:, 3])[:N_SUB], np.argsort(fac[:, 0])[:N_SUB])
        D[case] = (fac, rows, mis["weights"] / mis["weights"].sum(), pick)
        jobs += [(case, int(i), fac[i], rows) for i in pick]
    with Pool(nproc, initializer=low_priority) as pool:
        res = pool.map(one, jobs, chunksize=1)
    L, save = [], {}
    for case, (fac, rows, w, pick) in D.items():
        R = np.array([r[2] for r in res if r[0] == case])                                          # (sample, vehicle, row, [N, lowest crossing above])
        L.append("%s: %d guideway samples (ks %.2f-%.2f, zeta %.2f-%.2f), %d vehicles, %d rows" % (case, len(pick), fac[pick, 0].min(), fac[pick, 0].max(),
                                                                                                  fac[pick, 3].min(), fac[pick, 3].max(), len(VEH), len(rows)))
        for q, kd in enumerate(rows):
            bad = R[:, :, q, 0] != 0
            miss = bad & np.isfinite(R[:, :, q, 1])                                                # unstable from the start, but a boundary would be found
            if bad.any():
                L.append("   Kd=%.2fe4: unstable just above the divergence boundary for some of the vehicles on %d samples, weight %.1e; of these with a further "
                         "destabilising crossing above (would be taken as the boundary) %d, weight %.1e; ks %.2f-%.2f, zeta %.2f-%.2f"
                         % (kd / 1e4, bad.any(axis=1).sum(), w[pick[bad.any(axis=1)]].sum(), miss.any(axis=1).sum(), w[pick[miss.any(axis=1)]].sum(),
                            fac[pick[bad.any(axis=1)], 0].min(), fac[pick[bad.any(axis=1)], 0].max(), fac[pick[bad.any(axis=1)], 3].min(), fac[pick[bad.any(axis=1)], 3].max()))
        ok = ~(R[..., 0] != 0).any(axis=(0, 1))
        L.append("   N = 0 for all samples and vehicles on %d of %d rows" % (ok.sum(), len(rows)))
        save.update({"R_" + case: R, "pick_" + case: pick, "rows_" + case: rows})
    np.savez(results.path(tmp, "check_low_crossings"), **save)
    with open(results.path(tmp, "check_low_crossings").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 28)
