"""Why the FE boundary of two guideway samples with soft supports differs by a few per cent (V/Vc = 1.25, Kd = 0.9e5 V s/m).

Usage (from the code folder):   python check_soft_fe.py <results dir>          (6 processes, about 2 min)

check_tail_speeds.py finds differences of -3.4 % and +2.5 % for the governing samples 317 and 400 (ks 0.45 and 0.52), against at most
0.4 % for all others at this speed.  For both, the classifier boundary is recomputed with an adaptively refined Omega grid
(build_gamma_table.build_adaptive), and the FE Floquet multipliers are evaluated at 0.95, 1 and 1.05 times it with other numbers of
elements and time steps and other absorbing layers.  ln(rho) varies so little with the gain there that both boundaries move by per cents.
Output: check_soft_fe[_TAG].txt.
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

KD, REL = 0.9e5, np.array([0.95, 1.0, 1.05])
#        elements per span, time steps, absorbing layer: strength and start (fraction of the half ring)
FE = {400: [(4, 160, 40.0, 0.5), (4, 320, 40.0, 0.5), (4, 160, 20.0, 0.3), (4, 160, 80.0, 0.5), (6, 240, 40.0, 0.5)],
      317: [(4, 160, 40.0, 0.5), (4, 160, 20.0, 0.3), (6, 240, 40.0, 0.5)]}


def system(tmp, i):
    import check_pooled_direct as cp
    import reliability as rl
    from karel_hill import KarelParameters
    fac = dict(zip([rv.name for rv in rl.GUIDEWAY], cp.load(tmp, "v125")["fac"][i]))
    p0 = KarelParameters()
    pg = replace(p0, **{k: getattr(p0, k) * x for k, x in fac.items() if k != "V"})
    return p0, pg, fac, rl.vehicle_params(np.zeros(4), p0=pg)


def grid(a):
    tmp, i = a
    import build_gamma_table as bg
    import reliability as rl
    p0, pg, fac, pp = system(tmp, i)
    V = 1.25 * p0.Vc * fac["V"]
    return i, [rl.boundary(t, pp, np.array([KD]))[0][0] for t in (bg.build(pg, V, n_interior=60, nfreq=12001), bg.build_adaptive(pg, V))]


def fe(a):
    tmp, i, k0, (ne, nt, sp, start) = a
    import fe_floquet as ff
    p0, _, fac, pp = system(tmp, i)
    m, S, _ = ff.make_model(M=pp.M, R=pp.R, C=pp.C, gap=pp.gap, EI=pp.EI, rhoA=pp.rhoA, ks=pp.ks, zeta=pp.zeta, speed_ratio=1.25 * fac["V"],
                            speed_reference_vc=p0.Vc, elements_per_span=ne, sponge=sp, sponge_start=start)
    lr = np.log([ff.spectral_radius(m, S, r * k0, KD, nt) for r in REL])
    c = np.polyfit(REL - 1, lr, 1)
    return i, (ne, nt, sp, start), lr, -c[1] / c[0]


def main(tmp):
    from run_lowgain import low_priority
    import results
    t0, L = time.time(), []
    with Pool(6, initializer=low_priority) as p:
        K = dict(p.map(grid, [(tmp, i) for i in FE], chunksize=1))
        out = p.map(fe, [(tmp, i, K[i][1], s) for i in FE for s in FE[i]], chunksize=1)
    for i in FE:
        L.append("sample %d: classifier boundary %.4g V/m, with the refined Omega grid %.4g V/m (%+.2f %%)" % (i, *K[i], 100 * (K[i][1] / K[i][0] - 1)))
        r = [o for o in out if o[0] == i]
        for _, s, lr, d in r:
            L.append("   FE with %d elements, %d steps, absorbing layer %.0f from %.1f: ln rho at 0.95, 1, 1.05 times the refined boundary %s; FE boundary %+.2f %%"
                     % (*s, " ".join("%+.6f" % x for x in lr), 100 * d))
        d = np.array([o[3] for o in r])
        L.append("   FE boundary %+.1f to %+.1f %% (largest shift from the first setting %.1f %%); largest |ln rho| at the refined boundary %.1e; largest change of ln rho over 10 %% of gain %.1e"
                 % (100 * d.min(), 100 * d.max(), 100 * np.abs(d - d[0]).max(), max(abs(o[2][1]) for o in r), max(o[2][2] - o[2][0] for o in r)))
    with open(results.path(tmp, "check_soft_fe").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1])
