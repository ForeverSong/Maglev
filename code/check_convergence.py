"""Convergence of the Hill stability boundary with respect to numerical settings.

Usage:  python check_convergence.py <results dir> [V/Vc]

The first destabilising boundary Kp*(Kd) on the 12 Kd rows of the gain grid is
recomputed for
  base      : nfreq 24002, wmax_factor 35, N = 5, 120 interior Omega points
  nfreq x2  : nfreq 48002
  wmax x2   : wmax_factor 70 with nfreq 48002 (same frequency resolution)
  N = 7     : seven harmonics on each side
  Omega x2  : 240 interior Omega points
and written to convergence_boundary_v<ratio>.csv.
"""
import sys, os, time
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import prob_stability as ps
from karel_hill import KarelParameters, KarelHillSolver

KD = 2.5e4 + 5.0e4 * np.arange(12)


def boundary(p, V, N, nfreq, wmax_factor, n_interior, cp_order=9, gamma_order=16):
    sol = KarelHillSolver(p, N=N, cp_order=cp_order, gamma_order=gamma_order, nfreq=nfreq,
                          wmax_factor=wmax_factor, gamma_backend="grid")
    frac = ps.omega_fractions(n_interior)
    om1 = 2.0 * np.pi * V / p.L
    H, cp = ps.gamma_table(sol, V, frac * om1)
    ev = ps.eig_sweep(p, V, frac * om1, H, cp, KD, N, sol.cp_order, sol.gamma_order)
    kdiv = p.R * np.sqrt(p.M * p.g / p.C)
    out = []
    for j in range(len(KD)):
        cr = ps.crossings(ps.track_branches(ev[j]), frac)
        out.append(min([c[0] for c in cr if c[1] > 0 and c[0] > 1.5 * kdiv], default=np.nan))
    return np.array(out)


def main(tmp, ratio=0.8):
    p = KarelParameters()
    V = ratio * p.Vc
    cases = [("base", 5, 24002, 35.0, 120), ("nfreq_x2", 5, 48002, 35.0, 120), ("wmax_x2", 5, 48002, 70.0, 120),
             ("N7", 7, 24002, 35.0, 120), ("omega_x2", 5, 24002, 35.0, 240)]
    res = {}
    t0 = time.time()
    for name, N, nf, wf, ni in cases:
        res[name] = boundary(p, V, N, nf, wf, ni)
        print("%-9s %s  (%.0f s)" % (name, " ".join("%.3f" % (x / 1e6) for x in res[name]), time.time() - t0), flush=True)
    base = res["base"]
    for name in res:
        if name != "base":
            rel = np.abs(res[name] - base) / base
            print("%-9s max rel change vs base = %.2e, median = %.2e" % (name, np.nanmax(rel), np.nanmedian(rel)))
    out = os.path.join(tmp, "convergence_boundary_v%03d.csv" % round(100 * ratio))
    np.savetxt(out, np.column_stack([KD] + [res[n] for n, *_ in cases]), delimiter=",",
               header="Kd," + ",".join(n for n, *_ in cases), comments="")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.8)
