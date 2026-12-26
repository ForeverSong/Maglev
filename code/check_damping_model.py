"""Effect of the way in which the guideway damping is introduced: comparison with the digitised boundary of van Leijden et al. (2026)
and sensitivity of the boundary to the damping model.  Nominal parameters.

Usage (from the code folder):   python check_damping_model.py <results dir> [n_processes]            (two to three minutes with 8 processes)

Variants of the complex stiffnesses EI (1 + i dE) and ks (1 + i dk), w = beam-fixed frequency, W = frequency in the moving frame:
  both       dE = dk = zeta w      (this paper)
  EI only    dE = zeta w, dk = 0   (supports undamped)
  ks only    dE = 0, dk = zeta w
  moving     dE = dk = zeta W      (damping evaluated at the frequency in the moving frame)
  hysteretic dE = dk = sign(w) zeta w_c, frequency-independent loss factor equal to that of 'both' at the cut-on frequency
             w_c = sqrt(ks / (L rho A)) of the guideway on its supports
Part 1: for every digitised point, relative distance in Kp to the nearest crossing on its Kd row, on the parts where the boundary of
the paper differs from the published one and on the others.  Part 2: boundary Kp* on a few rows and its elasticity with respect to zeta
for 'both' and 'hysteretic'.
Output: check_damping_model.txt.
"""
import csv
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
from karel_hill import KarelHillSolver, KarelParameters  # noqa: E402

VARIANTS = ("both", "EI only", "ks only", "moving", "hysteretic")
SPEEDS = {"a": 0.3, "b": 0.8, "c": 1.25}
ROWS = {0.3: (2.0e5, 2.2e5, 2.4e5), 0.8: (2.4e5, 3.2e5, 5.3e5, 5.8e5), 1.25: (1.5e5, 2.2e5, 3.0e5)}


class Solver(KarelHillSolver):
    """KarelHillSolver with other damping laws (same expressions of Appendix A of the published paper)."""
    variant = "both"

    def _gamma_array(self, bar_omega, V, p_indices):
        pp, om1 = self.p, 2.0 * np.pi * V / self.p.L
        p_indices = np.asarray(list(p_indices), dtype=int)
        w = self._frequency_grid(V)
        wc = np.sqrt(pp.ks / pp.L / pp.rhoA)
        d = {"moving": pp.zeta * bar_omega * np.ones_like(w), "hysteretic": pp.zeta * wc * np.sign(w)}.get(self.variant, pp.zeta * w)
        if self.variant == "moving" and bar_omega == 0:                    # static load in the moving frame: a trace of damping keeps the poles off the axis
            d = pp.zeta * 1e-2 * w
        EI = pp.EI * (1 + 1j * (0 * d if self.variant == "ks only" else d))
        ks = pp.ks * (1 + 1j * (0 * d if self.variant == "EI only" else d))
        k0 = (w - bar_omega) / V
        b4 = pp.rhoA * w ** 2 / EI
        b = np.power(b4.astype(complex), 0.25)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            den = np.sin(b * pp.L) / (np.cos(b * pp.L) - np.cos(k0 * pp.L)) - np.sinh(b * pp.L) / (np.cosh(b * pp.L) - np.cos(k0 * pp.L))
            R = 4.0 * EI * b ** 3 / den
            alpha = ks * R / (ks + R) / (EI * V * (k0 ** 4 - b4))
            chi = 1.0 / (2.0 * np.pi * EI * V * (k0 ** 4 - b4))
            k = (w[:, None] - bar_omega - p_indices[None, :] * om1) / V
            eta = alpha[:, None] / (2.0 * np.pi * EI[:, None] * pp.L * (k ** 4 - b4[:, None]))
        out = -np.array([self._complex_trapz(eta[:, j], w) for j in range(len(p_indices))])
        for j in np.where(p_indices == 0)[0]:
            out[j] = self._complex_trapz(chi - eta[:, j], w)
        return out


def table(variant, speed, zf=1.0):
    import prob_stability as ps
    import build_gamma_table as bg
    p = KarelParameters()
    V = speed * p.Vc
    s = Solver(replace(p, zeta=p.zeta * zf), N=bg.N_HARM, cp_order=bg.CP_ORDER, gamma_order=bg.GAMMA_ORDER, nfreq=12001, gamma_backend="grid")
    s.variant = variant
    frac = ps.omega_fractions(60)
    H, cp = ps.gamma_table(s, V, frac * 2.0 * np.pi * V / p.L)
    return dict(H=H, cp=cp, frac=frac, V=V, N=s.N, cp_order=s.cp_order, gamma_order=s.gamma_order)


def one(a):
    variant, panel, zf, pts = a
    import reliability as rl
    import prob_stability as ps
    speed, p = SPEEDS[panel], KarelParameters()
    tab = table(variant, speed, zf)
    k, _ = rl.boundary(tab, p, ROWS[speed])
    dist = []
    if zf == 1.0:
        ev = ps.eig_sweep(p, tab["V"], tab["frac"] * 2 * np.pi * tab["V"] / p.L, tab["H"], tab["cp"], pts[:, 1], tab["N"], tab["cp_order"], tab["gamma_order"])
        for e, (kp, _) in zip(ev, pts):
            c = np.array([x[0] for x in ps.crossings(ps.track_branches(e), tab["frac"])])
            c = c[c > 1e6]
            dist.append(np.nan if not len(c) else (c[np.argmin(abs(c - kp))] / kp - 1))
    return k, np.array(dist)


def region(panel, kp, kd):
    """Parts on which the boundary of the paper differs from the published one."""
    if panel == "a":
        return kd >= 1.7e5
    if panel == "b":
        return kd >= 4.4e5
    return (kd >= 3.3e5) & (kp > 3.0e7)


def main(tmp, nproc=8):
    t0 = time.time()
    pts = {q: [] for q in SPEEDS}
    with open(os.path.join(tmp, "Karel_hr.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            pts[r["panel"].strip("()")].append((float(r["Kp_V_per_m"]), float(r["Kd_Vs_per_m"])))
    for q in pts:
        x = np.array(sorted(pts[q], key=lambda y: y[1]))
        pts[q] = x[np.unique(np.linspace(0, len(x) - 1, 160).astype(int))]
    jobs = [(v, q, 1.0, pts[q]) for v in VARIANTS for q in SPEEDS] + [(v, q, 1.2, None) for v in ("both", "hysteretic") for q in SPEEDS]
    with Pool(nproc) as pool:
        res = dict(zip([j[:3] for j in jobs], pool.map(one, jobs, chunksize=1)))
    L = ["relative distance in Kp (%) from the digitised points to the nearest crossing: median [5 %, 95 %] of the signed values; differing parts | other parts (median absolute value)"]
    for v in VARIANTS:
        s = []
        for q, sp in SPEEDS.items():
            d, m = 100 * res[(v, q, 1.0)][1], region(q, *pts[q].T)
            s.append("V/Vc %g: %+.1f [%+.1f, %+.1f] (n=%d) | %.1f" % (sp, np.nanmedian(d[m]), *np.nanquantile(d[m], [0.05, 0.95]), m.sum(), np.nanmedian(abs(d[~m]))))
        L.append("  %-10s %s" % (v, "; ".join(s)))
    L.append("boundary Kp* (1e7 V/m), change against 'both', and elasticity with respect to zeta (from +20 %)")
    for q, sp in SPEEDS.items():
        b = res[("both", q, 1.0)][0]
        L.append("  V/Vc %g, rows %s: both %s" % (sp, " ".join("%.1f" % (x / 1e5) for x in ROWS[sp]), " ".join("%.3f" % (x / 1e7) for x in b)))
        for v in VARIANTS[1:]:
            L.append("     %-10s %s %%" % (v, " ".join("%+.1f" % x for x in 100 * (res[(v, q, 1.0)][0] / b - 1))))
        for v in ("both", "hysteretic"):
            L.append("     elasticity, %-10s %s" % (v, " ".join("%+.2f" % x for x in np.log(res[(v, q, 1.2)][0] / res[(v, q, 1.0)][0]) / np.log(1.2))))
    with open(os.path.join(tmp, "check_damping_model.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
