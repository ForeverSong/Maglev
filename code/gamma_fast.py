"""Fast tabulation of the beam compliances gamma_l(Omega + k omega1): same integrals as KarelHillSolver._gamma_array (Eqs. A12-A14 of the
published model), evaluated for all k and l together, on a frequency grid that is refined at low frequencies.

With kappa = (w - Omega) / V the factors of the integrand depend on k and l only through a_j = 1 / ((kappa - 2 pi j / L)^4 - beta^4):
    gamma_l(Omega + k omega1) = 1/(2 pi V) int [delta_l0 a_k - a_k a_{k+l} c(w)] / EI(w) dw,     c = 1 / (EI L) / (1/ks(w) + S(w)),
because the sum S over the supports is periodic in kappa.  One matrix product per Omega replaces (2N+1)(2G+1) quadratures.
The two terms are added before the integration, which removes the singularity they have in common.

Grid: w = s sinh(u) with equal steps in u, so that the spacing grows in proportion to w; it resolves the weakly damped cut-off frequency of
a guideway on soft supports, where the uniform grid of 12001 points (about 0.6 rad/s) is too coarse.  uniform = nfreq gives the grid of
KarelHillSolver.

Usage (check against KarelHillSolver and convergence of the refined grid, about 1 min):   python gamma_fast.py <results dir>
"""
from __future__ import annotations
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

SCALE, STEP = 4.0, 1.0e-3                                # s (rad/s) and step in u


def grid(p, V, uniform=0, scale=SCALE, step=STEP):
    """Frequencies and weights; the largest frequency is that of KarelHillSolver."""
    wmax = max(2500.0, 35.0 * 2.0 * np.pi * V / p.L)
    if uniform:
        n = uniform + uniform % 2
        h = 2.0 * wmax / n
        w = -wmax + h * (np.arange(n) + 0.5)
        wt = np.full(n, h)
        wt[[0, -1]] *= 0.5                               # trapezoidal rule between the first and the last point, as in the original
        return w, wt
    um = np.arcsinh(wmax / scale)
    n = 2 * int(np.ceil(um / step))
    h = 2.0 * um / n
    u = -um + h * (np.arange(n) + 0.5)
    return scale * np.sinh(u), h * scale * np.cosh(u)


class Table:
    """Quantities that do not depend on Omega."""

    def __init__(self, p, V, **kw):
        self.p, self.V = p, V
        w, wt = grid(p, V, **kw)
        self.w = w
        d = 1.0 + 1j * w * p.zeta
        self.EI, self.k = p.EI * d, p.ks * (1.0 + 1j * w * p.zeta * getattr(p, "zs", 1.0))
        self.b4 = p.rhoA * w ** 2 / self.EI
        self.b = self.b4 ** 0.25
        bL = self.b * p.L
        self.sn, self.cs, self.sh, self.ch = np.sin(bL), np.cos(bL), np.sinh(bL), np.cosh(bL)
        self.wt = wt / (2.0 * np.pi * V) / self.EI

    def gamma(self, Omega, kmax, G):
        """gamma_l(Omega + k omega1), shape (2 kmax + 1, 2 G + 1)."""
        p = self.p
        kap = (self.w - Omega) / self.V
        j = np.arange(-kmax - G, kmax + G + 1)
        a = 1.0 / ((kap[None, :] - (2.0 * np.pi / p.L) * j[:, None]) ** 4 - self.b4)
        cq = np.cos(kap * p.L)
        S = (self.sn / (self.cs - cq) - self.sh / (self.ch - cq)) / (4.0 * self.EI * self.b ** 3)       # 1 / kbR
        c = 1.0 / (self.EI * p.L) / (1.0 / self.k + S)
        mid = kmax + G
        out = np.empty((2 * kmax + 1, 2 * G + 1), dtype=complex)
        full = (a[mid - kmax:mid + kmax + 1] * (self.wt * c)) @ a.T                                     # (k, j)
        for i, k in enumerate(range(-kmax, kmax + 1)):
            out[i] = -full[i, mid + k - G:mid + k + G + 1]
            out[i, G] = np.sum(self.wt * a[mid + k] * (1.0 - c * a[mid + k]))
        return out


def build(p, V, frac=None, n_interior=60, N=5, cp_order=9, gamma_order=16, **kw):
    """Table as build_gamma_table.build; frac: values of Omega/omega1 (default prob_stability.omega_fractions)."""
    import prob_stability as ps
    frac = ps.omega_fractions(n_interior) if frac is None else np.asarray(frac)
    G = max(gamma_order, cp_order + N + 2)
    t, om1 = Table(p, V, **kw), 2.0 * np.pi * V / p.L
    H = np.array([t.gamma(f * om1, N, G) for f in frac])
    return dict(H=H, cp=t.gamma(0.0, 0, cp_order)[0], frac=frac, V=float(V), speed_ratio=float(V / p.Vc), N=N, gamma_order=G, cp_order=cp_order,
                EI=p.EI, rhoA=p.rhoA, ks=p.ks, L=p.L, zeta=p.zeta, Vc=p.Vc)


VACUUM = (284.0 / 472.0) ** 4                            # support stiffness left by the pre-stress: critical speed 472 -> 284 m/s


def tube_parameters(**kw):
    """KarelParameters with zs, the ratio of the damping time of the supports to that of the beam."""
    from dataclasses import make_dataclass
    from karel_hill import KarelParameters
    return make_dataclass("TubeParameters", [("zs", float, 1.0)], bases=(KarelParameters,))(**kw)


def tube(zeta=33498.0 / 9.82e7, vacuum=None):
    """Equivalent beam of a steel Hyperloop tube (Huber 2024, Table 3.1 and Appendix D: radius 1.25 m, wall 16 mm, span 16 m; bending stiffness
    times 0.9 and foundation stiffness times 6.7e-3 to match the shell); zeta: ratio of the damping to the stiffness of the foundation.

    vacuum: fraction of the support stiffness that the circumferential pre-stress leaves (default: 1, or VACUUM if RESS_TUBE=vacuum).  The
    compression softens the ovalisation of the wall, which the support stiffness of the equivalent beam represents: ring theory gives
    1 - p0 / p_cr with p_cr = 3 D / R^3, i.e. 0.16 for 1 atm, and the critical speeds of the shell (458 and 284 m/s) 0.15.  The factor used puts the
    critical speed of the beam at 284 m/s.  The pre-stress adds no damping and removes none, so that zs = 1 / vacuum."""
    if os.environ.get("RESS_TUBE", "").startswith("shell"):            # tube with the deformation of its cross-section, wall thickness in mm
        import tube_shell as ts
        return ts.tube(h=1e-3 * float(os.environ["RESS_TUBE"][5:]))
    if vacuum is None:
        vacuum = VACUUM if os.environ.get("RESS_TUBE", "") == "vacuum" else 1.0
    R, r = 1.25, 1.25 - 0.016
    return tube_parameters(zs=1.0 / vacuum, EI=0.9 * 210e9 * np.pi / 4 * (R ** 4 - r ** 4), rhoA=7850.0 * np.pi * (R ** 2 - r ** 2), ks=vacuum * 6.7e-3 * 9.82e7 * 16.0, zeta=zeta)


def check(a):
    """One comparison: largest relative difference of H and cp, and of the boundary positions on some rows."""
    import time
    name, sp, soft, kw = a
    from dataclasses import replace
    from karel_hill import KarelParameters
    import build_gamma_table as bg
    import two_mass as tm
    p = tube() if name == "tube" else KarelParameters()
    p = replace(p, ks=p.ks * soft, zeta=p.zeta * soft)
    V = sp / 3.6 if name == "tube" else sp * p.Vc
    rows, anchor = (np.array([1.0, 2.0, 3.0, 4.0, 5.0, 8.0]) * 1e4, 1e4) if name == "tube" else (np.array([1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0]) * 1e5, 2e5)
    t0 = time.time()
    T = build(p, V, **{k: v for k, v in kw.items() if k != "old"})
    t1 = time.time()
    R = bg.build(p, V, n_interior=60, nfreq=kw["old"]) if "old" in kw else build(p, V, step=2.5e-4, scale=2.0)
    t2 = time.time()
    k = ((T["frac"][:, None] + np.arange(-5, 6)) ** 2)[:, :, None]
    e = np.abs((T["H"] - R["H"]) * k).max() / np.abs(R["H"] * k).max()
    ec = np.abs(T["cp"] - R["cp"]).max() / np.abs(R["cp"]).max()
    x, y = (tm.windows(p, t, rows, anchor, None)[1] for t in (T, R))
    return "%-9s %6g, ks and zeta x %.2f, %-32s: H %.1e, cp %.1e, boundary %.1e | table %.1f s, reference %.1f s" % (
        name, sp, soft, kw, e, ec, np.nanmax(np.abs(np.where(np.isfinite(y), x / y, 1.0) - 1)), t1 - t0, t2 - t1)


def main(tmp, nproc=16):
    from multiprocessing import Pool
    J = [("reference", v, 1.0, dict(uniform=12001, old=12001)) for v in (0.3, 0.8)] + [("tube", 1000, 1.0, dict(uniform=12001, old=12001))]       # same grid
    J += [("reference", v, 1.0, dict(old=12001)) for v in (0.15, 0.3, 0.8)]                                                                       # new against original grid
    J += [(n, v, s, {}) for n, v in (("reference", 0.1), ("reference", 0.3), ("reference", 0.8), ("tube", 300), ("tube", 1000)) for s in (0.4, 1.0)]   # against a fine grid
    with Pool(nproc) as pool:
        L = pool.map(check, J, chunksize=1)
    with open(os.path.join(tmp, "check_gamma_fast.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
