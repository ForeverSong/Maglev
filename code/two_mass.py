"""Vehicle with a secondary suspension: levitation frame (mass m1, carries the magnet) and cabin (mass M - m1).

    m1 z1'' = -F + k2 (z2 - z1) + c2 (z2' - z1'),      (M - m1) z2'' = -k2 (z2 - z1) - c2 (z2' - z1')
For a harmonic exp(i w t) the magnet force is w^2 m(w) z1 with the dynamic mass
    m(w) = m1 + m2 (k2 + i w c2) / (k2 + i w c2 - w^2 m2),      m2 = M - m1,
which replaces M in the inertia terms of the Hill formulation (argument dyn of actuator.py); the static load remains M g.  The random
mass M is the payload and changes the cabin only: m1, k2 and c2 keep their nominal values.

CONFIGS: share of the levitation frame in the nominal mass, natural frequency (Hz) and damping ratio of the cabin on a fixed frame:
  0  750 kg of 2750 kg, 150 kN/m, 3 kN s/m  (Ni et al. 2026, Table 1)
  1  300 kg of 800 kg, 14 kN/m, 0.58 kN s/m  (Chen et al. 2024, Section on the maglev example)
  2  heavy frame: share 0.5, 1 Hz, 0.10 (upper bound assumed for a pod with a short cabin)
"""
import numpy as np

import prob_stability as ps


def _config(m2, m1, k, c):
    return m1 / (m1 + m2), np.sqrt(k / m2) / (2 * np.pi), c / (2 * np.sqrt(k * m2))


CONFIGS = (_config(2000.0, 750.0, 150e3, 3.0e3), _config(500.0, 300.0, 14e3, 580.0), (0.5, 1.0, 0.10))
# frequencies (in units of the cabin frequency) added to the grid of Omega, dense around the resonance of m(w)
FINE = np.array([0.3, 0.45, 0.6, 0.7, 0.78, 0.84, 0.88, 0.91, 0.94, 0.97, 1.0, 1.03, 1.06, 1.09, 1.13, 1.18, 1.25, 1.35, 1.5, 1.7, 2.0, 2.4, 3.0])


class Dyn:
    """Dynamic mass m(w) of configuration (share, f2, zeta2) for the nominal vehicle mass M0."""

    def __init__(self, cfg, M0):
        share, f2, z2 = cfg
        m2 = (1.0 - share) * M0
        self.m1, self.k2, self.c2 = share * M0, m2 * (2 * np.pi * f2) ** 2, 2 * z2 * m2 * 2 * np.pi * f2

    def __call__(self, w, M):
        m2, s = M - self.m1, self.k2 + 1j * np.asarray(w) * self.c2
        return self.m1 + m2 * s / (s - np.asarray(w) ** 2 * m2)


def fractions(V, L, configs=CONFIGS, n_interior=60):
    """Omega/omega1 for all configurations together and, per configuration, the mask of the samples it uses."""
    base = ps.omega_fractions(n_interior)
    extra = [np.array([f for f in FINE * cfg[1] * L / V if 3.0e-3 < f < 0.49]) for cfg in configs]
    fr = np.unique(np.concatenate([base] + extra))
    return fr, [np.isin(fr, np.concatenate([base, e])) for e in extra]


def table(p, V, configs=CONFIGS, n_interior=60, nfreq=12001):
    """Compliance table on the refined grid; as build_gamma_table.build."""
    import build_gamma_table as bg
    from karel_hill import KarelHillSolver
    sol = KarelHillSolver(p, N=bg.N_HARM, cp_order=bg.CP_ORDER, gamma_order=bg.GAMMA_ORDER, nfreq=nfreq, gamma_backend="grid")
    fr, masks = fractions(V, p.L, configs, n_interior)
    H, cp = ps.gamma_table(sol, V, fr * 2.0 * np.pi * V / p.L)
    return dict(H=H, cp=cp, frac=fr, V=float(V), N=sol.N, gamma_order=sol.gamma_order, cp_order=sol.cp_order), masks


def select(tab, mask):
    return dict(tab, H=tab["H"][mask], frac=tab["frac"][mask])


def windows(pp, tab, rows, anchor, dyn, tau=0.0, kind="lag", ref=1.05):
    """First stable interval in Kp, frequency at its upper end and row reference for every row (as run_actuator.windows)."""
    import actuator as ac
    kref = ref * (1.0 if kind == "current" else pp.R) * np.sqrt(pp.M * pp.g / pp.C)
    cr = ac.rows(tab, pp, np.append(rows, anchor), tau, kind, dyn)
    at = [1 + sum(c[1] * c[2] for c in x if c[0] < kref) for x in cr]                      # counts at the reference gain with N_0 = 1
    col = ac.column(tab, pp, kref, tau, kind, dyn)

    def cum(kd):
        return sum(c[1] * c[2] for c in col if c[0] < kd)

    n0 = np.array([1 + at[-1] + cum(kd) - cum(anchor) - at[j] for j, kd in enumerate(rows)])
    w = np.array([ac.window(x, None, n) for x, n in zip(cr[:-1], n0)])
    return w[:, 0], w[:, 1], w[:, 2], n0
