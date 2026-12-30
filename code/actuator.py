"""Classifier with a first-order amplifier lag or a pure time delay in the control voltage.

The control voltage deviation Kp D + Kd dD/dt acts on the coil through a filter h: every harmonic exp(i w t) of the gap
deviation D is multiplied by h(w) = 1 / (1 + i w tau) (amplifier of bandwidth 1/tau) or exp(-i w tau) (delay tau).  In the
Hill formulation of prob_stability.eig_sweep only the two control terms change: the harmonic (Omega + k omega1) of the
vehicle displacement and the harmonic (Omega + (k + l) omega1) of the guideway deflection at the contact point receive
their own factor h.  tau = 0 gives eig_sweep.  The problem stays linear in Kp, so that crossings, counts and boundary
position are obtained with the functions of prob_stability.  Checked against finite-element Floquet multipliers with the
amplifier as an additional state (check_actuator.py).

kind = "current": the controller sets a current command I_c = Kp D + Kd dD/dt (gains in A/m and A s/m) and an inner loop makes the
current follow it, tau dI/dt = I_c - I.  The voltage equation, and with it R, drops out.  On a rigid guideway the gains are stable for
I0/gap < Kp < Kd/tau.

kc: feedback of the current deviation with the gain kc (ohm) in addition to the voltage law of the gap.

dyn(w, M): dynamic mass of the vehicle at the frequencies w instead of the constant M (two_mass.py); the static load stays M g.
"""
from __future__ import annotations
import math
import numpy as np
import prob_stability as ps


def h(w, tau, kind="lag"):
    return np.exp(-1j * w * tau) if kind == "delay" else 1.0 / (1.0 + 1j * w * tau)


def matrices(pp, V, Omegas, Htab, cp, N, cp_order, gamma_order, tau, kind, dyn=None, kc=0.0):
    """Matrices of (E+A3) A1^{-1} P z - T z = Kp R4 z + Kd S4 z with the filter h in R4 and S4."""
    inds, linds = np.arange(-N, N + 1), np.arange(-gamma_order, gamma_order + 1)
    nm, om1 = len(inds), 2.0 * np.pi * V / pp.L
    F, rmax, f6c, _ = ps.steady_coeffs(pp, V, cp, cp_order, N, gamma_order)
    if kind == "current":                                       # I = h (Kp D + Kd dD/dt): f4 = 1, f3 = f5 = f6 = 0, no d/dt
        F = dict(F)
        F[4] = (np.arange(-rmax, rmax + 1) == 0).astype(complex)
        F[3] = F[5] = F[6] = np.zeros(2 * rmax + 1, dtype=complex)
        f6c = 0.0
    nk = inds[:, None] - inds[None, :]
    A = {j: F[j][nk + rmax] for j in range(1, 7)}
    r = inds[:, None, None] - inds[None, :, None] - linds[None, None, :]
    valid = (r >= -rmax) & (r <= rmax)
    idx = np.clip(r + rmax, 0, 2 * rmax)
    Ftab = {j: F[j][idx] * valid for j in (2, 4, 5, 6)}
    bar = Omegas[:, None] + inds[None, :] * om1                 # frequency of the vehicle harmonics
    mass = pp.M if dyn is None else dyn(bar, pp.M)              # dynamic mass seen by the magnet, two_mass.py
    fac = (bar ** 2 * mass)[:, :, None] * Htab
    wkl = bar[:, :, None] + linds[None, None, :] * om1          # frequency of the guideway deflection at the contact point
    hz, hw = h(bar, tau, kind), h(wkl, tau, kind)
    B2, B5 = (np.einsum("wkl,nkl->wnk", fac, Ftab[j]) for j in (2, 5))
    B4 = np.einsum("wkl,nkl->wnk", fac * hw, Ftab[4])
    C4 = np.einsum("wkl,nkl->wnk", 1j * fac * wkl * hw, Ftab[4])
    C6 = np.einsum("wkl,nkl->wnk", 1j * fac * wkl, Ftab[6])
    W, ii = len(Omegas), np.arange(nm)
    E, D = np.zeros((W, nm, nm), dtype=complex), np.zeros((W, nm, nm), dtype=complex)
    E[:, ii, ii] = 1.0 if kind == "current" else 1j * bar
    D[:, ii, ii] = bar ** 2 * mass
    EA3 = E + A[3]
    if kc:                                                      # current feedback: the voltage contains -kc (I - Iss), filtered by h
        EA3 = EA3 + kc * A[4] * hz[:, None, :]
    A1b = np.broadcast_to(A[1], (W, nm, nm))
    P = D + A[2] - B2
    R4 = A[4] * hz[:, None, :] - B4
    S4 = A[4] * (1j * bar * hz)[:, None, :] - C4
    T = -(A[5] - B5) + f6c * E - C6
    return EA3, A[1], A1b, P, R4, S4, T


def eig_sweep(pp, V, Omegas, Htab, cp, Kd_list, N, cp_order, gamma_order, tau=0.0, kind="lag", dyn=None):
    """Complex Kp eigenvalues, shape (nKd, nOmega, 2N+1); as prob_stability.eig_sweep with the filter h."""
    EA3, A1, A1b, P, R4, S4, T = matrices(pp, V, Omegas, Htab, cp, N, cp_order, gamma_order, tau, kind, dyn)
    W, nm = P.shape[:2]
    out = np.empty((len(Kd_list), W, nm), dtype=complex)
    for q, Kd in enumerate(Kd_list):
        X = np.linalg.solve(EA3, Kd * S4 + T)
        out[q] = np.linalg.eigvals(np.linalg.solve(R4, EA3 @ np.linalg.solve(A1b, P - A1 @ X)))
    return out


def column(tab, pp, Kp, tau=0.0, kind="lag", dyn=None):
    """Signed crossings (Kd, c, m, Omega/omega1) along the column Kp; as prob_stability.eig_sweep_kd with the filter h."""
    frac, V = tab["frac"], float(tab["V"])
    EA3, _, A1b, P, R4, S4, T = matrices(pp, V, frac * 2.0 * np.pi * V / pp.L, tab["H"], tab["cp"], int(tab["N"]), int(tab["cp_order"]),
                                         int(tab["gamma_order"]), tau, kind, dyn)
    ev = np.linalg.eigvals(np.linalg.solve(S4, EA3 @ np.linalg.solve(A1b, P) - T - Kp * R4))
    return ps.crossings(ps.track_branches(ev), frac)


def rows(tab, pp, kd_values, tau=0.0, kind="lag", dyn=None):
    """Signed crossings (Kp, c, m, Omega/omega1) of every row."""
    frac, V = tab["frac"], float(tab["V"])
    ev = eig_sweep(pp, V, frac * 2.0 * np.pi * V / pp.L, tab["H"], tab["cp"], np.atleast_1d(kd_values), int(tab["N"]),
                   int(tab["cp_order"]), int(tab["gamma_order"]), tau, kind, dyn)
    return [ps.crossings(ps.track_branches(e), frac) for e in ev]


def window(cr, kdiv=None, n0=1):
    """First stable interval (lo, hi, Omega*/omega1 at hi) at Kp > 0 of a row with the count n0 below all crossings; nan if there is none."""
    n, lo = n0 + sum(c[1] * c[2] for c in cr if c[0] <= 0), math.nan
    if n == 0:
        lo = 0.0
    for c in cr:
        if c[0] <= 0:
            continue
        m = n + c[1] * c[2]
        if n != 0 and m == 0 and math.isnan(lo):
            lo = c[0]
        elif n == 0 and m > 0:
            return lo, c[0], c[3]
        n = m
    return lo, (math.inf if n == 0 else math.nan), math.nan
