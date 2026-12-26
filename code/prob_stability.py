"""Fast stability classifier on the Kp-Kd plane: assembly of the Hill determinant, branch tracking and signed count of crossings.

Built on top of ``Coding/karel_hill.py`` (not modified).  For one speed and one
set of guideway parameters the beam compliances gamma_p are tabulated once;
vehicle / electrical parameters (M, R, C, gap) can then be re-sampled cheaply.

Stability at a gain point is decided by D-decomposition with signed crossings:
for a fixed Kd the real Kp eigenvalues of Eq. (54) are located on
Omega in [0, omega1/2]; each crossing carries
  c = sign(d Im(Kp)/d Omega)   (+1: a Floquet exponent enters the unstable
                                half-plane when Kp increases),
  m = 2 for 0 < Omega < omega1/2 (conjugate pair), m = 1 at Omega = 0, omega1/2.
The number of unstable exponents is N_u(Kp) = N_left + sum_{Kp* < Kp} c*m.
"""
from __future__ import annotations
import math
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None


def omega_fractions(n_interior: int = 160, eps: float = 1.0e-3) -> np.ndarray:
    """Omega/omega1 samples: two points near 0, interior points, and exactly 1/2."""
    x = np.linspace(0.0, 0.5, n_interior + 2)[1:-1]
    x = x[x > 3.0 * eps]
    return np.concatenate(([eps, 2.0 * eps], x, [0.5]))


def gamma_table(solver, V: float, Omegas: np.ndarray, progress=None):
    """gamma_l(Omega + k*omega1) for k=-N..N, l=-gamma_order..gamma_order, plus c_p."""
    N = solver.N
    inds = np.arange(-N, N + 1)
    om1 = 2.0 * np.pi * V / solver.p.L
    linds = np.arange(-solver.gamma_order, solver.gamma_order + 1)
    H = np.empty((len(Omegas), len(inds), len(linds)), dtype=complex)
    for w, Om in enumerate(Omegas):
        for kk, k in enumerate(inds):
            H[w, kk] = solver._gamma_array(float(Om + k * om1), float(V), linds)
        if progress is not None and (w % 20 == 0):
            progress(w, len(Omegas))
    cp_idx = np.arange(-solver.cp_order, solver.cp_order + 1)
    cp = solver._gamma_array(0.0, float(V), cp_idx)
    return H, cp


def steady_coeffs(pp, V: float, cp: np.ndarray, cp_order: int, N: int, gamma_order: int):
    """Fourier coefficients of f1..f6 (same formulas as KarelHillSolver._steady_fourier)."""
    cp_idx = np.arange(-cp_order, cp_order + 1)
    om1 = 2.0 * np.pi * V / pp.L
    ntime = max(4096, 16 * (2 * cp_order + 1))
    t = np.arange(ntime, dtype=float) * (2.0 * np.pi / om1) / ntime
    ex = np.exp(1j * np.outer(cp_idx * om1, t))
    f6c = math.sqrt(pp.M * pp.g / pp.C)
    wc = pp.M * pp.g * np.real(np.sum(cp[:, None] * ex, axis=0))
    wc -= np.mean(wc)
    dgap = pp.gap - wc
    if np.min(dgap) <= 0:
        raise FloatingPointError("steady air gap became non-positive")
    dwc = pp.M * pp.g * np.real(np.sum((1j * cp_idx * om1 * cp)[:, None] * ex, axis=0))
    I_ss = dgap * f6c
    f1 = 2.0 * pp.M * pp.g / I_ss
    f2 = f6c * f1
    f3 = (pp.R * dgap**2 - 2.0 * pp.C * (-dwc)) / (2.0 * pp.C * dgap)
    f4 = dgap / (2.0 * pp.C)
    f5 = f6c * (-dwc) / dgap
    f6 = np.full_like(t, f6c)
    rmax = 2 * N + gamma_order + 2
    rr = np.arange(-rmax, rmax + 1)
    out = {}
    for j, val in enumerate([f1, f2, f3, f4, f5, f6], start=1):
        c = np.fft.fft(val) / ntime
        out[j] = c[rr % ntime]
    return out, rmax, f6c, float(np.max(np.abs(wc)))


def eig_sweep(pp, V: float, Omegas: np.ndarray, Htab: np.ndarray, cp: np.ndarray,
              Kd_list, N: int, cp_order: int, gamma_order: int) -> np.ndarray:
    """Complex Kp eigenvalues of Eq. (54); shape (nKd, nOmega, 2N+1)."""
    inds = np.arange(-N, N + 1)
    linds = np.arange(-gamma_order, gamma_order + 1)
    nm = len(inds)
    om1 = 2.0 * np.pi * V / pp.L
    F, rmax, f6c, _ = steady_coeffs(pp, V, cp, cp_order, N, gamma_order)
    nk = inds[:, None] - inds[None, :]
    A = {j: F[j][nk + rmax] for j in range(1, 7)}
    r = inds[:, None, None] - inds[None, :, None] - linds[None, None, :]
    valid = (r >= -rmax) & (r <= rmax)
    idx = np.clip(r + rmax, 0, 2 * rmax)
    Ftab = {j: F[j][idx] * valid for j in (2, 4, 5, 6)}
    bar = Omegas[:, None] + inds[None, :] * om1                 # (W, nm)
    fac = bar[:, :, None] ** 2 * pp.M * Htab                    # (W, nm, nl)
    wkl = bar[:, :, None] + linds[None, None, :] * om1
    B = {j: np.einsum("wkl,nkl->wnk", fac, Ftab[j]) for j in (2, 4, 5)}
    C = {j: np.einsum("wkl,nkl->wnk", 1j * fac * wkl, Ftab[j]) for j in (4, 6)}
    W = len(Omegas)
    E = np.zeros((W, nm, nm), dtype=complex)
    D = np.zeros((W, nm, nm), dtype=complex)
    ii = np.arange(nm)
    E[:, ii, ii] = 1j * bar
    D[:, ii, ii] = bar**2 * pp.M
    A6 = f6c * np.eye(nm, dtype=complex)
    EA3 = E + A[3]
    A1b = np.broadcast_to(A[1], (W, nm, nm))
    P = D + A[2] - B[2]
    R4 = A[4] - B[4]
    T = -(A[5] - B[5]) + A6 @ E - C[6]
    S4 = A[4] @ E - C[4]
    out = np.empty((len(Kd_list), W, nm), dtype=complex)
    for q, Kd in enumerate(Kd_list):
        Hm = Kd * S4 + T
        X = np.linalg.solve(EA3, Hm)
        Y = np.linalg.solve(A1b, P - A[1] @ X)
        G = np.linalg.solve(R4, EA3 @ Y)
        out[q] = np.linalg.eigvals(G)
    return out


def eig_sweep_kd(pp, V: float, Omegas: np.ndarray, Htab: np.ndarray, cp: np.ndarray,
                 Kp: float, N: int, cp_order: int, gamma_order: int) -> np.ndarray:
    """Complex Kd eigenvalues of Eq. (54) for a fixed Kp; shape (nOmega, 2N+1).

    Eq. (54) is linear in both gains:
        (E+A3) A1^{-1} P z - T z = Kp R4 z + Kd S4 z,
    so for fixed Kp the derivative gain is the eigenvalue of
        S4^{-1} [(E+A3) A1^{-1} P - T - Kp R4].
    """
    inds = np.arange(-N, N + 1)
    linds = np.arange(-gamma_order, gamma_order + 1)
    nm = len(inds)
    om1 = 2.0 * np.pi * V / pp.L
    F, rmax, f6c, _ = steady_coeffs(pp, V, cp, cp_order, N, gamma_order)
    nk = inds[:, None] - inds[None, :]
    A = {j: F[j][nk + rmax] for j in range(1, 7)}
    r = inds[:, None, None] - inds[None, :, None] - linds[None, None, :]
    valid = (r >= -rmax) & (r <= rmax)
    idx = np.clip(r + rmax, 0, 2 * rmax)
    Ftab = {j: F[j][idx] * valid for j in (2, 4, 5, 6)}
    bar = Omegas[:, None] + inds[None, :] * om1
    fac = bar[:, :, None] ** 2 * pp.M * Htab
    wkl = bar[:, :, None] + linds[None, None, :] * om1
    B = {j: np.einsum("wkl,nkl->wnk", fac, Ftab[j]) for j in (2, 4, 5)}
    C = {j: np.einsum("wkl,nkl->wnk", 1j * fac * wkl, Ftab[j]) for j in (4, 6)}
    W = len(Omegas)
    E = np.zeros((W, nm, nm), dtype=complex)
    D = np.zeros((W, nm, nm), dtype=complex)
    ii = np.arange(nm)
    E[:, ii, ii] = 1j * bar
    D[:, ii, ii] = bar**2 * pp.M
    A6 = f6c * np.eye(nm, dtype=complex)
    EA3 = E + A[3]
    A1b = np.broadcast_to(A[1], (W, nm, nm))
    P = D + A[2] - B[2]
    R4 = A[4] - B[4]
    T = -(A[5] - B[5]) + A6 @ E - C[6]
    S4 = A[4] @ E - C[4]
    rhs = EA3 @ np.linalg.solve(A1b, P) - T - Kp * R4
    return np.linalg.eigvals(np.linalg.solve(S4, rhs))


def anchored_counts(pp, V, frac, Htab, cp, Kd_points, Kp_ref, Kd_anchor, n_anchor, N=5, cp_order=15, gamma_order=22):
    """Number of unstable exponents at (Kp_ref, Kd) for every Kd, by signed crossings along the column.

    The count is anchored at (Kp_ref, Kd_anchor), where it equals n_anchor
    (taken from the row count on a row where the row reference N_0 = 1 has been
    verified independently).  Crossings in Kd are classified with the same rules
    as in Kp: c = +1 when the crossing destabilises for increasing Kd."""
    om1 = 2.0 * np.pi * V / pp.L
    ev = eig_sweep_kd(pp, V, frac * om1, Htab, cp, Kp_ref, N, cp_order, gamma_order)
    cr = crossings(track_branches(ev), frac)
    kd_c = np.array([c[0] for c in cr]) if cr else np.zeros(0)
    wt = np.array([c[1] * c[2] for c in cr]) if cr else np.zeros(0)

    def cum(x):
        return int(wt[kd_c < x].sum())

    base = n_anchor - cum(Kd_anchor)
    return np.array([base + cum(k) for k in Kd_points]), cr


def stability_map_anchored(pp, V, frac, Htab, cp, Kp_points, Kd_points, Kp_ref, Kd_anchor,
                           N=5, cp_order=15, gamma_order=22):
    """Stability map whose row counts are anchored on a column at Kp_ref.

    N_u(Kp, Kd) = N_u(Kp_ref, Kd) + sum of row crossings between Kp_ref and Kp.
    The anchor row Kd_anchor uses the row reference N_0 = 1."""
    nu_rows, parts, _ = stability_map(pp, V, frac, Htab, cp, np.array([Kp_ref]), np.array([Kd_anchor]),
                                      N=N, cp_order=cp_order, gamma_order=gamma_order)
    col, _ = anchored_counts(pp, V, frac, Htab, cp, Kd_points, Kp_ref, Kd_anchor, int(nu_rows[0, 0]),
                             N=N, cp_order=cp_order, gamma_order=gamma_order)
    nu, parts, hopf = stability_map(pp, V, frac, Htab, cp, np.append(Kp_points, Kp_ref), Kd_points,
                                    N=N, cp_order=cp_order, gamma_order=gamma_order)
    shift = col - nu[:, -1]                     # correction of the row reference
    return nu[:, :-1] + shift[:, None], parts[:, :-1], hopf, shift


def track_branches(ev: np.ndarray) -> np.ndarray:
    """Reorder eigenvalues along Omega so that each column is a continuous branch."""
    out = ev.copy()
    for w in range(1, ev.shape[0]):
        prev, cur = out[w - 1], ev[w]
        cost = np.abs(prev[:, None] - cur[None, :]) / (np.abs(prev[:, None]) + np.abs(cur[None, :]) + 1.0)
        if linear_sum_assignment is not None:
            _, col = linear_sum_assignment(cost)
        else:  # greedy fallback
            col = np.full(len(prev), -1)
            free = set(range(len(cur)))
            for i in np.argsort(cost.min(axis=1)):
                j = min(free, key=lambda jj: cost[i, jj])
                col[i] = j
                free.remove(j)
        out[w] = cur[col]
    return out


def crossings(ev_tracked: np.ndarray, frac: np.ndarray, end_tol: float = 1.0e-6,
              zero_tol: float = 0.05, jump_tol: float = 1.0):
    """Real-Kp crossings of every branch.  Returns list of (Kp, c, m, Omega/omega1).

    ``jump_tol`` < 1 rejects a sign change of Im(Kp) between two samples a, b of a branch as a tracking jump if
    |b - a| > jump_tol (|a| + |b|).  The default 1.0 disables this test.  It was 0.6 until 2026-12-22 and then lost genuine
    crossings at small derivative gains, where Im(Kp) changes much faster along Omega than Re(Kp) (rows Kd <= 5e4 V s/m, and
    at V/Vc = 1.25 up to 1.3e5 for some guideway samples); FE Floquet multipliers confirm those crossings.  On the other rows
    both settings give the same crossings (check_jump_test.py)."""
    out = []
    W, nb = ev_tracked.shape
    for b in range(nb):
        z = ev_tracked[:, b]
        re, im = z.real, z.imag
        # Omega -> 0 : branch is real there if Im ~ linear in Omega and small
        if np.isfinite(z[0]) and np.isfinite(z[1]) and im[0] != 0.0:
            # Im(Kp) proportional to Omega (it extrapolates to zero at Omega=0)
            # and Re(Kp) nearly constant: a real eigenvalue at Omega=0.  The
            # divergence boundary Kp = R*sqrt(Mg/C) is found this way.
            # Below the first sample a crossing can also be a Hopf-type one whose
            # frequency tends to zero (tip of the stable domain); it is located
            # by linear extrapolation of Im(Kp) from the first two samples.
            steady = abs(re[1] - re[0]) < zero_tol * (abs(re[0]) + abs(im[0]))
            slope = (im[1] - im[0]) / (frac[1] - frac[0])
            if steady and slope != 0.0:
                fr_star = frac[0] - im[0] / slope
                kp0 = re[0] + (re[1] - re[0]) * (fr_star - frac[0]) / (frac[1] - frac[0])
                if abs(fr_star) < zero_tol * frac[0]:
                    out.append((float(kp0), int(np.sign(slope)), 1, 0.0))
                elif zero_tol * frac[0] <= fr_star < frac[0]:
                    out.append((float(kp0), int(np.sign(slope)), 2, float(fr_star)))
        # interior sign changes
        for w in range(0, W - 1):
            a, bb = z[w], z[w + 1]
            if not (np.isfinite(a) and np.isfinite(bb)):
                continue
            if w + 1 == W - 1 and abs(bb.imag) < end_tol * max(abs(bb.real), 1.0):
                continue  # handled as an end point below
            if a.imag == 0.0 or a.imag * bb.imag >= 0.0:
                continue
            if abs(bb - a) > jump_tol * (abs(a) + abs(bb)):
                continue  # tracking jump, not a crossing
            t = a.imag / (a.imag - bb.imag)
            kp = a.real + t * (bb.real - a.real)
            fr = frac[w] + t * (frac[w + 1] - frac[w])
            out.append((float(kp), int(np.sign(bb.imag - a.imag)), 2, float(fr)))
        # Omega = omega1/2 exactly: real eigenvalues are period-doubling boundaries
        if np.isfinite(z[-1]) and abs(im[-1]) < end_tol * max(abs(re[-1]), 1.0):
            c = -int(np.sign(im[-2])) if im[-2] != 0.0 else 0
            out.append((float(re[-1]), c, 1, 0.5))
    out.sort(key=lambda x: x[0])
    return out


def unstable_count(cross, Kp_points: np.ndarray, n_left: int = 1):
    """Number of unstable Floquet exponents at each Kp of one Kd row.

    ``n_left`` is the count for Kp below every crossing; it is 1 because the
    divergence root is unstable for Kp < R*sqrt(Mg/C).  Also returns the
    contributions by mechanism: (static/T at Omega=0, Hopf-type at interior
    Omega, period-doubling 2T at Omega=omega1/2); the n_left root is booked
    under the first one.
    """
    kp = np.array([c[0] for c in cross]) if cross else np.zeros(0)
    wt = np.array([c[1] * c[2] for c in cross]) if cross else np.zeros(0)
    fr = np.array([c[3] for c in cross]) if cross else np.zeros(0)
    typ = np.where(fr == 0.0, 0, np.where(fr == 0.5, 2, 1))
    total = np.array([n_left + int(wt[kp < x].sum()) for x in Kp_points])
    parts = np.array([[int(wt[(kp < x) & (typ == t)].sum()) for t in (0, 1, 2)] for x in Kp_points])
    parts[:, 0] += n_left
    return total, parts


def stability_map(pp, V, frac, Htab, cp, Kp_points, Kd_points, N=5, cp_order=15, gamma_order=22):
    """N_u and mechanism split on a Kp x Kd grid for one parameter set.

    Returns (N_u[nKd, nKp], parts[nKd, nKp, 3], hopf_kp[nKd]) where hopf_kp is
    the lowest destabilising Hopf-type crossing above the divergence boundary
    (nan if none)."""
    om1 = 2.0 * np.pi * V / pp.L
    ev = eig_sweep(pp, V, frac * om1, Htab, cp, Kd_points, N, cp_order, gamma_order)
    nu = np.zeros((len(Kd_points), len(Kp_points)), dtype=int)
    parts = np.zeros((len(Kd_points), len(Kp_points), 3), dtype=int)
    hopf = np.full(len(Kd_points), np.nan)
    kdiv = pp.R * math.sqrt(pp.M * pp.g / pp.C)
    for j in range(len(Kd_points)):
        cr = crossings(track_branches(ev[j]), frac)
        nu[j], parts[j] = unstable_count(cr, Kp_points)
        cand = [c[0] for c in cr if c[1] > 0 and c[0] > kdiv and 0.0 < c[3] < 0.5]
        if cand:
            hopf[j] = min(cand)
    return nu, parts, hopf
