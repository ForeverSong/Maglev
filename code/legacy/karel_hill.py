"""Equation-level Floquet--Hill solver for the Karel et al. maglev model.

This module implements the semi-analytical construction in Eqs. (33)--(56)
of van Leijden et al. (2026).  It is deliberately kept independent of the
figure-digitisation scripts: the orange curves in Fig. 2 are obtained by
looping over the real Floquet frequency ``Omega`` and derivative gain ``Kd``
and retaining (nearly) real eigenvalues ``Kp`` of Eq. (54).

The implementation uses Appendix A for the contact-point compliance
``gamma_p(bar_omega,V)``.  Viscous damping is introduced in the same way as
the paper (Sec. 7): ``EI -> EI*(1+i*omega*zeta)`` and
``ks -> ks*(1+i*omega*zeta)``.  The resistance R is *not* printed in the
Karel parameter table; it is therefore an explicit parameter and must be
confirmed before claiming an exact reproduction.  A value of 9.71 ohm is
the default only because it is the value reported for the related parameter
set; the solver records this assumption in its metadata.

Units are SI: EI [N m^2], rhoA [kg/m], M [kg], C [N m^2/A^2], L [m],
ks [N/m], Kp [V/m], Kd [V s/m], speed V [m/s].

The frequency integral in Appendix A is evaluated on a symmetric uniform
grid.  Increasing ``nfreq`` and ``wmax_factor`` is recommended for a final
convergence check; the default is intentionally moderate for smoke tests.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Optional, Sequence
import json
import math

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class KarelParameters:
    """Physical parameters copied from Karel et al., Sec. 7."""

    EI: float = 25.0e9              # 25e6 kN m^2
    rhoA: float = 1400.0
    M: float = 7650.0
    C: float = 0.05
    L: float = 16.0
    ks: float = 4.48e8              # 44.8e4 kN/m^2 = 4.48e8 SI
    gap: float = 15.0e-3
    g: float = 9.81
    R: float = 9.71                 # omitted from Karel table; explicit assumption
    zeta: float = 7.0e-4
    R_source: str = "assumed; Karel Sec.7 does not list R"

    @property
    def kd_distributed(self) -> float:
        return self.ks / self.L

    @property
    def Vc(self) -> float:
        """Minimum phase speed for the equivalent continuously supported beam."""
        return math.sqrt(2.0 * math.sqrt(self.EI * self.kd_distributed) / self.rhoA)

    @property
    def f6(self) -> float:
        return math.sqrt(self.M * self.g / self.C)

    def as_metadata(self) -> dict:
        d = asdict(self)
        d.update({"kd_distributed": self.kd_distributed, "Vc": self.Vc, "f6": self.f6})
        return d


class KarelHillSolver:
    """Semi-analytical Floquet/Hill implementation for a periodic support."""

    def __init__(
        self,
        params: Optional[KarelParameters] = None,
        N: int = 5,
        cp_order: int = 15,
        gamma_order: int = 18,
        nfreq: int = 24001,
        wmax_factor: float = 35.0,
        wmax_floor: float = 2500.0,
        gamma_backend: str = "adaptive",
        gamma_epsrel: float = 2.0e-6,
    ) -> None:
        self.p = params or KarelParameters()
        self.N = int(N)
        self.cp_order = int(cp_order)
        self.gamma_order = int(max(gamma_order, self.cp_order + self.N + 2))
        self.nfreq = int(nfreq)
        if self.nfreq < 1001:
            raise ValueError("nfreq must be at least 1001")
        # Keep an even number of cells so the half-step quadrature grid does
        # not contain omega=0 (the Appendix-A integrand has a removable
        # rigid-body singularity at that point).
        if self.nfreq % 2:
            self.nfreq += 1
        self.wmax_factor = float(wmax_factor)
        self.wmax_floor = float(wmax_floor)
        if gamma_backend not in {"adaptive", "grid"}:
            raise ValueError("gamma_backend must be 'adaptive' or 'grid'")
        self.gamma_backend = gamma_backend
        self.gamma_epsrel = float(gamma_epsrel)
        self._beam_params = None
        if gamma_backend == "adaptive":
            try:
                try:
                    from .karel_beam import KarelBeamParams
                except ImportError:
                    from karel_beam import KarelBeamParams
                self._beam_params = KarelBeamParams(
                    EI=self.p.EI, rhoA=self.p.rhoA, ks=self.p.ks, L=self.p.L,
                    zeta=self.p.zeta,
                )
            except ImportError as exc:  # pragma: no cover - package import mode
                raise ImportError("adaptive gamma requires Coding/karel_beam.py") from exc
        self._cache: dict[tuple[float, float, tuple[int, ...]], np.ndarray] = {}
        self._steady_cache: dict[float, dict[int, np.ndarray]] = {}
        self._matrix_cache: dict[tuple[float, float], tuple[np.ndarray, ...]] = {}

    @staticmethod
    def _complex_trapz(y: np.ndarray, x: np.ndarray) -> complex:
        # NumPy 2 removed the old ``trapz`` alias; retain compatibility with
        # both NumPy 1.x and 2.x environments.
        integ = np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x)
        return complex(integ)

    def _frequency_grid(self, V: float) -> np.ndarray:
        omega1 = 2.0 * np.pi * V / self.p.L
        wmax = max(self.wmax_floor, self.wmax_factor * abs(omega1))
        # Half-step grid avoids sampling the removable zero-frequency
        # singularity exactly at omega=0 for bar_omega=0, p=0.
        h = 2.0 * wmax / self.nfreq
        return (-wmax + 0.5 * h) + h * np.arange(self.nfreq, dtype=float)

    def _kb_response(self, omega: np.ndarray, kappa0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Appendix-A beam compliances on a frequency grid.

        Returns ``(D0, kbF, kbR)``.  Complex EI and ks follow Sec. 7 of the
        paper.  The closed form for kbR (Eq. A10) sums all periodic supports
        and is more stable than truncating the support sum for every integral.
        """
        pp = self.p
        EIw = pp.EI * (1.0 + 1j * omega * pp.zeta)
        # Principal fourth root is continuous enough on the symmetric grid;
        # the damping term moves poles away from the real axis.
        beta4 = pp.rhoA * omega**2 / EIw
        beta = np.power(beta4.astype(complex), 0.25)
        D0 = kappa0**4 - beta4
        bL = beta * pp.L
        qL = kappa0 * pp.L
        # Eq. (A10).  np.errstate handles the omega=0 limiting point.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            den = (
                np.sin(bL) / (np.cos(bL) - np.cos(qL))
                - np.sinh(bL) / (np.cosh(bL) - np.cos(qL))
            )
            kbR = 4.0 * EIw * beta**3 / den
            kbF = EIw * self._current_V * D0
        return D0, kbF, kbR

    def _gamma_array(self, bar_omega: float, V: float, p_indices: Sequence[int]) -> np.ndarray:
        """Return ``gamma_p(bar_omega,V)`` for all requested support indices.

        This is a vectorised implementation of Eqs. (A12)--(A14).  For
        ``bar_omega=0,p=0`` the two terms in Eq. (A13)--(A14) are integrated
        together, as required by the removable rigid-body singularity noted
        below Eq. (A14).
        """
        pp = self.p
        p_indices = np.asarray(list(p_indices), dtype=int)
        omega = self._frequency_grid(V)
        self._current_V = float(V)       # used only by _kb_response
        EI = pp.EI * (1.0 + 1j * omega * pp.zeta)
        omega1 = 2.0 * np.pi * V / pp.L
        kappa0 = (omega - bar_omega) / V
        D0, kbF, kbR = self._kb_response(omega, kappa0)
        ks = pp.ks * (1.0 + 1j * omega * pp.zeta)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            alpha = (1.0 / kbF) * (ks * kbR / (ks + kbR))
            chi_i = (1.0 / (2.0 * np.pi)) * (1.0 / (EI * V)) * (1.0 / D0)
        # Integrals for eta_p; matrix shape [frequency,p].
        omega_p = p_indices.astype(float) * omega1
        kappa = (omega[:, None] - bar_omega - omega_p[None, :]) / V
        beta4 = pp.rhoA * omega[:, None] ** 2 / EI[:, None]
        Dp = kappa**4 - beta4
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            eta_i = (1.0 / (2.0 * np.pi)) * (1.0 / (EI[:, None] * pp.L)) * alpha[:, None] / Dp

        out = np.empty(len(p_indices), dtype=complex)
        for j, pi in enumerate(p_indices):
            if abs(bar_omega) < 1e-12 and pi == 0:
                # The individual chi and eta0 integrands are singular at
                # zero frequency; their difference is finite.
                integ = chi_i - eta_i[:, j]
                out[j] = self._complex_trapz(integ, omega)
            else:
                ch = self._complex_trapz(chi_i, omega) if pi == 0 else 0.0j
                out[j] = (ch if pi == 0 else 0.0j) - self._complex_trapz(eta_i[:, j], omega)
        return out

    def gamma(self, bar_omega: float, V: float, p_indices: Optional[Sequence[int]] = None) -> np.ndarray:
        """Public Appendix-A compliance ``gamma_p`` evaluator."""
        if p_indices is None:
            p_indices = range(-self.gamma_order, self.gamma_order + 1)
        key = (round(float(bar_omega), 10), round(float(V), 8), tuple(map(int, p_indices)))
        if key not in self._cache:
            if self.gamma_backend == "adaptive":
                try:
                    from .karel_beam import gamma_coeff
                except ImportError:
                    from karel_beam import gamma_coeff
                self._cache[key] = np.array([
                    gamma_coeff(float(bar_omega), float(V), int(pi), self._beam_params,
                                epsrel=self.gamma_epsrel)[0]
                    for pi in key[2]
                ], dtype=complex)
            else:
                self._cache[key] = self._gamma_array(float(bar_omega), float(V), key[2])
        return self._cache[key].copy()

    def _steady_fourier(self, V: float, ntime: Optional[int] = None) -> dict[int, np.ndarray]:
        """Compute Fourier coefficients of the periodic ``f_j(t)`` factors."""
        key_v = round(float(V), 8)
        use_cache = ntime is None
        if use_cache and key_v in self._steady_cache:
            return self._steady_cache[key_v]
        pp = self.p
        cp_idx = np.arange(-self.cp_order, self.cp_order + 1)
        cp = self.gamma(0.0, V, cp_idx)
        omega1 = 2.0 * np.pi * V / pp.L
        if ntime is None:
            ntime = max(4096, 16 * (2 * self.cp_order + 1))
        # endpoint=False prevents duplicating t=0 in Fourier quadrature
        t = np.arange(ntime, dtype=float) * (2.0 * np.pi / omega1) / ntime
        ex = np.exp(1j * np.outer(cp_idx * omega1, t))
        wc = pp.M * pp.g * np.real(np.sum(cp[:, None] * ex, axis=0))
        # Numerical quadrature can leave a tiny imaginary/conjugacy residue;
        # physical steady variables are real.
        wc -= np.mean(wc)
        dgap = pp.gap - wc
        if np.min(dgap) <= 0:
            raise FloatingPointError("steady air gap became non-positive; increase cp_order or check gamma")
        # Differentiate the truncated Fourier series analytically.  A finite
        # difference would introduce a small endpoint discontinuity and can
        # contaminate f3/f5, which are especially sensitive to dot(Delta).
        dwc = pp.M * pp.g * np.real(np.sum((1j * cp_idx * omega1 * cp)[:, None] * ex, axis=0))
        # z_ss is selected so that the mean air gap is pp.gap.
        I_ss = dgap * pp.f6
        f1 = 2.0 * pp.M * pp.g / I_ss
        f2 = pp.f6 * f1
        f3 = (pp.R * dgap**2 - 2.0 * pp.C * (-dwc)) / (2.0 * pp.C * dgap)
        f4 = dgap / (2.0 * pp.C)
        f5 = pp.f6 * (-dwc) / dgap
        f6 = np.full_like(t, pp.f6)
        vals = [f1, f2, f3, f4, f5, f6]
        out: dict[int, np.ndarray] = {}
        # FFT convention: fft(v)/n is coefficient multiplying exp(+ir wt).
        for j, val in enumerate(vals, start=1):
            c = np.fft.fft(val) / ntime
            # Keep all Fourier coefficients needed by B/C convolutions.
            rmax = 2 * self.N + self.gamma_order + 2
            out[j] = np.array([c[r % ntime] for r in range(-rmax, rmax + 1)], dtype=complex)
        out[0] = np.array([-rmax, rmax], dtype=int)
        if use_cache:
            self._steady_cache[key_v] = out
        return out

    def _fcoef(self, coeffs: dict[int, np.ndarray], j: int, r: int) -> complex:
        bounds = coeffs[0]
        rmin, rmax = int(bounds[0]), int(bounds[1])
        if r < rmin or r > rmax:
            return 0.0j
        return coeffs[j][r - rmin]

    @staticmethod
    def _matrix_from(fun, n: int) -> np.ndarray:
        return np.fromfunction(np.vectorize(lambda i, j: fun(int(i), int(j))), (n, n), dtype=int)

    def _hill_matrices(self, V: float, Omega: float) -> tuple[np.ndarray, ...]:
        """Construct matrices A1..A6, B2..B5 and C4,C6 for one Omega."""
        pp = self.p
        N = self.N
        inds = np.arange(-N, N + 1)
        nmat = len(inds)
        omega1 = 2.0 * np.pi * V / pp.L
        bar = Omega + inds * omega1
        fco = self._steady_fourier(V)

        def A(j: int) -> np.ndarray:
            return np.array([[self._fcoef(fco, j, int(n - k)) for k in inds] for n in inds], dtype=complex)

        A1, A2, A3, A4, A5, A6 = [A(j) for j in range(1, 7)]
        A6 = pp.f6 * np.eye(nmat, dtype=complex)
        B = {j: np.zeros((nmat, nmat), dtype=complex) for j in (2, 4, 5)}
        C = {j: np.zeros((nmat, nmat), dtype=complex) for j in (4, 6)}
        linds = np.arange(-self.gamma_order, self.gamma_order + 1)
        for kk, k in enumerate(inds):
            h = self.gamma(float(bar[kk]), V, linds)
            for nn, n in enumerate(inds):
                for ll, ell in enumerate(linds):
                    r = int(n - k - ell)
                    hkl = h[ll]
                    fac = bar[kk] ** 2 * pp.M * hkl
                    for j in B:
                        B[j][nn, kk] += fac * self._fcoef(fco, j, r)
                    wkl = bar[kk] + ell * omega1
                    for j in C:
                        C[j][nn, kk] += 1j * fac * wkl * self._fcoef(fco, j, r)
        D = np.diag(bar**2 * pp.M).astype(complex)
        E = np.diag(1j * bar).astype(complex)
        return A1, A2, A3, A4, A5, A6, B, C, D, E, bar

    def eigenvalues_kp(self, V: float, Omega: float, Kd: float) -> np.ndarray:
        """Return all complex ``Kp`` eigenvalues of Eq. (54)."""
        key = (round(float(V), 8), round(float(Omega), 8))
        if key not in self._matrix_cache:
            self._matrix_cache[key] = self._hill_matrices(float(V), float(Omega))
        A1, A2, A3, A4, A5, A6, B, C, D, E, _ = self._matrix_cache[key]
        H = Kd * (A4 @ E - C[4]) - (A5 - B[5]) + A6 @ E - C[6]
        try:
            X = np.linalg.solve(E + A3, H)
            Q = D + A2 - B[2] - A1 @ X
            Y = np.linalg.solve(A1, Q)
            G = np.linalg.solve(A4 - B[4], (E + A3) @ Y)
            return np.linalg.eigvals(G)
        except np.linalg.LinAlgError:
            # Singular matrices occur at Omega=0; divergence is handled
            # analytically and this branch should be discarded by the caller.
            return np.full(2 * self.N + 1, np.nan + 1j * np.nan)

    def compute_locus(
        self,
        V: float,
        Omega_grid: ArrayLike,
        Kd_grid: ArrayLike,
        imag_tol: float = 2.0e-3,
        Kp_min: float = 0.0,
        Kp_max: float = np.inf,
    ) -> np.ndarray:
        """Collect nearly-real Kp loci for the requested speed.

        Returns a structured array with columns ``Omega, Kd, Kp, Kp_imag,
        mode``.  ``imag_tol`` is relative to ``max(1,abs(Kp))``; a fixed
        absolute tolerance would be inappropriate for the 1e4--1e8 gains.
        """
        rows = []
        for Om in np.asarray(Omega_grid, dtype=float):
            # Eq. (54) is singular at exact divergence; Eq. (60) should be
            # inserted separately by the caller.
            if abs(Om) < 1e-12:
                continue
            for Kd in np.asarray(Kd_grid, dtype=float):
                ev = self.eigenvalues_kp(V, float(Om), float(Kd))
                for mode, kp in enumerate(ev):
                    if not np.isfinite(kp.real) or not np.isfinite(kp.imag):
                        continue
                    if kp.real < Kp_min or kp.real > Kp_max:
                        continue
                    tol = imag_tol * max(1.0, abs(kp.real))
                    if abs(kp.imag) <= tol:
                        rows.append((float(Om), float(Kd), float(kp.real), float(kp.imag), mode))
        dtype = [("Omega", "f8"), ("Kd", "f8"), ("Kp", "f8"), ("Kp_imag", "f8"), ("mode", "i4")]
        return np.array(rows, dtype=dtype)

    def metadata(self) -> dict:
        return {
            "method": "Karel et al. Eqs. (33)-(56), Appendix A",
            "N": self.N,
            "cp_order": self.cp_order,
            "gamma_order": self.gamma_order,
            "nfreq": self.nfreq,
            "wmax_factor": self.wmax_factor,
            "gamma_backend": self.gamma_backend,
            "gamma_epsrel": self.gamma_epsrel,
            "parameters": self.p.as_metadata(),
        }


def save_locus(path: str, locus: np.ndarray, metadata: Optional[dict] = None) -> None:
    """Save a locus as CSV and optional JSON sidecar."""
    import csv

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(locus.dtype.names)
        writer.writerows(locus.tolist())
    if metadata is not None:
        with open(path + ".json", "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    # Fast smoke test; this is not the production-resolution Fig.2 run.
    solver = KarelHillSolver(nfreq=4001, cp_order=7, gamma_order=9, wmax_factor=20)
    V = 0.3 * solver.p.Vc
    om1 = 2.0 * np.pi * V / solver.p.L
    vals = solver.eigenvalues_kp(V, 0.35 * om1, 1.0e5)
    print(json.dumps({"V": V, "omega1": om1, "n_eigs": int(vals.size), "eigs": [[float(x.real), float(x.imag)] for x in vals]}, indent=2))
