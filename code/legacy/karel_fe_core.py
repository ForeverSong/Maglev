"""Finite-element prototype for reproducing the Karel et al. Maglev model.

This first implementation targets a transparent verification path rather than
the full high-speed production solver.  It contains:

* Hermitian Euler--Bernoulli beam elements;
* periodically spaced nodal support springs;
* a moving electromagnetic mass and a moving point force;
* the linearised electromagnetic circuit and PD air-gap controller;
* a time-periodic state matrix and a one-period Floquet propagator;
* verification of Karel et al.'s exact electromagnetic divergence boundary
  Kp = R*sqrt(M*g/C).

The moving point is represented by the beam shape functions.  The derivative
of the shape vector is retained in the air-gap-rate term, because Karel's
air-gap variable is evaluated at x = V*t (a material derivative along the
moving mass).  The demo uses a periodic FE ring and a one-span spatial shift;
an exact infinite-cell Bloch reduction and a non-linear periodic steady-state
solver are the next extensions.

All units are SI.  The beam parameters are deliberately exposed in the
dataclass because the PDF typography does not make every unit prefix
unambiguous.  The dimensionless verification uses the exact Kp/Kp_crit ratio,
so it is insensitive to that issue.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import csv
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class KarelParameters:
    # Parameters stated in Karel et al. (2026), with SI interpretation.
    EI: float = 25.0e9       # N m^2; 25e6 kN m^2 as printed in Karel et al.
    rhoA: float = 1400.0     # kg/m
    M: float = 7650.0        # kg
    Cmag: float = 0.05       # N m^2/A^2
    L: float = 16.0          # support spacing, m
    ks: float = 4.48e8       # N/m, discrete support stiffness
    gap: float = 15.0e-3     # m
    R: float = 1.0           # ohm; set to the circuit value used in a target case
    g: float = 9.81          # m/s^2
    zeta: float = 7.0e-4     # small structural/support damping ratio

    @property
    def I0(self) -> float:
        return math.sqrt(self.M * self.g / self.Cmag) * self.gap

    @property
    def Kp_critical(self) -> float:
        """Karel et al. Eq. (60), exact divergence boundary."""
        return self.R * math.sqrt(self.M * self.g / self.Cmag)

    @property
    def kd_smeared(self) -> float:
        return self.ks / self.L

    @property
    def Vc_winkler(self) -> float:
        """Minimum phase velocity of the equivalent undamped Winkler beam."""
        return math.sqrt(2.0 * math.sqrt(self.EI * self.kd_smeared) / self.rhoA)


def beam_element_matrices(EI: float, rhoA: float, le: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the consistent mass and stiffness matrices of a cubic Hermite EB element."""
    le2 = le * le
    me = rhoA * le / 420.0 * np.array(
        [
            [156.0, 22.0 * le, 54.0, -13.0 * le],
            [22.0 * le, 4.0 * le2, 13.0 * le, -3.0 * le2],
            [54.0, 13.0 * le, 156.0, -22.0 * le],
            [-13.0 * le, -3.0 * le2, -22.0 * le, 4.0 * le2],
        ]
    )
    ke = EI / le**3 * np.array(
        [
            [12.0, 6.0 * le, -12.0, 6.0 * le],
            [6.0 * le, 4.0 * le2, -6.0 * le, 2.0 * le2],
            [-12.0, -6.0 * le, 12.0, -6.0 * le],
            [6.0 * le, 2.0 * le2, -6.0 * le, 4.0 * le2],
        ]
    )
    return me, ke


def hermite_shape(xi: float, le: float) -> tuple[np.ndarray, np.ndarray]:
    """Shape vector N and dN/dx for a beam element, xi in [0, 1]."""
    n = np.array(
        [
            1.0 - 3.0 * xi**2 + 2.0 * xi**3,
            le * (xi - 2.0 * xi**2 + xi**3),
            3.0 * xi**2 - 2.0 * xi**3,
            le * (-xi**2 + xi**3),
        ]
    )
    dn_dxi = np.array(
        [-6.0 * xi + 6.0 * xi**2, le * (1.0 - 4.0 * xi + 3.0 * xi**2),
         6.0 * xi - 6.0 * xi**2, le * (-2.0 * xi + 3.0 * xi**2)]
    )
    return n, dn_dxi / le


class PeriodicBeamFE:
    """FE beam with springs at every support node and optional periodic ring."""

    def __init__(
        self,
        params: KarelParameters,
        n_spans: int = 12,
        elements_per_span: int = 2,
        constrain_ends: bool = True,
        periodic_ring: bool = False,
    ) -> None:
        if n_spans < 4:
            raise ValueError("Use at least four spans to keep the moving point away from boundaries.")
        if elements_per_span < 1:
            raise ValueError("elements_per_span must be positive")
        self.p = params
        self.n_spans = n_spans
        self.elements_per_span = elements_per_span
        self.periodic_ring = periodic_ring
        self.le = params.L / elements_per_span
        self.n_nodes = n_spans * elements_per_span + (0 if periodic_ring else 1)
        self.ndof_full = 2 * self.n_nodes
        self.x_nodes = np.linspace(0.0, n_spans * params.L, self.n_nodes)
        if periodic_ring:
            self.x_nodes = np.arange(self.n_nodes, dtype=float) * self.le

        M = np.zeros((self.ndof_full, self.ndof_full))
        K = np.zeros_like(M)
        me, ke = beam_element_matrices(params.EI, params.rhoA, self.le)
        n_elements = n_spans * elements_per_span
        for e in range(n_elements):
            node2 = (e + 1) % self.n_nodes if periodic_ring else e + 1
            idx = np.array([2 * e, 2 * e + 1, 2 * node2, 2 * node2 + 1])
            M[np.ix_(idx, idx)] += me
            K[np.ix_(idx, idx)] += ke

        # Discrete supports act in the vertical DOF at every support node.
        for span in range(n_spans if periodic_ring else n_spans + 1):
            node = span * elements_per_span
            K[2 * node, 2 * node] += params.ks

        # Karel et al. introduce viscous damping through complex stiffnesses
        # k_s -> k_s(1+i*omega*zeta) and EI -> EI(1+i*omega*zeta).
        # In the time domain this is the Kelvin form C = zeta*K.  The former
        # Rayleigh approximation changed the modal damping and shifted the
        # Kp-Kd boundary enough to misclassify interior points.
        C = params.zeta * K

        if constrain_ends and not periodic_ring:
            # Simply supported ends: vertical displacement fixed, rotations free.
            self.keep = np.array([i for i in range(self.ndof_full) if i not in (0, 2 * (self.n_nodes - 1))])
        else:
            self.keep = np.arange(self.ndof_full)
        self.M = M[np.ix_(self.keep, self.keep)]
        self.C = C[np.ix_(self.keep, self.keep)]
        self.K = K[np.ix_(self.keep, self.keep)]
        self._Minv = np.linalg.inv(self.M)
        self._full_to_reduced = {int(full): i for i, full in enumerate(self.keep)}

    @property
    def ndof(self) -> int:
        return len(self.keep)

    def contact_shape(self, x: float, speed: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Return reduced shape vector N and its time derivative dN/dt = V dN/dx."""
        if self.periodic_ring:
            x = float(x % (self.n_spans * self.p.L))
            e = min(self.n_nodes - 1, max(0, int(x / self.le)))
        else:
            x = float(np.clip(x, self.x_nodes[0], self.x_nodes[-1] - 1e-12))
            e = min(self.n_nodes - 2, max(0, int(x / self.le)))
        xi = (x - e * self.le) / self.le
        nloc, dnloc = hermite_shape(xi, self.le)
        full = np.zeros(self.ndof_full)
        dfull_dx = np.zeros(self.ndof_full)
        node2 = (e + 1) % self.n_nodes if self.periodic_ring else e + 1
        idx = [2 * e, 2 * e + 1, 2 * node2, 2 * node2 + 1]
        full[idx] = nloc
        dfull_dx[idx] = dnloc
        return full[self.keep], speed * dfull_dx[self.keep]

    def shift_one_span(self, x: np.ndarray) -> np.ndarray:
        """Shift a ring state vector by one support spacing."""
        if not self.periodic_ring:
            return x
        shift_nodes = self.elements_per_span
        q = x[: self.ndof]
        qd = x[self.ndof : 2 * self.ndof]
        out = x.copy()
        out[: self.ndof] = np.roll(q.reshape(self.n_nodes, 2), -shift_nodes, axis=0).ravel()
        out[self.ndof : 2 * self.ndof] = np.roll(qd.reshape(self.n_nodes, 2), -shift_nodes, axis=0).ravel()
        return out

    def shift_matrix(self, state_size: int) -> np.ndarray:
        """Return the linear shift operator for a beam-plus-vehicle state."""
        S = np.eye(state_size)
        if not self.periodic_ring:
            return S
        for j in range(state_size):
            S[:, j] = self.shift_one_span(S[:, j])
        return S


class KarelLinearFE:
    """Linearised, time-periodic FE state model around a constant nominal gap."""

    def __init__(self, beam: PeriodicBeamFE, speed: float) -> None:
        self.beam = beam
        self.p = beam.p
        self.V = float(speed)
        p = self.p
        self.f1 = 2.0 * p.M * p.g / p.I0
        self.f2 = math.sqrt(p.M * p.g / p.Cmag) * self.f1
        self.f3 = p.R * p.gap / (2.0 * p.Cmag)
        self.f4 = p.gap / (2.0 * p.Cmag)
        self.f6 = p.I0 / p.gap
        self.nq = beam.ndof
        self.nx = 2 * self.nq + 3  # q, qdot, z, zdot, I

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        q = x[: self.nq]
        qd = x[self.nq : 2 * self.nq]
        z, zd, I = x[-3:]
        return q, qd, float(z), float(zd), float(I)

    def state_matrix(self, t: float, Kp: float, Kd: float) -> np.ndarray:
        """Build A(t) for xdot = A(t)x, with the moving point inside the FE window."""
        # Keep the mass inside the central part of the window over one period.
        x_contact = 0.5 * self.beam.x_nodes[-1] + self.V * t
        n, ndot = self.beam.contact_shape(x_contact, self.V)
        Minv = self.beam._Minv
        nq = self.nq
        A = np.zeros((self.nx, self.nx))
        A[:nq, nq:2 * nq] = np.eye(nq)

        # Delta = z - n^T q; Delta_dot = zd - n^T qd - ndot^T q.
        d_delta = np.zeros(self.nx)
        d_delta[:nq] = -n
        d_delta[-3] = 1.0
        d_deltadot = np.zeros(self.nx)
        d_deltadot[:nq] = -ndot
        d_deltadot[nq:2 * nq] = -n
        d_deltadot[-2] = 1.0

        # F = f1 I - f2 Delta.
        dF = -self.f2 * d_delta
        dF[-1] += self.f1
        A[nq:2 * nq, nq:2 * nq] = -Minv @ self.beam.C
        A[nq:2 * nq, :nq] = -Minv @ self.beam.K
        A[nq:2 * nq, :] += np.outer(Minv @ n, dF)
        A[-3, -2] = 1.0
        A[-2, :] = -dF / self.p.M

        # I_dot = -f3 I + (f4 Kp) Delta + (f4 Kd + f6) Delta_dot.
        A[-1, :] = self.f4 * Kp * d_delta + (self.f4 * Kd + self.f6) * d_deltadot
        A[-1, -1] -= self.f3
        return A

    def rk4_step_matrix(self, Phi: np.ndarray, t: float, dt: float, Kp: float, Kd: float) -> np.ndarray:
        """RK4 step for the matrix variational equation Phi_dot=A(t)Phi."""
        A1 = self.state_matrix(t, Kp, Kd)
        A2 = self.state_matrix(t + 0.5 * dt, Kp, Kd)
        A3 = self.state_matrix(t + 0.5 * dt, Kp, Kd)
        A4 = self.state_matrix(t + dt, Kp, Kd)
        k1 = A1 @ Phi
        k2 = A2 @ (Phi + 0.5 * dt * k1)
        k3 = A3 @ (Phi + 0.5 * dt * k2)
        k4 = A4 @ (Phi + dt * k3)
        return Phi + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    def floquet_multipliers(self, Kp: float, Kd: float, steps: int = 400) -> np.ndarray:
        """Integrate one support-passing period and return eigenvalues of Phi(T)."""
        if self.V <= 0.0:
            raise ValueError("Floquet analysis requires a positive speed")
        T = self.p.L / self.V
        dt = T / steps
        Phi = np.eye(self.nx)
        for j in range(steps):
            Phi = self.rk4_step_matrix(Phi, j * dt, dt, Kp, Kd)
        if self.beam.periodic_ring:
            # After T=L/V the contact has advanced one support spacing.  Pull
            # the beam state back by one cell before taking the monodromy
            # spectrum.  This is the fixed-grid analogue of a moving window.
            Phi = self.beam.shift_matrix(self.nx) @ Phi
        return np.linalg.eigvals(Phi)

    def spectral_radius(self, Kp_ratio: float, Kd: float, steps: int = 400) -> float:
        return float(np.max(np.abs(self.floquet_multipliers(Kp_ratio * self.p.Kp_critical, Kd, steps))))


def rigid_base_eigenvalues(params: KarelParameters, Kp: float, Kd: float) -> np.ndarray:
    """Exact 3-state rigid-base linearisation used as a sanity check."""
    p = params
    f1 = 2.0 * p.M * p.g / p.I0
    f2 = math.sqrt(p.M * p.g / p.Cmag) * f1
    f3 = p.R * p.gap / (2.0 * p.Cmag)
    f4 = p.gap / (2.0 * p.Cmag)
    f6 = p.I0 / p.gap
    A = np.zeros((3, 3))  # z, zd, I
    A[0, 1] = 1.0
    A[1, 0] = f2 / p.M
    A[1, 2] = -f1 / p.M
    A[2, 0] = f4 * Kp
    A[2, 1] = f4 * Kd + f6
    A[2, 2] = -f3
    return np.linalg.eigvals(A)


def verify_exact_left_boundary(params: KarelParameters) -> dict[str, float]:
    """Check that the rigid-base eigenvalue crosses zero at Eq. (60)."""
    kcrit = params.Kp_critical
    # A derivative gain is used here to move the rigid-base system away from
    # its separate right-hand oscillatory boundary.  The left divergence
    # crossing itself remains exactly Eq. (60).
    Kd_verify = 1.0e3
    below = np.max(np.real(rigid_base_eigenvalues(params, 0.99 * kcrit, Kd_verify)))
    above = np.max(np.real(rigid_base_eigenvalues(params, 1.01 * kcrit, Kd_verify)))
    at = np.min(np.abs(rigid_base_eigenvalues(params, kcrit, Kd_verify)))
    return {"Kp_critical": kcrit, "Kd_used": Kd_verify, "max_real_below": float(below), "max_real_above": float(above), "min_abs_at": float(at)}


def write_demo_csv(path: Path, rows: Iterable[dict[str, float]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_demo(output_dir: Path, speed_ratio: float = 0.3, kd_values: Iterable[float] = (100.0, 1.0e3, 1.0e4)) -> None:
    p = KarelParameters()
    verification = verify_exact_left_boundary(p)
    print("Karel Eq. (60) rigid-base verification")
    for key, value in verification.items():
        print(f"  {key}: {value:.8e}")

    speed = speed_ratio * p.Vc_winkler
    beam = PeriodicBeamFE(p, n_spans=12, elements_per_span=2, constrain_ends=False, periodic_ring=True)
    model = KarelLinearFE(beam, speed)
    rows = []
    for kd in kd_values:
        for ratio in (0.98, 1.0, 1.02):
            multipliers = model.floquet_multipliers(ratio * p.Kp_critical, kd, steps=250)
            rho = float(np.max(np.abs(multipliers)))
            rows.append({"speed_ratio": speed_ratio, "Kd": kd, "Kp_over_Kpcrit": ratio, "spectral_radius": rho})
            print(f"V/Vc={speed_ratio:.3f}, Kd={kd:.3e}, Kp/Kcrit={ratio:.3f}, rho={rho:.8f}")
    write_demo_csv(output_dir / "karel_fe_floquet_demo.csv", rows)
    print(f"Wrote {output_dir / 'karel_fe_floquet_demo.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run the verification/demo calculation")
    parser.add_argument("--output-dir", default="fe_reproduction/results")
    args = parser.parse_args()
    if not args.demo:
        parser.print_help()
        return
    run_demo(Path(args.output_dir))


if __name__ == "__main__":
    main()
