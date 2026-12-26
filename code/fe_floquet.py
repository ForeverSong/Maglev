"""Finite-element Floquet check of the levitation stability (independent of Hill).

A ring of periodically supported Hermite beam elements carries the linearised
moving mass / electromagnet / PD-control model (legacy/karel_fe_core.py).  The
state-transition matrix over one support-passing period T = L/V is integrated
with the implicit midpoint (Cayley) rule, which stays stable for the heavily
damped high FE modes introduced by the Kelvin damping C = zeta*K; the ring is
then shifted back by one span and the Floquet multipliers are the eigenvalues
of the result.  Spectral radius > 1 means instability.
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "legacy"))
from karel_fe_core import KarelParameters as FEParameters, PeriodicBeamFE, KarelLinearFE  # noqa: E402


def make_model(M=7650.0, R=9.71, C=0.05, gap=15.0e-3, EI=25.0e9, rhoA=1400.0, ks=4.48e8, L=16.0,
               zeta=7.0e-4, speed_ratio=0.8, speed_reference_vc=None, n_spans=32, elements_per_span=4,
               sponge=0.0, sponge_start=0.5, zs=1.0):
    """Return (model, shift matrix, speed).  zs (with sponge > 0): damping time of the supports relative to that of the beam.  The speed is speed_ratio times the
    Winkler critical speed of the given guideway unless a reference Vc is passed."""
    p = FEParameters(EI=EI, rhoA=rhoA, M=M, Cmag=C, L=L, ks=ks, gap=gap, R=R, zeta=zeta)
    vc = p.Vc_winkler if speed_reference_vc is None else speed_reference_vc
    beam = PeriodicBeamFE(p, n_spans=n_spans, elements_per_span=elements_per_span, periodic_ring=True)
    if sponge > 0.0:
        beam.C = sponge_damping(beam, sponge, sponge_start, zs)
    model = KarelLinearFE(beam, speed_ratio * vc)
    return model, beam.shift_matrix(model.nx), speed_ratio * vc


def sponge_damping(beam, amplification, start=0.5, zs=1.0):
    """Kelvin damping zeta(x)*K with zeta raised smoothly on the far side of the ring.

    The mass stays near the middle of the ring (the state is shifted back by one
    span every period), so the opposite side only carries waves that have left
    the vehicle.  Without extra damping they travel around the ring and return,
    which makes the multipliers depend on the ring length.  zeta grows
    quadratically from its physical value at the relative distance ``start``
    (0 = vehicle, 1 = opposite point) to (1 + amplification) times that value.
    """
    from karel_fe_core import beam_element_matrices
    p = beam.p
    ring = beam.n_spans * p.L
    xc = 0.5 * beam.x_nodes[-1] + 0.5 * p.L

    def zeta_at(x):
        d = abs(x - xc)
        d = min(d, ring - d) / (0.5 * ring)
        s = max(0.0, (d - start) / (1.0 - start))
        return p.zeta * (1.0 + amplification * s * s)

    _, ke = beam_element_matrices(p.EI, p.rhoA, beam.le)
    C = np.zeros((beam.ndof_full, beam.ndof_full))
    for e in range(beam.n_spans * beam.elements_per_span):
        node2 = (e + 1) % beam.n_nodes
        idx = np.array([2 * e, 2 * e + 1, 2 * node2, 2 * node2 + 1])
        C[np.ix_(idx, idx)] += zeta_at((e + 0.5) * beam.le) * ke
    for span in range(beam.n_spans):
        node = span * beam.elements_per_span
        C[2 * node, 2 * node] += zeta_at(node * beam.le) * zs * p.ks
    return C[np.ix_(beam.keep, beam.keep)]


def floquet_multipliers(model, shift, Kp, Kd, steps=160):
    T = model.p.L / model.V
    dt = T / steps
    eye = np.eye(model.nx)
    Phi = eye.copy()
    for j in range(steps):
        A = model.state_matrix((j + 0.5) * dt, Kp, Kd)
        Phi = np.linalg.solve(eye - 0.5 * dt * A, (eye + 0.5 * dt * A) @ Phi)
    return np.linalg.eigvals(shift @ Phi)


def spectral_radius(model, shift, Kp, Kd, steps=160):
    return float(np.max(np.abs(floquet_multipliers(model, shift, Kp, Kd, steps))))
