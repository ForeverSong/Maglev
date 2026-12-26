"""Random variables, limit state and reliability frontiers for levitation stability.

Limit state on one Kd row:  g(x; Kp) = Kp*(Kd, x) - Kp,
where Kp*(Kd, x) is the lowest destabilising crossing above the divergence
boundary (prob_stability.crossings).  Failure <=> g <= 0.  At every gain
point used in the paper this is equivalent to N_u >= 1 (checked against the
full count in run_mc.py).

Reliability frontier for a target beta_t on row Kd:  the largest Kp with
beta(Kp) >= beta_t, obtained by inverse FORM:
    Kp_beta = min_{||u|| = beta_t} Kp*(Kd, x(u)),
solved with the hybrid mean-value iteration u <- -beta_t * grad / |grad|.
"""
from __future__ import annotations
import math
import os
import sys
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import prob_stability as ps                       # noqa: E402
from karel_hill import KarelParameters            # noqa: E402


# --------------------------------------------------------------------------
# Random variables (random-variable table of the manuscript)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RV:
    name: str          # attribute of KarelParameters, or "V" for the speed factor
    level: str         # "vehicle" or "guideway"
    dist: str          # "uniform", "normal", "lognormal"
    mean_factor: float = 1.0
    cov: float = 0.0   # coefficient of variation
    half_width: float = 0.0  # uniform: relative half width

    def x_factor(self, u):
        """Multiplicative factor on the nominal value for a standard normal u."""
        u = np.asarray(u, dtype=float)
        if self.dist == "uniform":
            return self.mean_factor * (1.0 + self.half_width * (2.0 * norm.cdf(u) - 1.0))
        if self.dist == "normal":
            return self.mean_factor * (1.0 + self.cov * u)
        if self.dist == "lognormal":
            s = math.sqrt(math.log(1.0 + self.cov ** 2))
            return self.mean_factor * np.exp(s * u - 0.5 * s * s)
        raise ValueError(self.dist)

    @property
    def cov_effective(self):
        return self.half_width / math.sqrt(3.0) if self.dist == "uniform" else self.cov


# Vehicle mass.  Radeck et al. (2024), Table 12: passengers and baggage are 2100 kg of the 15000 kg fully loaded
# pod; interior and life support (1470 kg, listed under "payload" there) are fixed by the number of seats and do
# not change with occupancy.  With the occupancy uniform between empty and full and the nominal M taken as the
# mean, M is uniform with relative half width s / (2 - s), s = 2100 / 15000, i.e. +-7.53 % (CoV 0.043).
# Results computed before 2026-12-17 used +-13.5 % (the whole 23.8 % read as variable payload); they are kept
# under their old file names and can be reproduced with the environment variable RESS_M_HALF_WIDTH=0.135.
PAYLOAD_SHARE = 2100.0 / 15000.0
M_HALF_WIDTH = float(os.environ.get("RESS_M_HALF_WIDTH", PAYLOAD_SHARE / (2.0 - PAYLOAD_SHARE)))

VEHICLE = (
    RV("M", "vehicle", "uniform", half_width=M_HALF_WIDTH),   # empty ... full, see above
    RV("C", "vehicle", "normal", cov=0.05),
    RV("R", "vehicle", "uniform", half_width=0.157),   # +-40 K coil temperature, copper
    RV("gap", "vehicle", "normal", cov=0.02),
)
GUIDEWAY = (
    RV("ks", "guideway", "lognormal", cov=0.25),
    RV("EI", "guideway", "lognormal", cov=0.05),
    RV("rhoA", "guideway", "normal", cov=0.05),
    RV("zeta", "guideway", "lognormal", cov=0.40),
    RV("V", "guideway", "normal", cov=0.01),          # speed tolerance, outer level (changes the table)
)


def vehicle_spec(rvs=VEHICLE):
    """Short text description of the vehicle-level distributions, stored with every result file."""
    return "; ".join("%s %s %s" % (rv.name, rv.dist, ("hw=%.5f" % rv.half_width) if rv.dist == "uniform"
                                    else ("cov=%.5f" % rv.cov)) for rv in rvs)


def check_result_dir(outdir, key="m_half_width"):
    """Refuse to add results to a folder that holds results computed with another vehicle mass model."""
    import glob
    files = sorted(glob.glob(os.path.join(outdir, "g_*.npz")))
    if not files:
        return
    with np.load(files[0]) as d:
        old = float(d[key]) if key in d.files else 0.135
    if abs(old - M_HALF_WIDTH) > 1e-9:
        raise SystemExit("%s holds results with M half width %.4f, but this run uses %.4f: use another tag "
                         "(or set RESS_M_HALF_WIDTH)" % (outdir, old, M_HALF_WIDTH))


def vehicle_params(u, p0=None, rvs=VEHICLE):
    """KarelParameters with the vehicle-level variables set from standard normal u."""
    p0 = p0 or KarelParameters()
    kw = {rv.name: getattr(p0, rv.name) * float(rv.x_factor(ui)) for rv, ui in zip(rvs, u)}
    return replace(p0, **kw)


# --------------------------------------------------------------------------
# Limit state
# --------------------------------------------------------------------------
def boundary(tab, pp, kd_values):
    """Kp*(Kd) and the mechanism of the defining crossing for every Kd value.

    Returns (kp_star, omega_fraction) where omega_fraction is Omega*/omega1 of
    the crossing (0: static or T-type, 0.5: 2T parametric resonance, else
    Hopf-type).  nan if no destabilising crossing was found."""
    kd_values = np.atleast_1d(np.asarray(kd_values, dtype=float))
    frac, V = tab["frac"], float(tab["V"])
    ev = ps.eig_sweep(pp, V, frac * 2.0 * np.pi * V / pp.L, tab["H"], tab["cp"], kd_values,
                      int(tab["N"]), int(tab["cp_order"]), int(tab["gamma_order"]))
    kdiv = pp.R * math.sqrt(pp.M * pp.g / pp.C)
    kp = np.full(len(kd_values), np.nan)
    fr = np.full(len(kd_values), np.nan)
    for j in range(len(kd_values)):
        cr = [c for c in ps.crossings(ps.track_branches(ev[j]), frac) if c[1] > 0 and c[0] > 1.5 * kdiv]
        if cr:
            c = min(cr, key=lambda c: c[0])
            kp[j], fr[j] = c[0], c[3]
    return kp, fr


def mechanism(fr):
    """0: static / T, 1: Hopf-type, 2: 2T parametric resonance."""
    fr = np.asarray(fr)
    return np.where(fr == 0.0, 0, np.where(fr == 0.5, 2, 1))


# --------------------------------------------------------------------------
# Inverse FORM for the reliability frontier
# --------------------------------------------------------------------------
def frontier_row(tab, kd, beta_targets, rvs=VEHICLE, p0=None, h=0.05, iters=8, tol=1e-4):
    """Frontier Kp_beta for each target beta on one Kd row.

    Returns a list of dicts with kp, u (design point), alpha (unit vector),
    mechanism fraction, number of iterations and a convergence flag."""
    p0 = p0 or KarelParameters()
    n = len(rvs)

    def f(u):
        k, fr = boundary(tab, vehicle_params(u, p0, rvs), [kd])
        return k[0], fr[0]

    def grad(u, f0):
        g = np.zeros(n)
        for i in range(n):
            du = np.zeros(n); du[i] = h
            g[i] = (f(u + du)[0] - f(u - du)[0]) / (2.0 * h)
        return g

    k0, fr0 = f(np.zeros(n))
    out = []
    for bt in beta_targets:
        if not np.isfinite(k0):
            out.append(dict(beta=bt, kp=np.nan, u=np.full(n, np.nan), alpha=np.full(n, np.nan), fr=np.nan, it=0, ok=False))
            continue
        if bt == 0.0:
            out.append(dict(beta=0.0, kp=k0, u=np.zeros(n), alpha=np.full(n, np.nan), fr=fr0, it=0, ok=True))
            continue
        u = np.zeros(n)
        kprev, ok, it = np.inf, False, 0
        for it in range(1, iters + 1):
            fu = f(u)[0]
            g = grad(u, fu)
            if not np.all(np.isfinite(g)) or np.linalg.norm(g) == 0.0:
                break
            alpha = g / np.linalg.norm(g)
            u = -bt * alpha
            kcur, frc = f(u)
            if abs(kcur - kprev) <= tol * abs(kcur):
                ok = True
                break
            kprev = kcur
        out.append(dict(beta=bt, kp=kcur, u=u, alpha=alpha, fr=frc, it=it, ok=ok))
    return out


def form_beta_at(kp, kd, tab, rvs=VEHICLE, p0=None, iters=10, h=0.05):
    """FORM reliability index of one gain point (HL-RF on g = Kp*(u) - Kp)."""
    p0 = p0 or KarelParameters()
    n = len(rvs)

    def g(u):
        k, _ = boundary(tab, vehicle_params(u, p0, rvs), [kd])
        return k[0] - kp

    u = np.zeros(n)
    for _ in range(iters):
        g0 = g(u)
        gr = np.array([(g(u + h * e) - g(u - h * e)) / (2 * h) for e in np.eye(n)])
        un = (gr @ u - g0) / (gr @ gr) * gr
        if np.linalg.norm(un - u) < 1e-4:
            u = un
            break
        u = un
    beta = float(np.sign(g(np.zeros(n))) * np.linalg.norm(u))
    return beta, u
