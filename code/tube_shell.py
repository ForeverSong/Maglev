"""Compliances gamma_l(Omega + k omega1) of a thin-walled steel tube on periodic supports, with the deformation of its cross-section
(Section 6.1, Supplement S11).

The tube is an infinite cylindrical shell (Sanders-Koiter theory; radius Rt, wall thickness h) whose radial displacement is expanded in the
circumferential modes cos(n theta), n = 0..Nc.  For exp(i (w t - kappa x)) the axial and circumferential displacements are eliminated, which leaves
one dynamic stiffness S_n(kappa, w) per mode.  n = 1 is a beam; the modes n >= 2 deform the wall.  The pressure difference p0 between the outside
and the vacuum inside compresses the wall and lowers S_n by pi p0 (n^2 - 1) (ring theory: collapse at p0 = 3 D / Rt^3 with n = 2).
The magnet pulls at the top (theta = 0) over the length lm and the width bm of its poles and responds to the mean displacement of this area; the
columns support the tube at the bottom (theta = pi) every L metres over ls x bs with the spring ks.  With
    A = sum f_n^2 / S_n  (top to top),   B = sum (-1)^n f_n s_n / S_n  (top to bottom),   C = sum s_n^2 / S_n  (bottom to bottom),
f_n, s_n the projections of the two areas on mode n (and on kappa), the reaction of the supports gives, as for the beam (gamma_fast.py),
    gamma_l(Omega + k omega1) = 1/(2 pi V) int [delta_l0 A(kappa_k) - B(kappa_k) B(kappa_{k+l}) c(w)] dw,
    c = 1/L / (1/ks(w) + (1/L) sum_j C(kappa_j)),       kappa_j = (w - Omega)/V - 2 pi j / L.
The material damping is of Kelvin-Voigt type, E (1 + i w zeta), as for the beam, or E (1 + i eta sign(w)) for eta > 0.  1/S_n is a ratio of polynomials in kappa^2, whose coefficients are
computed once per frequency w; about 0.1 s per Omega.

Usage (checks, about 75 s with 12 processes):   python tube_shell.py <results dir> [n_processes]          -> check_tube_shell.txt
"""
from __future__ import annotations
import os
import sys
from dataclasses import dataclass

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
from karel_hill import KarelParameters  # noqa: E402

P_ATM, ZETA = 101325.0, 33498.0 / 9.82e7


@dataclass
class ShellTube(KarelParameters):
    """Steel tube; EI = E pi Rt^3 h and rhoA = 2 pi Rt h rho define E and rho, so that they can be varied like the properties of the beam."""
    nu: float = 0.3
    h: float = 0.016
    Rt: float = 1.25
    p0: float = P_ATM
    lm: float = 3.0
    bm: float = 0.25
    ls: float = 1.0
    bs: float = 1.0
    Nc: int = 12
    eta: float = 0.0                                                    # frequency-independent loss factor of the wall; 0: viscous damping

    def loss(self, w):
        return 1j * w * self.zeta if self.eta == 0.0 else 1j * self.eta * np.sign(w)

    @property
    def Es(self):
        return self.EI / (np.pi * self.Rt ** 3 * self.h)

    @property
    def rho(self):
        return self.rhoA / (2.0 * np.pi * self.Rt * self.h)


def tube(**kw):
    """Tube of Huber (2024), Table 3.1 (dimensions of the European Hyperloop Center): Rt = 1.25 m, h = 16 mm, spans of 16 m, columns of
    9.82e7 N/m^2 times the span, diameter 1 m; zeta is the ratio of damping to stiffness of these columns, 33498 / 9.82e7 s.  Magnet: poles of
    3 m x 0.25 m, which carry the nominal vehicle with a mean flux density of 0.5 T."""
    h, R = kw.get("h", 0.016), kw.get("Rt", 1.25)
    d = dict(EI=210e9 * np.pi * R ** 3 * h, rhoA=7850.0 * 2 * np.pi * R * h, ks=9.82e7 * 16.0, zeta=ZETA, L=16.0)
    d.update(kw)
    return ShellTube(**d)


def reserve(p):
    """Collapse pressure of the long tube over p0 (static ovalisation, n = 2, kappa = 0); below 1 the tube has collapsed."""
    q = np.pi * p.p0 * 3.0
    return float((stiffness(p, 2, np.zeros(1), np.zeros(1), damping=False)[0].real + q) / q)


def stiffness(p, n, kap, w, damping=True):
    """Dynamic stiffness S_n (N/m per unit length) of mode n for the radial displacement."""
    R, k, nu = p.Rt, p.h ** 2 / (12.0 * p.Rt ** 2), p.nu
    lam, lam2 = kap * R, (kap * R) ** 2
    a, b2 = 0.5 * (1.0 - nu), 2.0 * (1.0 - nu) * k
    e = p.Es * ((1.0 + p.loss(w)) if damping else 1.0)
    m = p.rho * (1.0 - nu ** 2) * R ** 2 * w ** 2 / e
    if n == 0:                                                        # v decouples
        L11, L13, L33 = lam2 - m, -nu * lam, 1.0 + k * lam2 ** 2 - m
        q = L33 - L13 ** 2 / L11
        c = 2.0
    else:
        L11 = lam2 + a * n * n + b2 * n * n / 16.0 - m
        L12 = -(nu + a) * lam * n + b2 * 3.0 / 16.0 * lam * n
        L13 = -nu * lam + b2 * 0.25 * lam * n * n
        L22 = n * n + a * lam2 + k * n * n + b2 * 9.0 / 16.0 * lam2 - m
        L23 = n + k * (n ** 3 + nu * lam2 * n) + b2 * 0.75 * lam2 * n
        L33 = 1.0 + k * (lam2 + n * n) ** 2 - m
        # b2 lam2 n^2 of the twist is contained in (lam2 + n^2)^2: 2 nu + 2 (1 - nu) = 2
        det = L11 * L22 - L12 ** 2
        q = L33 - (L13 ** 2 * L22 - 2.0 * L12 * L13 * L23 + L23 ** 2 * L11) / det
        c = 1.0
    return c * np.pi * e * p.h / ((1.0 - nu ** 2) * R) * q - np.pi * p.p0 * (n * n - 1.0 if n else 0.0)


def patch(n, kap, l, b, Rt):
    """Mean of cos(n theta) exp(-i kappa x) over the area l x b centred on the line of the mode's crest."""
    return np.sinc(kap * l / (2.0 * np.pi)) * np.sinc(n * b / (2.0 * Rt) / np.pi)


def modal(p, kap, w, parts="ABC"):
    """A, B, C of the module docstring for arrays kap, w (broadcast)."""
    out = {q: 0.0 for q in parts}
    for n in range(p.Nc + 1):
        s = 1.0 / stiffness(p, n, kap, w)
        f, g = patch(n, kap, p.lm, p.bm, p.Rt), patch(n, kap, p.ls, p.bs, p.Rt)
        if "A" in parts:
            out["A"] = out["A"] + f * f * s
        if "B" in parts:
            out["B"] = out["B"] + (-1) ** n * f * g * s
        if "C" in parts:
            out["C"] = out["C"] + g * g * s
    return out


def line_support(p, V, Omega, kf, kmax=40.0, dk=2.0e-4, cf=0.0):
    """Response at the top to the load moving at V if the supports are smeared to a foundation kf (N/m^2) along the bottom line (Huber's model)."""
    kap = np.arange(-kmax, kmax, dk) + 0.5 * dk
    w = Omega + kap * V
    m = modal(p, kap, w)
    f = kf + 1j * w * cf
    return np.sum(m["A"] - m["B"] ** 2 * f / (1.0 + f * m["C"])) * dk / (2.0 * np.pi)


def rational(p, n, w):
    """1 / S_n = (d0 + d1 x + d2 x^2) / (n0 + n1 x + ... + n4 x^4), x = (kappa Rt)^2: coefficients at the frequencies w (same terms as stiffness)."""
    k, nu = p.h ** 2 / (12.0 * p.Rt ** 2), p.nu
    a, b2 = 0.5 * (1.0 - nu), 2.0 * (1.0 - nu) * k
    e = p.Es * (1.0 + p.loss(w))
    m = p.rho * (1.0 - nu ** 2) * p.Rt ** 2 * w ** 2 / e
    c = np.pi * e * p.h / ((1.0 - nu ** 2) * p.Rt)
    one = np.ones_like(m)
    if n == 0:                                                        # S = 2 c (L33 - nu^2 x / (x - m))
        t = 1.0 - m
        return [-m, one, 0.0 * one], [-2.0 * c * m * t, 2.0 * c * (t - nu ** 2), -2.0 * c * m * k, 2.0 * c * k * one, 0.0 * one]
    c11 = a * n * n + b2 * n * n / 16.0 - m
    c12, c13 = n * (b2 * 3.0 / 16.0 - nu - a), b2 * 0.25 * n * n - nu
    d22, c22 = a + b2 * 9.0 / 16.0, n * n * (1.0 + k) - m
    d23, c23 = n * (k * nu + 0.75 * b2), n + k * n ** 3
    e0, e1, e2 = 1.0 + k * n ** 4 - m, 2.0 * k * n * n, k
    d0, d1, d2 = c11 * c22, c22 + c11 * d22 - c12 ** 2, d22 * one
    q0 = c23 ** 2 * c11
    q1 = c13 ** 2 * c22 - 2.0 * c12 * c13 * c23 + 2.0 * c23 * d23 * c11 + c23 ** 2
    q2 = c13 ** 2 * d22 - 2.0 * c12 * c13 * d23 + d23 ** 2 * c11 + 2.0 * c23 * d23
    q3 = d23 ** 2
    P = np.pi * p.p0 * (n * n - 1.0)
    return [d0, d1, d2], [c * (e0 * d0 - q0) - P * d0, c * (e0 * d1 + e1 * d0 - q1) - P * d1, c * (e0 * d2 + e1 * d1 + e2 * d0 - q2) - P * d2,
                          c * (e1 * d2 + e2 * d1 - q3), c * e2 * d2]


def grid(p, V, kmax=14.0, dens=40.0, om=25.0, per=35):
    """Frequencies up to kmax V and weights of the midpoint rule in s, ds/dw = dens / (1 + (w/om)^2) + per / omega1: spacing 1/dens at low
    frequencies, where the ovalisation is weakly damped, and omega1 / per above; the damping of the modes grows as w^2."""
    dens = dens * min(max(ZETA / p.zeta, 1.0), 5.0)                    # finer for weaker damping
    wmax, D = kmax * V, per * p.L / (2.0 * np.pi * V)
    f = lambda w: dens * om * np.arctan(w / om) + D * w
    n = int(np.ceil(f(wmax)))
    s = f(wmax) * (np.arange(n) + 0.5) / n
    w = np.interp(s, f(np.linspace(0.0, 1.0, 20001) ** 3 * wmax), np.linspace(0.0, 1.0, 20001) ** 3 * wmax)
    for _ in range(4):
        w = w - (f(w) - s) / (dens / (1.0 + (w / om) ** 2) + D)
    q = f(wmax) / n / (dens / (1.0 + (w / om) ** 2) + D)
    return np.concatenate([-w[::-1], w]), np.concatenate([q[::-1], q])


class Table:
    """Quantities that do not depend on Omega; the frequencies are treated in blocks that fit into the cache."""

    def __init__(self, p, V, J=30, block=192, **kw):                   # J: spans on either side in the sum over the supports
        self.p, self.V, self.J = p, V, J
        w, wt = grid(p, V, **kw)
        self.blocks = []
        an, bn = (np.array([np.sinc(n * b / (2.0 * p.Rt) / np.pi) for n in range(p.Nc + 1)]) for b in (p.bm, p.bs))
        for i in range(0, len(w), block):
            v = w[i:i + block]
            self.blocks.append((v, wt[i:i + block] / (2.0 * np.pi * V), 1.0 / (p.ks * (1.0 + 1j * v * p.zeta)), [rational(p, n, v) for n in range(p.Nc + 1)]))
        self.fa, self.fb, self.fc = an ** 2, an * bn * (-1.0) ** np.arange(p.Nc + 1), bn ** 2
        self.size = len(w)

    def gamma(self, Omega, kmax, G, half=False):
        """gamma_l(Omega + k omega1), shape (2 kmax + 1, 2 G + 1).  half: Omega = omega1/2, where the supports -J-1..J form the symmetric sum."""
        p, J, K = self.p, self.J + int(half), 2.0 * np.pi / self.p.L
        j, near = np.arange(-J, self.J + 1)[:, None], kmax + G
        full, dia = np.zeros((2 * kmax + 1, 2 * near + 1), dtype=complex), np.zeros(2 * kmax + 1, dtype=complex)
        for w, q, ck, R in self.blocks:
            kap = (w - Omega)[None, :] / self.V - K * j
            x = (kap * p.Rt) ** 2
            A, B, C = (np.zeros(x.shape, dtype=complex) for _ in range(3))
            for n, (d, u) in enumerate(R):
                y = ((d[2] * x + d[1]) * x + d[0]) / ((((u[4] * x + u[3]) * x + u[2]) * x + u[1]) * x + u[0])
                A += self.fa[n] * y
                B += self.fb[n] * y
                C += self.fc[n] * y
            f, g = np.sinc(kap * (p.lm / (2.0 * np.pi))), np.sinc(kap * (p.ls / (2.0 * np.pi)))
            c = 1.0 / p.L / (ck + (C * g * g).sum(axis=0) / p.L)
            B = (B * f * g)[J - near:J + near + 1]
            m = slice(near - kmax, near + kmax + 1)
            full += (B[m] * (q * c)) @ B.T
            dia += (((A * f * f)[J - kmax:J + kmax + 1] - c * B[m] ** 2) * q).sum(axis=1)
        out = np.empty((2 * kmax + 1, 2 * G + 1), dtype=complex)
        for i, k in enumerate(range(-kmax, kmax + 1)):
            out[i] = -full[i, near + k - G:near + k + G + 1]
            out[i, G] = dia[i]
        return out


def build(p, V, frac=None, N=6, cp_order=9, gamma_order=16, n_interior=60, J=30, sym=False, **kw):
    """Table as gamma_fast.build.  sym: symmetric sum over the supports at Omega = omega1/2.  Without it the eigenvalues that are real there keep an
    imaginary part of the order of the truncation, which for J = 30 can exceed the tolerance of prob_stability.crossings (check_tube_half.py)."""
    import prob_stability as ps
    frac = ps.omega_fractions(n_interior) if frac is None else np.asarray(frac)
    G, om1 = max(gamma_order, cp_order + N + 2), 2.0 * np.pi * V / p.L
    t = Table(p, V, J=max(J, N + G + 3), **kw)
    H = np.array([t.gamma(f * om1, N, G, half=sym and f == 0.5) for f in frac])
    return dict(H=H, cp=t.gamma(0.0, 0, cp_order)[0], frac=frac, V=float(V), N=N, gamma_order=G, cp_order=cp_order,
                EI=p.EI, rhoA=p.rhoA, ks=p.ks, L=p.L, zeta=p.zeta)


def reduce(tab, N):
    """The same table with fewer harmonics."""
    d = int(tab["N"]) - N
    G = max(16, int(tab["cp_order"]) + N + 2)
    g = int(tab["gamma_order"]) - G
    return dict(tab, H=tab["H"][:, d:tab["H"].shape[1] - d, g:tab["H"].shape[2] - g], N=N, gamma_order=G)


def phase_speed(p, n, kap):
    """Frequency of the free wave of mode n for the wavenumbers kap (bisection on S_n = 0 without damping)."""
    lo, hi = np.full_like(kap, 1e-3), np.full_like(kap, 6000.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = stiffness(p, n, kap, mid, damping=False).real > 0
        lo, hi = np.where(s, mid, lo), np.where(s, hi, mid)
    return lo


def energy(p, n, k, w):
    """Dynamic stiffness of mode n (n >= 1) by quadrature over the circumference and one wavelength: strain and kinetic energy of the fields
    u = cos(n t) sin(k x), v = sin(n t) cos(k x), w = cos(n t) cos(k x) with the strains and changes of curvature of Sanders and Koiter; the
    amplitudes of u and v are eliminated."""
    m, R = 64, p.Rt
    t, x = np.meshgrid(2 * np.pi * (np.arange(m) + 0.5) / m, 2 * np.pi / k * (np.arange(m) + 0.5) / m)
    ct, st, cx, sx, o = np.cos(n * t), np.sin(n * t), np.cos(k * x), np.sin(k * x), np.zeros_like(t)
    # rows: eps_x, eps_t, gamma, kappa_x, kappa_t, 2 kappa_xt; columns: u, v, w
    B = np.array([[k * ct * cx, o, o], [o, n * ct * cx / R, ct * cx / R], [-n * st * sx / R, -k * st * sx, o],
                  [o, o, k * k * ct * cx], [o, n * ct * cx / R ** 2, n * n * ct * cx / R ** 2],
                  [n * st * sx / (2 * R * R), -1.5 * k * st * sx / R, -2 * n * k * st * sx / R]])
    c = p.Es * p.h / (1 - p.nu ** 2)
    P = np.array([[1, p.nu, 0], [p.nu, 1, 0], [0, 0, (1 - p.nu) / 2]])
    E = c * np.block([[P, np.zeros((3, 3))], [np.zeros((3, 3)), p.h ** 2 / 12 * P]])
    dA = 2 * np.pi * R / m ** 2 * 2.0                                   # per unit length; the mean of cos^2(k x) is 1/2
    K = np.einsum("iaxy,ij,jbxy->ab", B, E, B) * dA
    N = np.array([ct * sx, st * cx, ct * cx])
    K = K - np.diag([p.rho * p.h * w * w * (f * f).sum() * dA for f in N])
    return K[2, 2] - K[2, :2] @ np.linalg.solve(K[:2, :2], K[:2, 2]) - np.pi * p.p0 * (n * n - 1)


def _part(a):
    kind, x = a
    F, pt = 7650 * 9.81, dict(lm=0.0, bm=0.0, ls=0.0, bs=0.0)
    if kind == "free":                                                 # cut-on frequencies and lowest phase speeds
        kap, L = np.linspace(1e-3, 6.0, 6000), []
        for h in (0.016, 0.022):
            for p0 in (0.0, P_ATM):
                p = tube(h=h, p0=p0)
                w = [phase_speed(p, n, kap) for n in range(2, 7)]
                L.append("wall %g mm, vacuum %d: cut-on frequency (rad/s) / lowest phase speed (m/s): %s%s"
                         % (1e3 * h, p0 > 0, ", ".join("n=%d %.1f / %.0f" % (n, v[0], np.min(v / kap)) for n, v in zip(range(2, 7), w)), "; collapse pressure %.2f atm" % reserve(p) if p0 > 0 else ""))
        return L
    if kind == "energy":                                               # S_n against the quadrature of the energy with the Sanders-Koiter strains
        e = [np.abs(energy(tube(h=h), n, k, w) / stiffness(tube(h=h), n, np.array([k]), w, damping=False)[0].real - 1)
             for h in (0.016, 0.022) for n in range(1, 13) for k in (0.05, 0.3, 1.0, 3.0) for w in (0.0, 50.0, 400.0)]
        return ["dynamic stiffness against the quadrature of the energy, n = 1..12, kappa = 0.05-3 1/m, up to 400 rad/s: largest relative difference %.1e" % max(e)]
    if kind == "speed":                                                # peak of the steady deflection of Huber's model
        h, p0, v = x
        p = tube(h=h, p0=p0, Nc=6, **pt)
        return [(h, p0, u, abs(line_support(p, u, 0.0, 9.82e7, cf=33498.0, kmax=25.0, dk=5e-4)) * F * 1e3) for u in v]
    h, frac, ref = x                                                   # convergence of the integration
    p, V = tube(h=h), 1000 / 3.6
    a, b = (build(p, V, frac=[frac], **k)["H"][0] for k in ({}, ref))
    k = (frac + np.arange(-6, 7)[:, None]) ** 2
    return ["wall %g mm, Omega/omega1 %.2f: default grid against %s: %.1e" % (1e3 * h, frac, ref, np.abs((a - b) * k).max() / np.abs(b * k).max())]


def main(tmp, nproc=12):
    import time
    from multiprocessing import Pool
    t0 = time.time()
    J = [("free", 0), ("energy", 0)] + [("grid", (h, f, dict(kmax=20.0, dens=100.0, per=80))) for h in (0.016, 0.022) for f in (0.03, 0.27)]
    S = [("speed", (h, p0, np.arange(10.0 + i, 554.0, 32.0))) for h in (0.016, 0.022) for p0 in (0.0, P_ATM) for i in range(0, 32, 4)]
    with Pool(nproc) as pool:
        r, q = pool.map_async(_part, J, chunksize=1), pool.map(_part, S, chunksize=1)
        L = [y for x in r.get() for y in x]
    q = sorted(y for x in q for y in x)
    lam = (6.7e-3 * 9.82e7 / (4 * 0.9 * 210e9 * np.pi * 1.25 ** 3 * .016)) ** .25
    for h in (0.016, 0.022):
        for p0 in (0.0, P_ATM):
            v, y = np.array([(u, w) for h_, p, u, w in q if p == p0 and h_ == h]).T
            i = int(np.argmax(y))
            L.append("wall %g mm, continuous line support, point load, n <= 6, vacuum %d%s: largest steady deflection at %.0f m/s (1000 km/h is %.2f of it); %.2f mm at 10 m/s%s"
                     % (1e3 * h, p0 > 0, " (Huber: critical speed %d m/s)" % (284 if p0 > 0 else 458) if h == 0.016 else "", v[i], 1000 / 3.6 / v[i], y[0],
                        ", equivalent beam %.2f mm" % (7650 * 9.81 * lam / (2 * 6.7e-3 * 9.82e7) * 1e3) if h == 0.016 else ""))
    with open(os.path.join(tmp, "check_tube_shell.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
