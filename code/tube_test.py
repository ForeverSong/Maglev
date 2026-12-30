"""Simulated commissioning test of the evacuated steel tube: what the three records of Section 6.6 are for the shell of tube_shell.py.

  d  static change of the vertical diameter at mid-span under a known load on the area of the magnet
  f  first natural frequency with all spans in phase (ovalisation of the wall between the columns, with the vacuum)
  x  damping ratio of this mode
Usage (checks, a few seconds):   python tube_test.py
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import tube_shell as ts  # noqa: E402


def deflection(p, x0=0.5, J=40, nq=60):
    """Change of the vertical diameter per unit load, load at x0 spans from a column: sum over the Bloch wavenumbers q (midpoint rule)."""
    K, j = 2.0 * np.pi / p.L, np.arange(-J, J + 1)[:, None]
    kap = K * (np.arange(nq) + 0.5) / (2 * nq) + K * j                  # half of the Brillouin zone; the integrand is even in q
    phase = np.exp(1j * kap * x0 * p.L)
    A = B = C = D = 0.0                                                 # load to diameter, load to column, column to column, column to diameter
    for n in range(p.Nc + 1):
        s = 1.0 / ts.stiffness(p, n, kap, np.zeros_like(kap), damping=False).real
        f, g, d = ts.patch(n, kap, p.lm, p.bm, p.Rt), ts.patch(n, kap, p.ls, p.bs, p.Rt), 1.0 + (-1.0) ** n
        A, B, C, D = A + f * d * s, B + (-1.0) ** n * f * g * s, C + g * g * s, D + (-1.0) ** n * g * d * s
    r = (B * phase).sum(axis=0) / p.L / (1.0 / p.ks + C.sum(axis=0) / p.L)   # reaction of the columns per unit load
    return float(((A.sum(axis=0) - (r * (D * phase.conj()).sum(axis=0)).real) / p.L).mean())


def mode(p, J=30):
    """Complex natural frequency (rad/s) of the lowest mode with all spans in phase: 1/ks + (1/L) sum_j C(2 pi j / L, w) = 0."""
    kap = 2.0 * np.pi / p.L * np.arange(-J, J + 1)

    def chi(w, damping):
        w = np.full(kap.shape, w, dtype=complex if damping else float)
        s = 1.0 / (p.ks * (1.0 + 1j * w[0] * p.zeta if damping else 1.0))
        return s + ts.modal(p, kap, w, "C")["C"].sum() / p.L if damping else (s + sum((ts.patch(n, kap, p.ls, p.bs, p.Rt) ** 2 / ts.stiffness(p, n, kap, w, damping=False).real).sum()
                                                                                      for n in range(p.Nc + 1)) / p.L)

    lo, hi = 1e-2, float(ts.phase_speed(p, 2, np.array([1e-9]))[0]) * (1 - 1e-9)    # between the translation at rest and the cut-on of the ovalisation
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if chi(mid, False) < 0 else (lo, mid)
    w = 0.5 * (lo + hi) * (1.0 + 0.01j)
    for _ in range(30):                                                 # Newton for the damped mode
        f, h = chi(w, True), 1e-5 * abs(w)
        dw = f * 2 * h / (chi(w + h, True) - chi(w - h, True))
        w = w - dw
        if abs(dw) < 1e-10 * abs(w):
            break
    return w


def observables(p):
    """ln of (d, f, x)."""
    w = mode(p)
    return np.log([deflection(p), abs(w), w.imag / abs(w)])


if __name__ == "__main__":
    out = open(os.path.join(sys.argv[1], "check_tube_test.txt"), "w", encoding="utf-8") if len(sys.argv) > 1 else None        # <results dir>

    def say(*x):
        print(*x)
        if out:
            print(*x, file=out)

    for h in (0.022, 0.016):
        p = ts.tube(h=h)
        o, e = observables(p), []
        for k in ("ks", "EI", "rhoA", "zeta"):
            a, b = (observables(ts.tube(h=h, **{k: getattr(p, k) * f})) for f in (1.005, 0.995))
            e.append((a - b) / np.log(1.005 / 0.995))
        say("wall %g mm: %.2f mm under 7650 kg, %.2f Hz (cut-on %.2f Hz), damping ratio %.4f" % (1e3 * h, np.exp(o[0]) * 7650 * 9.81e3, np.exp(o[1]) / 2 / np.pi, ts.phase_speed(p, 2, np.array([1e-9]))[0] / 2 / np.pi, np.exp(o[2])))
        say("   elasticities of (d, f, x) with respect to ks, EI, rhoA, zeta:", "; ".join(" ".join("%+.3f" % y for y in x) for x in e))
        say("   convergence: d %+.1e (J), %+.1e (q); f %+.1e" % (deflection(p, J=80) / deflection(p) - 1, deflection(p, nq=240) / deflection(p) - 1, abs(mode(p, 60)) / abs(mode(p)) - 1))
