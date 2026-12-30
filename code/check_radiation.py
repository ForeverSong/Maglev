"""Why does a flexible guideway admit much larger proportional gains than a rigid one?

Above a rigid guideway the PD law on the voltage of a coil with a long time constant acts on the current as
    I ~ (Kd * gap + Kp * int(gap) dt) / L,
so that the proportional gain is an integral action whose phase lag feeds energy into the oscillation:
Kp < (R/L) (Kd + ...).  On the guideway the magnet moves against the beam, whose direct compliance at the moving
contact point, gamma_0(omega), has an imaginary part: the magnet force radiates waves into the beam and works
against its damping.  This script repeats the nominal boundary at the three speeds with stored compliances and
    full     the model of the paper;
    direct   gamma_0 only (no harmonics of the support passing in the response);
    real     the real part of gamma_0 only (the beam yields but takes no energy);
    rigid    no compliance.
Runs in a few seconds and writes <results>/check_radiation.txt.

Usage:  python check_radiation.py <results>
"""
import os
import sys

import numpy as np

import reliability as rel
from karel_hill import KarelParameters

tmp = sys.argv[1]
pp = KarelParameters()
CASES = ((0.8, "gamma_table_v080.npz", [2.25, 2.4, 2.75, 3.2, 3.75, 4.25, 4.75, 5.25, 5.75]),
         (0.3, os.path.join("tables", "speed_0p30.npz"), [2.0, 2.1, 2.2, 2.3, 2.4, 2.5]),
         (1.25, os.path.join("tables", "speed_1p25.npz"), [0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0]))
lines = []
for speed, name, rows in CASES:
    tab = dict(np.load(os.path.join(tmp, name)))
    kd = np.array(rows) * 1e5
    g0 = int(tab["gamma_order"])
    om1 = 2.0 * np.pi * float(tab["V"]) / pp.L

    direct = np.zeros_like(tab["H"])
    direct[:, :, g0] = tab["H"][:, :, g0]
    real = np.zeros_like(tab["H"])
    real[:, :, g0] = tab["H"][:, :, g0].real
    variants = (("full", tab["H"]), ("direct", direct), ("real", real), ("rigid", np.zeros_like(tab["H"])))

    lines += ["nominal guideway, V/Vc = %.2f; upper end Kp* (V/m) of the stable interval and frequency Omega*/omega1 of the crossing" % speed,
             "   Kd (1e5 V s/m)  " + " ".join("%9.2f" % (k / 1e5) for k in kd)]
    kp = {}
    for name, H in variants:
        kp[name], fr = rel.boundary({**tab, "H": H}, pp, kd)
        lines.append("   %-8s Kp*    " % name + " ".join("%9.3e" % k for k in kp[name]))
        lines.append("   %-8s Omega* " % name + " ".join("%9.3f" % f for f in fr))
    L = 2.0 * pp.C / pp.gap
    rh = pp.R / L * (kd + 2.0 * pp.C * np.sqrt(pp.M * pp.g / pp.C) / pp.gap)
    lines.append("   Routh-Hurwitz   " + " ".join("%9.3e" % k for k in rh))
    for name in ("direct", "real", "rigid"):
        q = kp[name] / kp["full"]
        lines.append("   %-8s / full  " % name + " ".join("%9.3f" % x for x in q) + "  | range %.3f-%.3f" % (np.nanmin(q), np.nanmax(q)))
    # sign of the energy taken by the beam: force F e^{i w t} and deflection gamma_0 F, mean power 0.5 w |F|^2 Im(-gamma_0)
    N = int(tab["N"])
    w = (tab["frac"][:, None] + np.arange(-N, N + 1)[None, :]) * om1
    p = -w * tab["H"][:, :, g0].imag
    lines.append("   energy taken by the beam positive at %d of %d stored frequencies (|omega| up to %.1f omega1)"
                 % ((p > 0).sum(), p.size, np.abs(w).max() / om1))
out = "\n".join(lines) + "\n"
print(out)
open(os.path.join(tmp, "check_radiation.txt"), "w", encoding="utf-8").write(out)
