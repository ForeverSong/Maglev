"""Nominal boundary of the evacuated steel tube with a frequency-independent loss factor of the wall instead of viscous damping (Section 6.1,
Supplement S11).

The wall has the complex modulus E (1 + i eta sign(w)) instead of E (1 + i w zeta); the columns keep their viscous damping.  eta = zeta w2 matches both
models at the cut-on frequency w2 of the ovalisation of the wall of 22 mm; 0.002 is the loss factor of steel of Huber (2024), Table 3.1.

Usage (from the code folder):   python check_tube_damping.py <results dir> [n_processes]          (about 2 min with 12 processes)
Output: check_tube_damping.txt
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

W2 = 48.7                                                               # rad/s
ETA = (None, 0.0166, 0.0083, 0.004, 0.002)                              # None: viscous, as in the paper


def part(a):
    """Compliances at some frequencies."""
    h, eta, frac, fine = a
    import tube_shell as ts
    p, kw = ts.tube(h=1e-3 * h), {}
    if eta is not None:
        full = ts.rational
        ts.rational = lambda q, n, w: full(replace(q, zeta=eta / np.maximum(np.abs(w), 1e-9)), n, w)
        c = fine * max(0.0166 / eta, 1.0)
        kw = dict(dens=40.0 * c, per=int(35 * c))
    try:
        return ts.build(p, 1000.0 / 3.6, frac=frac, N=6, **kw)
    finally:
        if eta is not None:
            ts.rational = full


def main(tmp, nproc=12):
    from multiprocessing import Pool
    import tube_shell as ts
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell16"
    import run_tube as rt
    t0, V, L = time.time(), rt.SPEED, []
    fr, _ = tm.fractions(V, 16.0, (tm.CONFIGS[1],))
    cases = [(h, e, 1.0) for h in (16, 22) for e in ETA] + [(h, 0.002, 2.0) for h in (16, 22)]
    M = 6
    with Pool(nproc) as pool:
        r = pool.map(part, [(h, e, fr[i::M], f) for h, e, f in cases for i in range(M)], chunksize=1)
    L.append("Kd (1e4 V s/m): " + " ".join("%8.2g" % (x / 1e4) for x in rt.ROWS))
    for k, (h, e, f) in enumerate(cases):
        q = r[k * M:(k + 1) * M]
        H = np.empty((len(fr),) + q[0]["H"].shape[1:], dtype=complex)
        for i in range(M):
            H[i::M] = q[i]["H"]
        tab, p = dict(q[0], H=H, frac=fr), ts.tube(h=1e-3 * h)
        for c in (0, 1):
            s = rt.setting(c, p.M)
            lo, hi, fx, n0 = tm.windows(p, tab, *s)
            L.append("wall %d mm, configuration %d, %s%s: boundary (1e5 V/m) %s | reference count %s"
                     % (h, c, "viscous" if e is None else "loss factor %.4f" % e, "" if f == 1 else ", grid x %g" % f, " ".join("%8.3g" % (x / 1e5) for x in hi), " ".join("%d" % x for x in n0)))
    with open(os.path.join(tmp, "check_tube_damping.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
