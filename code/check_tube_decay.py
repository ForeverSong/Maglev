"""Nominal steel tube (Section 6.2, Supplement S11, S13): decay of a small offset on the frontiers with the transient shell model, and shift of the
boundary with the wall thickness.

Usage (from the code folder):   python check_tube_decay.py <results dir> [n_processes]        about a minute with 10 processes -> check_tube_decay.npz and .txt
"""
import os
import sys
import time
from dataclasses import replace

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
os.environ["RESS_TUBE"] = "shell22"
V, L_, PARTS, THICK = 1000 / 3.6, 16.0, 4, (0.95, 0.98, 1.0, 1.02, 1.05)
SPANS = 120                                                             # length of the runs in spans


def decay(a):
    """Rate (1/s) of the envelope over the last third of the run for the gains kp of one row."""
    kp, kd, steps = a
    import nonlinear_ring as nt
    import nonlinear_shell as ns
    import run_tube as rt
    import tube_steel as st
    p = st.steel()
    R = ns.Ring(p, V, steps=steps)
    _, env, _ = nt.simulate(R, np.asarray(kp), np.full(len(kp), kd), np.inf, np.full(len(kp), 1e-5), SPANS * p.L, *rt.setting(1, p.M)[2:4], small=0.0)
    y = np.log(np.maximum(env[len(env) // 3:], 1e-14))
    n = len(y) // 2
    fit = lambda z: np.polyfit(np.arange(len(z)) * p.L / V, z, 1)[0]
    return -fit(y), -fit(y[n:])


def fractions():
    import two_mass as tm
    return tm.fractions(V, L_, (tm.CONFIGS[1],))[0]


def part(a):
    import tube_quad as tq
    import tube_steel as st
    t, i = a
    p = st.steel()
    return tq.build(replace(p, h=t * p.h), V, fractions()[i::PARTS], N=6, tol=2e-4)


def main(tmp, nproc=10):
    import results
    import run_tube as rt
    import tube_steel as st
    import two_mass as tm
    from run_lowgain import low_priority
    t0, L = time.time(), []
    f = lambda x, q="%.2f": " ".join(q % y for y in x)
    with np.load(results.path(tmp, "tube_loss")) as d, np.load(results.path(tmp, "tube_design")) as g:
        rows, nom, veh, pooled = d["rows"], d["nom_loss"], d["veh_loss"][list(d["betas"]).index(3.0)], d["pooled_loss"]
        year = nom * (1 - g["year_margins"][list(g["year_targets"]).index(1e-3)] / 100)
    kp = np.array([0.95 * nom, nom * (1 - veh / 100), pooled, year, 0.5 * nom])
    names = ("0.95 of the boundary", "beta = 3, vehicle only", "beta = 3, all", "annual target 1e-3", "0.5 of the boundary")
    fr, p = fractions(), st.steel()
    s = rt.setting(1, p.M)
    with Pool(nproc, initializer=low_priority) as pool:
        A = pool.map_async(decay, [(kp[:, j], rows[j], n) for n in (192, 384) for j in range(len(rows))], chunksize=1)
        T = pool.map(part, [(t, i) for t in THICK for i in range(PARTS)], chunksize=1)
        A = np.array(A.get()).reshape(2, len(rows), 2, len(kp))
    L.append("decay rate (1/s) of an offset of 0.01 mm at nominal parameters, runs over %d spans; rows Kd (1e4) %s; above a rigid guideway at most R/(3 Lm) = %.2f" % (SPANS, f(rows / 1e4, "%.1f"), p.R / (2 * p.C / p.gap) / 3))
    for n, name in enumerate(names):
        L.append("   %-24s %s | last third %s | half the time step %s" % (name, f(A[0, :, 0, n]), f(A[0, :, 1, n]), f(A[1, :, 0, n])))
    B = []
    for n, t in enumerate(THICK):
        r = T[n * PARTS:(n + 1) * PARTS]
        H = np.empty((len(fr),) + r[0]["H"].shape[1:], complex)
        for i in range(PARTS):
            H[i::PARTS] = r[i]["H"]
        q = replace(p, h=t * p.h)
        B.append(tm.windows(q, dict(r[0], H=H, frac=fr), *s)[1])
    B = np.array(B)
    L.append("boundary for another wall thickness over that for %.0f mm" % (1e3 * p.h))
    for t, b in zip(THICK, B):
        L.append("   x %.2f: %s" % (t, f(b / B[THICK.index(1.0)], "%.3f")))
    L.append("%.0f s" % (time.time() - t0))
    print("\n".join(L))
    np.savez(os.path.join(tmp, "check_tube_decay.npz"), rows=rows, kp=kp, rate=A, thick=np.array(THICK), boundary=B)
    with open(os.path.join(tmp, "check_tube_decay.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], *(int(x) for x in sys.argv[2:3]))
