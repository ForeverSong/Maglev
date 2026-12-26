"""FE Floquet check of the nominal boundaries used in run_tube.py (tube guideway, suspension, actuator) and run_speedrange.py (speeds between
0.35 and 0.65 Vc).

Usage (from the code folder):   python check_tube.py <results dir> [n_processes]     (about 2 min with 8 processes)

The ring model of fe_floquet.py carries the levitation frame; the displacement and velocity of the cabin and the control voltage of the
lagging amplifier are additional states, and the current equation is that of check_actuator.py for the current command.  ln rho is evaluated at
0.96 and 1.04 times the classifier boundary, which gives the FE boundary by linear interpolation, and at the geometric mean of the two ends
of the stable interval, where rho must be below 1.  Output: check_tube.txt.
With RESS_TUBE=vacuum only the tube is checked, with the pre-stress due to the vacuum: check_tubevac.txt.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

TUBE = {0: (2, 4, 6, 8), 1: (2, 4, 6, 8), 2: (0, 2, 4)}                             # configuration of run_tube.CONFIGS -> rows checked
RANGE = {0.35: (2.5e5, 3.0e5, 4.0e5), 0.5: (3.5e5, 4.0e5, 5.0e5), 0.65: (5.0e5, 5.5e5, 6.0e5)}
FACT = (0.96, 1.04)


def spectral_radius(model, shift, Kp, Kd, steps, dyn=None, tau=0.0, kind="lag"):
    """Largest Floquet multiplier; states of the ring model (last three: z1, dz1/dt, I), then z2, dz2/dt, then the control voltage."""
    n, M, dt = model.nx, model.p.M, model.p.L / model.V / steps
    amp = kind == "lag" and tau > 0
    nt = n + 2 * (dyn is not None) + amp
    eye, S = np.eye(nt), np.eye(nt)
    S[:n, :n] = shift
    z1, v1, cur, z2, v2, u = n - 3, n - 2, n - 1, n, n + 1, nt - 1
    Phi = eye.copy()
    for j in range(steps):
        t = (j + 0.5) * dt
        A = np.zeros((nt, nt))
        full = model.state_matrix(t, Kp, Kd)
        if tau > 0:
            A[:n, :n] = model.state_matrix(t, 0.0, 0.0)
            c = full[cur] - A[cur, :n]                                           # f4 (Kp D + Kd dD/dt)
            if amp:
                A[u, :n], A[u, u], A[cur, u] = c / tau, -1.0 / tau, 1.0          # the state is f4 u
            else:
                A[cur] = 0.0
                A[cur, :n] = c / model.f4 / tau
                A[cur, cur] -= 1.0 / tau
        else:
            A[:n, :n] = full
        if dyn is not None:
            m2 = M - dyn.m1
            A[v1, :n] *= M / dyn.m1                                              # -dF / m1 instead of -dF / M
            for a, b, sg in ((z1, v1, 1.0), (z2, v2, -1.0)):
                for col, k in ((a, dyn.k2), (b, dyn.c2)):
                    A[v1, col] -= sg * k / dyn.m1
                    A[v2, col] += sg * k / m2
            A[z2, v2] = 1.0
        Phi = np.linalg.solve(eye - 0.5 * dt * A, (eye + 0.5 * dt * A) @ Phi)
    return float(np.max(np.abs(np.linalg.eigvals(S @ Phi))))


def rho(a):
    kind, x, kd, kp, spans = a
    import fe_floquet as ff
    import gamma_fast as gf
    import run_tube as rt
    if kind == "tube":
        p = gf.tube()
        m, S, _ = ff.make_model(M=p.M, R=p.R, C=p.C, gap=p.gap, EI=p.EI, rhoA=p.rhoA, ks=p.ks, L=p.L, zeta=p.zeta, speed_ratio=rt.SPEED / p.Vc, n_spans=spans,
                                elements_per_span=4, sponge=120.0, sponge_start=0.4, zs=p.zs)
        assert abs(m.V - rt.SPEED) < 1e-6 * rt.SPEED
        return spectral_radius(m, S, kp, kd, 960, *rt.setting(x, p.M)[2:])
    m, S, _ = ff.make_model(speed_ratio=x, elements_per_span=4, sponge=40.0, sponge_start=0.5)
    return spectral_radius(m, S, kp, kd, 960)


def windows(a):
    kind, x = a
    import gamma_fast as gf
    import run_speedrange as rs
    import run_tube as rt
    import two_mass as tm
    from karel_hill import KarelParameters
    if kind == "tube":
        p = gf.tube()
        tab, out = rt.table(p, rt.SPEED), []
        for c, sel in TUBE.items():
            s = rt.setting(c, p.M)
            w = tm.windows(p, tab, *s)
            out += [(kind, c, s[0][j], w[0][j], w[1][j], w[2][j]) for j in sel]
        return out
    p = KarelParameters()
    w = tm.windows(p, gf.build(p, x * p.Vc, N=rs.harmonics(x)), np.array(RANGE[x]), rs.ANCHOR, None)
    return [(kind, x, kd, *z) for kd, z in zip(RANGE[x], zip(*w[:3]))]


def main(tmp, nproc=8):
    import run_tube as rt
    t0, L, ranges = time.time(), [], RANGE if rt.NAME == "tube" else {}
    with Pool(nproc) as pool:
        cases = [c for r in pool.map(windows, [("tube", 0)] + [("range", v) for v in ranges], chunksize=1) for c in r]
        jobs = [(c[0], c[1], c[2], x, 32) for c in cases for x in (FACT[0] * c[4], FACT[1] * c[4], np.sqrt(c[3] * c[4]))]
        r = np.array(pool.map(rho, jobs, chunksize=1)).reshape(-1, 3)
    y = np.log(r[:, :2])
    k = FACT[0] - y[:, 0] * (FACT[1] - FACT[0]) / (y[:, 1] - y[:, 0])
    ok = (y[:, 0] < 0) & (y[:, 1] > 0)
    for (kind, x, kd, a, b, f), q, s, z in zip(cases, k, ok, r):
        L.append("%s: Kd %.4g: stable %.3e-%.3e, Omega*/omega1 %.2f, FE boundary %s, rho at the geometric mean %.4f"
                 % ("tube, configuration %d" % x if kind == "tube" else "V/Vc %.2f" % x, kd, a, b, f,
                    "%+.2f %%" % (100 * (q - 1)) if s else "not between 0.96 and 1.04 (rho %.4f, %.4f)" % tuple(z[:2]), z[2]))
    for kind in ("tube", "range") if ranges else ("tube",):
        i = np.array([c[0] == kind for c in cases])
        d = 100 * (k[i & ok] - 1)
        L.append("%s, %d rows: FE against classifier %+.2f to %+.2f %% (median %+.2f), not bracketed %d; largest rho inside %.4f"
                 % (kind, i.sum(), d.min(), d.max(), np.median(d), (i & ~ok).sum(), r[i, 2].max()) if d.size else "%s: no boundary bracketed" % kind)
    with open(os.path.join(tmp, "check_%s.txt" % rt.NAME), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
