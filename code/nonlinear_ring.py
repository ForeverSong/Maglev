"""Transient model of the vehicle on a ring of spans with the exact electromagnetic equations and a limited voltage (Section 6.8, Supplement S13).
Used by nonlinear_voltage.py, combined_event.py and nonlinear_shell.py.

Usage (from the code folder):   python nonlinear_ring.py <results dir> [n_processes]       (check against the finite guideway, about 1 min with 14 processes)

Transient finite-element model on the ring of fe_floquet.py (absorbing layer opposite to the vehicle, state shifted back by one span per period),
with the exact electromagnetic equations.  With a = sqrt(M g / C) and the flux variable j = I / Delta - a:
    2 C dj/dt = U - R (a + j) Delta,      force C (a + j)^2,      U = R a Delta_ref + u,      |U| <= U_max,
    tau du/dt + u = Kp delta + Kd d(delta)/dt,        delta = Delta - Delta_ref,
where Delta_ref(t) is the gap of a vehicle at constant height above the guideway deflected by the moving weight (periodic solution on the same
ring).  With fixed=True the controller keeps to the constant mean gap instead: Delta_ref = gap in U and delta.  Vehicles: single mass, or frame and cabin (two_mass.py).  Implicit midpoint rule; the beam is condensed to the contact point and the
remaining scalar equation for j is solved by Newton iterations, for many initial offsets at once.  The run starts from an offset z0 of the whole
vehicle with the magnet force equal to the weight, at a support.
The check compares the largest offset without contact within 1 km at V/Vc = 0.8 with nonlinear_check/basin.csv (finite guideway, separate code)
-> nonlinear_ring_check.txt.
"""
import csv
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

GUARD = 0.1                                                            # m, largest gap


class Ring:
    """Midpoint stepping of the ring with step h: vm = B1 v + B2 q + (h/2) Ainv N F, qm = q + h/2 vm."""

    def __init__(self, speed_ratio, spans, steps):
        import fe_floquet as ff
        self.model, _, self.V = ff.make_model(speed_ratio=speed_ratio, n_spans=spans, elements_per_span=4, sponge=40.0, sponge_start=0.5)
        b, self.p, self.steps = self.model.beam, self.model.p, steps
        self.b, self.h, h = b, b.p.L / self.V / steps, b.p.L / self.V / steps
        Ai = np.linalg.inv(b.M + h / 2 * b.C + h * h / 4 * b.K)
        self.B1, self.B2 = Ai @ b.M, -h / 2 * Ai @ b.K
        x = (spans // 2) * b.p.L + self.V * (np.arange(steps) + 0.5) * h                                         # start at a support
        self.N = [b.contact_shape(y, self.V) for y in x]                   # at the middle of each step
        self.G = [h / 2 * Ai @ n for n, _ in self.N]
        self.N1 = [b.contact_shape(y + self.V * h / 2, self.V)[0] for y in x]                                  # at its end
        self.reference()

    def free(self, q, v):
        return self.B1 @ v + self.B2 @ q

    def roll(self, q):
        return np.roll(q.reshape(self.b.n_nodes, 2, -1), -self.b.elements_per_span, axis=0).reshape(q.shape)

    def beam(self, q, v, i, F):
        vm = self.B1 @ v + self.B2 @ q + np.multiply.outer(self.G[i], F)
        qm = q + self.h / 2 * vm
        return q + self.h * vm, 2 * vm - v, qm

    def reference(self):
        """Contact deflection of the periodic state under the moving weight, at the middle and at the end of each step."""
        n, W = self.b.ndof, self.p.M * self.p.g

        def period(q, v, w):
            d = []
            for i in range(self.steps):
                q, v, qm = self.beam(q, v, i, w)
                d.append((self.N[i][0] @ qm, self.N1[i] @ q))
            return self.roll(q), self.roll(v), d

        E = np.eye(2 * n)
        q, v, _ = period(E[:n], E[n:], np.zeros(2 * n))
        q0, v0, _ = period(np.zeros((n, 1)), np.zeros((n, 1)), np.array([W]))
        x = np.linalg.solve(E - np.vstack([q, v]), np.vstack([q0, v0]))
        w = np.array(period(x[:n], x[n:], np.array([W]))[2])[:, :, 0]
        self.dm, self.de = (self.p.gap - (w - w.mean())).T                  # Delta_ref
        self.sag = w.mean()


def simulate(R, kp, kd, umax, z0, distance, dyn=None, tau=0.0, small=0.02, fixed=False):
    """Status (0 decayed, 1 contact, 2 gap above GUARD, 3 neither within the distance), envelope of |delta| per span (span, case) and largest |U|;
    with fixed also the largest |U| per span."""
    p, h, m = R.p, R.h, len(z0)
    kp, kd, umax = (np.broadcast_to(np.asarray(x, float), (m,)) for x in (kp, kd, umax))
    a, hc, g = np.sqrt(p.M * p.g / p.Cmag), h / (4 * p.Cmag), (h / (2 * tau) if tau > 0 else np.inf)
    lag = g / (1 + g) if tau > 0 else 1.0
    m1, k2, c2 = (dyn.m1, dyn.k2, dyn.c2) if dyn is not None else (p.M, 0.0, 0.0)
    m2 = p.M - m1 if dyn is not None else 1.0
    s = h / 2 * (k2 * h / 2 + c2)
    Mi = np.linalg.inv(np.array([[m1 + s, -s], [-s, m2 + s]]))
    q, v = np.zeros((R.b.ndof, m)), np.zeros((R.b.ndof, m))
    z1, v1, j, u = z0.copy(), np.zeros(m), np.zeros(m), np.zeros(m)
    z2, v2 = z1.copy(), v1.copy()
    live, status, env, peak = np.arange(m), np.full(m, 3), [], np.zeros(m)
    spans, volt = int(round(distance / p.L)), []
    # set-point used for the voltage, and the known part of error and its rate (middle and end of the steps)
    sp, er, ed, ee = (np.full(R.steps, p.gap), R.dm - p.gap, (R.de - np.roll(R.de, 1)) / h, R.de - p.gap) if fixed else (R.dm,) + (np.zeros(R.steps),) * 3
    for _ in range(spans):
        e, eu = np.zeros(m), np.zeros(m)
        for i in range(R.steps):
            n, nd = R.N[i]
            vm0 = R.free(q, v)
            qm0 = q + h / 2 * vm0
            ng = n @ R.G[i]
            f1, f2 = m1 * v1 - h / 2 * k2 * (z1 - z2), m2 * v2 + h / 2 * k2 * (z1 - z2)
            w1, w2 = Mi[0, 0] * f1 + Mi[0, 1] * f2, Mi[1, 0] * f1 + Mi[1, 1] * f2                 # vehicle velocities at mid-step without force
            d0, r0 = z1 + h / 2 * w1 - n @ qm0, w1 - n @ vm0 - nd @ qm0
            dF, rF = -h / 2 * (h / 2 * Mi[0, 0] + ng), -h / 2 * Mi[0, 0] - ng - h / 2 * (nd @ R.G[i])
            ds, jm = R.dm[i], j.copy()
            K0, KF = kp * (d0 + er[i]) + kd * (r0 + ed[i]), kp * dF + kd * rF
            u0 = u / (1 + g) if tau > 0 else 0.0

            def res(x):
                F = p.Cmag * x * (2 * a + x)
                U = p.R * a * sp[i] + u0 + lag * (K0 + KF * F)
                Uc = np.clip(U, -umax, umax)
                D = ds + d0 + dF * F
                dFj = 2 * p.Cmag * (a + x)
                return x - j - hc * (Uc - p.R * (a + x) * D), 1 - hc * (np.where(U == Uc, lag * KF * dFj, 0.0) - p.R * (D + (a + x) * dF * dFj)), F, U

            for it in range(40):
                y, dy, F, U = res(jm)
                bad = np.abs(y) > 1e-10 * (1 + np.abs(j) + np.abs(jm))
                if not bad.any():
                    break
                step = np.where(bad, y / dy, 0.0)
                for _h in range(8):                                        # damped where the residual would grow
                    worse = np.abs(res(jm - step)[0]) > np.abs(y) * (1 + 1e-12)
                    if not (worse & bad).any():
                        break
                    step = np.where(worse, 0.5 * step, step)
                jm = jm - step
            else:
                if bad.any() and np.abs(y[bad]).max() > 1e-6 * a:
                    raise ArithmeticError("Newton iterations: residual %.1e" % np.abs(y[bad]).max())
            vm = vm0 + np.multiply.outer(R.G[i], F)
            q, v = q + h * vm, 2 * vm - v
            w1, w2 = w1 - h / 2 * Mi[0, 0] * F, w2 - h / 2 * Mi[1, 0] * F
            z1, z2, v1, v2 = z1 + h * w1, z2 + h * w2, 2 * w1 - v1, 2 * w2 - v2
            um = U - p.R * a * sp[i]
            j, u = 2 * jm - j, (2 * um - u if tau > 0 else um)
            eu[live] = np.maximum(eu[live], np.minimum(np.abs(U), umax))
            d = z1 - R.N1[i] @ q
            e[live] = np.maximum(e[live], np.abs(d + ee[i]))
            stop = (R.de[i] + d <= 0) * 1 + (R.de[i] + d > GUARD) * 2
            if stop.any():
                status[live[stop > 0]] = stop[stop > 0]
                keep = stop == 0
                live, q, v = live[keep], q[:, keep], v[:, keep]
                z1, z2, v1, v2, j, u, kp, kd, umax = (x[keep] for x in (z1, z2, v1, v2, j, u, kp, kd, umax))
                if not len(live):
                    break
        env.append(e)
        volt.append(eu)
        peak = np.maximum(peak, eu)
        done = e[live] < small * np.abs(z0[live])
        if done.any():
            status[live[done]] = 0
            keep = ~done
            live, q, v = live[keep], q[:, keep], v[:, keep]
            z1, z2, v1, v2, j, u, kp, kd, umax = (x[keep] for x in (z1, z2, v1, v2, j, u, kp, kd, umax))
        if not len(live):
            break
        q, v = R.roll(q), R.roll(v)
    return (status, np.array(env), peak) + ((np.array(volt),) if fixed else ())


_RINGS = {}


def ring(*key):
    if key not in _RINGS:
        _RINGS[key] = Ring(*key)
    return _RINGS[key]


def job(a):
    """For offsets enlarging and reducing the gap: last value without contact and the next one of the search."""
    kp, kd, z = a
    st = simulate(ring(0.8, 32, 160), kp, kd, np.inf, np.concatenate([z, -z]), 1000.0)[0].reshape(2, -1)
    k = [int(np.argmax(np.append((s == 1) | (s == 2), True))) for s in st]
    return [(z[i - 1] if i else 0.0, z[i] if i < len(z) else np.inf) for i in k]


def check(tmp, pool):
    with open(os.path.join(tmp, "nonlinear_check", "basin.csv"), newline="") as fh:
        B = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    B = [r for r in B if np.isfinite(r["z_crit_mm"])]
    fine = np.geomspace(0.3e-3, 4e-3, 64)
    L = ["reference guideway, V/Vc = 0.8, unlimited voltage: largest offset without contact (mm), ring model | finite guideway"]
    for r, x in zip(B, pool.map(job, [(r["Kp"], r["Kd"], fine) for r in B], chunksize=1)):
        L.append("   Kd=%.3g, %.2f Kp*: %.3f-%.3f (offset enlarging the gap), %.3f-%.3f (reducing) | %.3f-%.3f"
                 % (r["Kd"], r["factor"], *(1e3 * np.ravel(x)), r["z_crit_mm"], r["z_crit_upper_mm"]))
    return L


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    t0 = time.time()
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 14) as pool_:
        text = check(sys.argv[1], pool_)
    with open(os.path.join(sys.argv[1], "nonlinear_ring_check.txt"), "w", encoding="utf-8") as fh_:
        fh_.write("\n".join(text) + "\n")
    print("\n".join(text))
    print("%.0f s" % (time.time() - t0))
