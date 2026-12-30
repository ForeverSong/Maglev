"""Reliability of the evacuated steel tube for the combined failure event with a limited voltage and a constant set-point of the gap
(wall of 22 mm with the loss factor of steel, vehicle with suspension and amplifier lag; Section 6.8, Supplement S13).

Failure at the gains (Kp, Kd): the levitation is unstable (classifier boundary of the same vehicle, K_event of tube_steel.py), or after an initial offset z0
of the vehicle the gap closes or exceeds nonlinear_ring.GUARD within DIST.  Random: the nine variables of Table 2 and z0 (normal, standard deviation Z_SD).

The tube is linear, so that its deflection at the magnet is the convolution of the magnet force with an impulse response that repeats from span to span.
This response is computed once per guideway with the ring of nonlinear_shell.py (steps S per span) for the whole distance; the equations of the vehicle, the
amplifier and the magnet and the implicit midpoint rule are those of nonlinear_ring.simulate.  Many vehicles, gains and voltage limits share one response.

Usage (from the code folder):   python tube_event.py <results dir> check [n_processes]        against nonlinear_ring.simulate and the classifier -> tube_event_check.txt
                                python tube_event.py <results dir> run [n_processes] [n]      400 guideway samples; can be interrupted and resumed (after tube_steel.py
                                                                                          <results dir> feedback, which gives the boundaries of the vehicles)
                                python tube_event.py <results dir> voltage                    nominal system on the pooled frontier (1 process, 2 min) -> tube_event_voltage.txt
                                python tube_event.py <results dir> report                     -> tube_event_<TAG>.npz and .txt
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from types import SimpleNamespace  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import nonlinear_ring as nt  # noqa: E402
import nonlinear_shell as ns  # noqa: E402
import tube_steel as st  # noqa: E402

S, MEM, SPANS = 64, 62, 64                                              # steps per span, memory and ring (spans)
DIST, Z_SD, SETTLED = 992.0, 0.5e-3, 1.0e-4                             # m
UMAX = np.array([1e3, 3e3, 1e4])                                        # V
N_U, N_G = 64, 10                                                       # vehicles per guideway, gains per row


def gains(rows, f3, p):
    """Gains from 0.12 times the pooled beta = 3 frontier of the stability, or 1.6 times the divergence boundary, up to this frontier (row, gain)."""
    lo = np.maximum(0.12 * f3, 1.6 * p.R * np.sqrt(p.M * 9.81 / p.C))
    return np.exp(np.log(lo)[:, None] + np.linspace(0, 1, N_G) * np.log(f3 / lo)[:, None])


def response(p, V, S=S, mem=MEM, spans=SPANS):
    """Deflection (m/N) at the end of step t for a unit force during the step t - lag: array (phase of t in the span, lag)."""
    R = ns.Ring(p, V, spans=spans, steps=S, reference=False)
    n, h = R.b.ndof, R.h
    q, v, out = np.zeros((n, S)), np.zeros((n, S)), np.empty(((mem + 1) * S, S))
    for t in range((mem + 1) * S):
        i = t % S
        if t and i == 0:
            q, v = R.roll(q), R.roll(v)
        vm = R.free(q, v)
        if t < S:
            vm[:, t] += R.G[i]
        q, v = q + h * vm, 2 * vm - v
        v[-1] = 0.0                                                     # massless degree of freedom
        out[t] = R.N1[i] @ q
    K = np.empty((S, mem * S))
    c, lag = np.meshgrid(np.arange(S), np.arange(mem * S), indexing="ij")
    K[(c + lag) % S, lag] = out[c + lag, c]
    return K


def simulate(K, V, L, veh, kp, kd, umax, z0, dyn, tau, distance=DIST, trace=False, follow=False, settled=False, kc=0.0):
    """Per case: levitation lost, change of the gap over the last 20 spans, largest voltage demanded.  veh: arrays M, C, R, gap (one value per case); kp, kd,
    umax, z0 likewise.  follow: the controller keeps to the periodic gap of the steady state instead of the constant one; trace: also the largest deviation
    from the set-point per span (span, case); settled: voltage of the last 20 spans only; kc: feedback -kc (I - Iss) of the current, one value per case.
    Forces older than the memory of K are ignored."""
    m, g0 = len(kp), 9.81
    S, nl = K.shape
    B = S // 4                                                           # block of the convolution (steps)
    h = L / V / S
    M, C, Rc, gap = (np.asarray(x, float) for x in veh)
    a, hc, g = np.sqrt(M * g0 / C), h / (4 * C), h / (2 * tau)
    lag, W = g / (1 + g), M * g0
    m1, k2, c2 = dyn.m1, dyn.k2, dyn.c2
    m2, s = M - m1, h / 2 * (k2 * h / 2 + c2)
    det = (m1 + s) * (m2 + s) - s * s
    i00, i01, i11 = (m2 + s) / det, s / det, (m1 + s) / det
    ref = K.sum(axis=1)                                                  # deflection under a constant unit force, end of the steps
    mean = 0.5 * (ref + np.roll(ref, 1)).mean()
    wr = ref - mean
    far = [np.zeros((B, nl)) for _ in range(S // B)]                     # rows: steps of a block; columns: history up to the start of the block, latest last
    near = np.zeros((S, B))
    for b in range(S // B):
        for r in range(B):
            i = b * B + r
            far[b][r] = np.concatenate([np.zeros(r + 1), K[i, :r:-1]])
            near[i, :r + 1] = K[i, r::-1]                                # force of step q of the block at column q
    spans, keep_d, env = int(round(distance / L)), [], []
    hist, peak, change = np.zeros((spans * S, m)), np.zeros(m), np.full(m, np.inf)
    z1, z2, v1, v2, j, u, w0 = z0.copy(), z0.copy(), np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m)
    kp, kd, umax, kc = (np.array(np.broadcast_to(x, (m,)), float) for x in (kp, kd, umax, kc))
    live, fail = np.arange(m), np.zeros(m, dtype=bool)
    stop, up = np.zeros(m, dtype=bool), np.zeros(m)
    P = [M, C, Rc, gap, a, hc, W, m2, i00, i01, i11, kp, kd, umax, kc]
    for n in range(spans):
        d_span = np.empty((S, len(live)))
        M, C, Rc, gap, a, hc, W, m2, i00, i01, i11, kp, kd, umax, kc = P
        if settled and n == spans - 20:
            up = np.zeros(len(live))
        for i in range(S):
            b, r = divmod(i, B)
            if r == 0:
                t0 = n * S + b * B
                Wf = far[b][:, nl - min(t0, nl):] @ hist[max(0, t0 - nl):t0] if t0 else np.zeros((B, len(live)))
            base = Wf[r] + (near[i, :r] @ hist[t0:t0 + r] if r else 0.0)                # deflection by the past force deviations, end of the step
            g_ii = near[i, r]
            wm_r, wd_r = 0.5 * (wr[i] + wr[i - 1]) * W, (wr[i] - wr[i - 1]) / h * W
            f1, f2 = m1 * v1 - h / 2 * k2 * (z1 - z2), m2 * v2 + h / 2 * k2 * (z1 - z2)
            w1, w2 = i00 * f1 + i01 * f2, i01 * f1 + i11 * f2
            d0, r0 = z1 + h / 2 * w1 - 0.5 * (base + w0) - wm_r, w1 - (base - w0) / h - wd_r
            dF, rF = -h * h / 4 * i00 - 0.5 * g_ii, -h / 2 * i00 - g_ii / h
            K0, KF = (kp * (d0 + wm_r) + kd * (r0 + wd_r), Rc * a * (gap - wm_r)) if follow else (kp * d0 + kd * r0, Rc * a * gap)
            u0, ug, KF = u / (1 + g), KF, kp * dF + kd * rF
            jm, I0 = j.copy(), a * (gap - wm_r) if follow else a * gap         # current of the reference state

            def res(x):
                F = C * x * (2 * a + x)
                D = gap + d0 + dF * F
                dFj = 2 * C * (a + x)
                I, dI = (a + x) * D, D + (a + x) * dF * dFj
                U = ug + u0 + lag * (K0 + KF * F - kc * (I - I0))
                Uc = np.clip(U, -umax, umax)
                return x - j - hc * (Uc - Rc * I), 1 - hc * (np.where(U == Uc, lag * (KF * dFj - kc * dI), 0.0) - Rc * dI), F, U

            for _ in range(40):
                y, dy, F, U = res(jm)
                bad = np.abs(y) > 1e-9 * (1 + np.abs(j) + np.abs(jm))
                if not bad.any():
                    break
                step = np.where(bad, y / dy, 0.0)
                for _h in range(8):
                    worse = np.abs(res(jm - step)[0]) > np.abs(y) * (1 + 1e-12)
                    if not (worse & bad).any():
                        break
                    step = np.where(worse, 0.5 * step, step)
                jm = jm - step
            else:
                stop |= np.abs(y) > 1e-5 * a                             # no solution of the step: far outside the working range
            hist[t0 + r] = F
            w0 = base + g_ii * F
            w1, w2 = w1 - h / 2 * i00 * F, w2 - h / 2 * i01 * F
            z1, z2, v1, v2 = z1 + h * w1, z2 + h * w2, 2 * w1 - v1, 2 * w2 - v2
            up = np.maximum(up, np.where(stop, 0.0, np.abs(U)))
            um = U - ug
            j, u = 2 * jm - j, 2 * um - u
            d = z1 - w0 - wr[i] * W
            d_span[i] = d + wr[i] * W if follow else d
            stop |= (gap + d <= 0) | (gap + d > nt.GUARD)
            if stop.any():                                               # frozen
                for x in (z1, z2, v1, v2, j, u, w0):
                    x[stop] = 0.0
                hist[t0 + r, stop] = 0.0
        if trace:
            e = np.full(m, np.nan)
            e[live[~stop]] = np.abs(d_span[:, ~stop]).max(axis=0)
            env.append(e)
        fail[live[stop]], peak[live] = True, up
        if n in (spans - 21, spans - 1):
            keep_d.append((live.copy(), d_span))
        if stop.mean() > 0.15 or stop.all():                             # drop the lost cases
            ok = ~stop
            live, hist = live[ok], hist[:, ok]
            z1, z2, v1, v2, j, u, w0, up, stop = (x[ok] for x in (z1, z2, v1, v2, j, u, w0, up, stop))
            P = [x[ok] for x in P]
            if not len(live):
                break
    if len(live) and len(keep_d) == 2:
        (i0, d0), (i1, d1) = keep_d
        change[i1] = np.abs(d1 - d0[:, np.searchsorted(i0, i1)]).max(axis=0)
        change[fail] = np.inf
    return (fail, change, peak) + ((np.array(env),) if trace else ())


def frontier(tmp):
    """Rows and pooled beta = 3 frontier of the stability with the loss factor (tube_loss.py)."""
    import results
    with np.load(results.path(tmp, "tube_loss")) as d:
        return d["rows"], d["pooled_loss"], d["nom_loss"]


def vehicle(U, p):
    import reliability as rl
    q = [rl.vehicle_params(u[:4], p0=p) for u in U]
    return np.array([[x.M, x.C, x.R, x.gap] for x in q]).T


def suspension():
    import run_tube as rt
    import tube_shell as ts
    os.environ["RESS_TUBE"] = "shell22"
    return rt.setting(1, ts.tube(h=0.022).M)[2:4]


def one(a):
    path, i, fac, rows, f3 = a
    if os.path.exists(path):
        return 0.0
    import tube_shell as ts
    t0 = time.time()
    p, U, kp = st.steel(fac), st.event_points(i)[:N_U], gains(rows, f3, st.steel())
    V, (dyn, tau) = 1000 / 3.6 * fac[4], suspension()
    shape = (len(U), len(rows), N_G)
    lost, change = np.ones(shape + (len(UMAX),), dtype=bool), np.full(shape + (len(UMAX),), np.inf)
    t1, n = t0, 0
    if ts.reserve(p) > 1.0:
        K = response(p, V)
        t1 = time.time()
        v, r, f = (x.ravel() for x in np.meshgrid(np.arange(len(U)), np.arange(len(rows)), np.arange(N_G), indexing="ij"))
        P, w, old = vehicle(U, p), np.arange(len(v)), None
        for l in range(len(UMAX) - 1, -1, -1):                          # the largest limit first; a run that never demands more than the next limit is unchanged
            q = [simulate(K, V, p.L, P[:, v[x]], kp[r[x], f[x]], rows[r[x]], np.full(len(x), UMAX[l]), Z_SD * U[v[x], 4], dyn, tau) for x in np.array_split(w, max(1, round(len(w) / 1600)))]
            F, D, k = (np.concatenate(x) for x in zip(*q))
            new = [np.ones(len(v), dtype=bool), np.full(len(v), np.inf), np.full(len(v), np.inf)] if old is None else [x.copy() for x in old]
            new[0][w], new[1][w], new[2][w] = F, D, k
            lost[..., l], change[..., l], old, n = new[0].reshape(shape), new[1].reshape(shape), new, n + len(w)
            if l:
                w = np.flatnonzero(new[2] > UMAX[l - 1])
                if not len(w):
                    lost[..., :l], change[..., :l] = lost[..., l, None], change[..., l, None]
                    break
    with open(path[:-4] + ".part.npz", "wb") as fh:
        np.savez(fh, factors=fac, U=U, lost=lost, change=change.astype(np.float32), rows=rows, kp=kp, umax=UMAX, cases=n, seconds=(t1 - t0, time.time() - t1))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(path[:-4] + ".part.npz", path)
    return time.time() - t0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    import tube_event_report as er
    dict(check=er.check, run=er.run, report=er.report, voltage=er.voltage)[sys.argv[2]](sys.argv[1], *(int(x) for x in sys.argv[3:5]))
