"""Reliability of the evacuated steel tube for a requirement on the decay of a disturbance (wall of 22 mm with the loss factor of steel, vehicle with suspension
and amplifier lag, with and without a feedback of the current; Section 6.8, Supplement S11).

Failure at the gains (Kp, Kd): the levitation is unstable (boundary of the classifier for the same vehicle), or after a small initial offset z0 of the vehicle the
deviation of the gap from its periodic steady state exceeds TOL z0 at some time between T_REQ and T_END.  The nine variables of Table 2 are random.
For every vehicle and row the range of Kp that meets the requirement is searched around the gain with the smallest remaining deviation: its upper end is the
random capacity, as the boundary of the stability is in Section 5, and its lower end is stored as well.

The deflection of the tube at the magnet is the convolution of the magnet force with the impulse response of tube_event.py (ring of nonlinear_shell.py); the equations
of vehicle, amplifier and magnet are those of tube_event.simulate, linearised about the periodic steady state, with the implicit midpoint rule.

Usage (from the code folder):   python tube_settle.py <results dir> check [n_processes]         nominal tube: step, window, start, search, nonlinear model -> check_tube_settle.txt
                                python tube_settle.py <results dir> run [n_processes] [n]       400 guideway samples and the nominal guideway; can be interrupted and
                                                                                            resumed (after tube_dense.py run and tube_steel.py feedback); n: trial
                                python tube_settle.py <results dir> report [n_processes]        -> tube_settle_<TAG>.npz and .txt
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
import tube_event as te  # noqa: E402
import tube_steel as st  # noqa: E402

S, SPEED = 64, 1000 / 3.6                                                                  # steps per span
TOL, T_REQ, T_END = 0.05, np.array([0.75, 1.0, 1.5]), 2.0          # remaining share of the offset; s
UP = np.geomspace(0.12, 0.999, 13)                                      # gains over the boundary of the stability
LOW = np.array([1.03, 1.3, 1.7, 2.3, 3.2, 4.5])                         # gains over the divergence boundary
KC, N_V, N_NOM = 200.0, 128, 4096                                       # feedback of the current (ohm); vehicles per guideway sample, on the nominal guideway
FINE, CHUNK = 4, 1536                                                   # further gains between the two around the upper end; cases per block


def memory(V, L, t_end=T_END):
    return int(np.ceil(t_end * V / L))


def remaining(K, V, L, veh, kp, kd, dyn, tau, kc=0.0, t_req=T_REQ, t_end=T_END, start=0):
    """Largest deviation of the gap over the initial offset from t_req[k] to t_end (k, case).  veh: arrays M, C, R, gap; kp, kd, kc: one value per case;
    start: step within the span at which the run begins."""
    m, g0 = len(kp), 9.81
    S, nl = K.shape
    B, h = S // 4, L / V / S
    M, C, Rc, gap = (np.asarray(x, float) for x in veh)
    kc = np.broadcast_to(np.asarray(kc, float), (m,))
    a, hc, g = np.sqrt(M * g0 / C), h / (4 * C), h / (2 * tau)
    lag, A1 = g / (1 + g), 2 * C * a                                     # force per unit of the flux variable
    m1, k2, c2 = dyn.m1, dyn.k2, dyn.c2
    m2, s = M - m1, h / 2 * (k2 * h / 2 + c2)
    det = (m1 + s) * (m2 + s) - s * s
    i00, i01, i11 = (m2 + s) / det, s / det, (m1 + s) / det
    ref = K.sum(axis=1)                                                  # deflection under a constant unit force, end of the steps
    wm = 0.5 * (ref + np.roll(ref, 1))
    wm -= wm.mean()                                                      # at the middle, about the mean
    n = int(np.ceil(t_end / h - 1e-9))
    phase = (start + np.arange(n)) % S
    dt = h * (np.arange(n) + 1)                                          # end of the steps
    ke, near = kp - kc * a, K[np.arange(S), 0]
    # coefficients per phase of the span
    dF = -h * h / 4 * i00[None] - 0.5 * near[:, None]
    rF = -h / 2 * i00[None] - near[:, None] / h
    G = gap[None] - wm[:, None] * (M * g0)[None]
    den = 1 - hc * (lag * ((ke * dF + kd * rF) * A1 - kc * G) - Rc * (a * dF * A1 + G))
    hist, K4, out = np.zeros((n, m), dtype=np.float32), K.astype(np.float32), np.zeros((len(t_req), m))         # single precision: less traffic to the memory
    z1, z2, v1, v2, j, u, w0 = np.ones(m), np.ones(m), np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m)
    W = np.zeros((B, m))
    for t in range(n):
        i, r = phase[t], t % B
        if r == 0:                                                       # deflection in the steps of this block by the forces before it
            b, W = min(B, n - t), np.zeros((B, m))
            if t:
                Q = np.zeros((b, t), dtype=np.float32)
                for q in range(b):
                    lagq = t + q - np.arange(t)
                    ok = lagq < nl
                    Q[q, ok] = K4[phase[t + q], lagq[ok]]
                W[:b] = Q @ hist[:t]
        base = W[r].copy()
        for q in range(t - r, t):
            base += K[i, t - q] * hist[q]
        f1, f2 = m1 * v1 - h / 2 * k2 * (z1 - z2), m2 * v2 + h / 2 * k2 * (z1 - z2)
        w1, w2 = i00 * f1 + i01 * f2, i01 * f1 + i11 * f2
        d0, r0 = z1 + h / 2 * w1 - 0.5 * (base + w0), w1 - (base - w0) / h
        x = (j + hc * (u / (1 + g) + lag * (ke * d0 + kd * r0) - Rc * a * d0)) / den[i]
        F = A1 * x
        U = u / (1 + g) + lag * (ke * (d0 + dF[i] * F) + kd * (r0 + rF[i] * F) - kc * x * G[i])
        hist[t] = F
        w0 = base + near[i] * F
        w1, w2 = w1 - h / 2 * i00 * F, w2 - h / 2 * i01 * F
        z1, z2, v1, v2 = z1 + h * w1, z2 + h * w2, 2 * w1 - v1, 2 * w2 - v2
        j, u = 2 * x - j, 2 * U - u
        late = dt[t] >= t_req
        if late.any():
            out[late] = np.maximum(out[late], np.abs(z1 - w0))
    return out


def blocks(K, V, L, P, v, kp, kd, dyn, tau, kc, **kw):
    """remaining for the cases with the vehicles v (columns of P), sorted into blocks that fit into the cache."""
    q = [remaining(K, V, L, P[:, v[x]], kp[x], kd[x], dyn, tau, kc, **kw) for x in np.array_split(np.arange(len(v)), max(1, round(len(v) / CHUNK)))]
    return np.concatenate(q, axis=1)


def search(K, V, L, P, star, rows, dyn, tau, kc=0.0, up=UP, low=LOW, fine=FINE, **kw):
    """Ends of the range of Kp that meets the requirement (2, requirement, vehicle, row) and smallest remaining deviation (requirement, vehicle, row).
    P: M, C, R, gap of the vehicles; star: boundary of the stability (vehicle, row), 0 without a stable gain."""
    nv, nr = star.shape
    div = (P[2] + kc) * np.sqrt(P[0] * 9.81 / P[1])
    v, r = (x.ravel() for x in np.meshgrid(np.arange(nv), np.arange(nr), indexing="ij"))
    ok = star.ravel() > 1.02 * div[v]
    v, r = v[ok], r[ok]
    top = star[v, r]
    kp = np.sort(np.concatenate([np.maximum(np.outer(up, top), 1.02 * div[v]), np.minimum(np.outer(low, div[v]), 0.999 * top)]), axis=0)      # (gain, pair)
    ng, n = kp.shape
    E = blocks(K, V, L, P, np.tile(v, ng), kp.ravel(), np.tile(rows[r], ng), dyn, tau, kc, **kw).reshape(-1, ng, n)                    # (requirement, gain, pair)
    nq = len(E)
    y = np.log(np.maximum(E, 1e-300) / TOL)
    best = E.argmin(axis=1)                                              # (requirement, pair)
    c = np.arange(n)
    hi, lo = np.zeros((nq, n)), np.full((nq, n), np.nan)
    meets, todo = y <= 0, []
    for k in range(nq):
        good = meets[k, best[k], c]
        i = best[k].copy()                                               # last gain of the range, first gain of the range
        a = best[k].copy()
        for _ in range(ng):
            i = np.where((i < ng - 1) & meets[k, np.minimum(i + 1, ng - 1), c], i + 1, i)
            a = np.where((a > 0) & meets[k, np.maximum(a - 1, 0), c], a - 1, a)
        x0, y0 = kp[i, c], y[k, i, c]
        nxt = np.minimum(i + 1, ng - 1)
        x1, y1 = np.where(i < ng - 1, kp[nxt, c], top), np.where(i < ng - 1, y[k, nxt, c], 1e-9)
        hi[k] = np.where(good, x0, 0.0)
        todo.append((good & (i < ng - 1), x0, x1, y0, y1))
        p = np.maximum(a - 1, 0)
        f = np.where(a > 0, y[k, p, c] / np.where(a > 0, y[k, p, c] - y[k, a, c], 1.0), 0.0)
        lo[k] = np.where(good, np.where(a > 0, kp[p, c] * (kp[a, c] / kp[p, c]) ** np.clip(f, 0, 1), kp[a, c]), np.nan)
    # gains between the two that enclose the upper end
    s = np.arange(1, fine + 1) / (fine + 1)
    J = [(k, np.flatnonzero(t[0])) for k, t in enumerate(todo)]
    if fine and sum(len(q) for _, q in J):
        X = [todo[k][1][q] * (todo[k][2][q] / todo[k][1][q]) ** s[:, None] for k, q in J]                                              # (gain, pair)
        vv, rr = np.concatenate([np.tile(v[q], fine) for _, q in J]), np.concatenate([np.tile(r[q], fine) for _, q in J])
        Z = np.log(np.maximum(blocks(K, V, L, P, vv, np.concatenate([x.ravel() for x in X]), rows[rr], dyn, tau, kc, **kw), 1e-300) / TOL)
        o = 0
    for (k, q), x in zip(J, X if fine and sum(len(q) for _, q in J) else [None] * nq):
        if not len(q):
            continue
        _, x0, x1, y0, y1 = (t[q] for t in todo[k])
        xs, ys = np.vstack([x0, x1]), np.vstack([y0, y1])
        if fine:
            ys = np.vstack([y0, Z[k, o:o + x.size].reshape(x.shape), y1])
            xs = np.vstack([x0, x, x1])
            o += x.size
        b = np.argmax(ys > 0, axis=0)                                    # first gain that misses the requirement
        d = np.arange(len(q))
        f = np.clip(ys[b - 1, d] / (ys[b - 1, d] - ys[b, d]), 0, 1)
        hi[k, q] = xs[b - 1, d] * (xs[b, d] / xs[b - 1, d]) ** f
    out, small = np.zeros((2, nq, nv, nr)), np.full((nq, nv, nr), np.inf)
    out[1] = np.nan
    out[0][:, v, r], out[1][:, v, r] = hi, lo
    small[:, v, r] = E.min(axis=1)
    return out, small


def prepare(p, V, S=S, t_end=T_END, spans=64):
    return te.response(p, V, S=S, mem=memory(V, p.L, t_end), spans=spans)


def one(a):
    """Ranges of Kp for the vehicles of the stored boundaries: files of tube_dense.py (41 rows, no feedback) and of tube_steel.py (ten rows, feedback KC)."""
    path, fac, dense, feed, cut = a
    if os.path.exists(path):
        return 0.0
    import tube_shell as ts
    from tube_dense import save
    t0 = time.time()
    p, (dyn, tau) = st.steel(fac), te.suspension()
    sets = []
    for name, file, u, k, kc in (("0", dense, "U", "K", 0.0), ("%g" % KC, feed, "U_%g" % KC, "K_%g" % KC, KC)):
        with np.load(file) as z:
            assert np.allclose(z["factors"], fac)
            sets.append((name, kc, z["rows"], z[u][cut], np.where(np.isnan(z[k][cut]), 0.0, z[k][cut])))
    out, ok = {}, ts.reserve(p) > 1.0
    if ok:
        V = SPEED * fac[4]
        K = prepare(p, V)
    t1 = time.time()
    for name, kc, rows, U, star in sets:
        X, small = np.zeros((2, len(T_REQ)) + star.shape), np.full((len(T_REQ),) + star.shape, np.inf)
        if ok:
            X, small = search(K, V, p.L, te.vehicle(U, p), star, rows, dyn, tau, kc)
        out.update({"U" + name: U, "star" + name: star, "hi" + name: X[0].astype(np.float32), "lo" + name: X[1].astype(np.float32), "small" + name: small.astype(np.float32)})
    save(path, factors=fac, t_req=T_REQ, tol=TOL, kc=KC, seconds=(t1 - t0, time.time() - t1), **out)
    return time.time() - t0


def run(tmp, nproc=20, n=0):
    """All guideway samples, or n of them spread over the two loops (a trial whose files belong to the complete run)."""
    import analyse_tube_shell as at
    import tube_dense as de
    import tube_lines as tl
    from run_lowgain import low_priority
    d, d1, d2 = (tl.folder(tmp, x, st.H) for x in ("settle", "dense", "steel_feedback"))
    os.makedirs(d, exist_ok=True)
    fac = at.load(tmp, st.H)[2]
    J = np.arange(len(fac)) if not n else np.linspace(0, len(fac) - 1, n).astype(int)
    jobs = [(os.path.join(d, "g_%04d.npz" % i), fac[i], os.path.join(d1, "g_%04d.npz" % i), os.path.join(d2, "g_%04d.npz" % i), slice(N_V)) for i in J]
    half = de.CHUNK // 2                                                 # nominal guideway: files of half the length, so that no part takes much longer than the others
    nom = [(os.path.join(d, "nominal_%03d.npz" % i), np.ones(5), os.path.join(d1, "nominal_%03d.npz" % (i // 2)), os.path.join(d2, "nominal_%02d.npz" % (i // 2)), slice(half * (i % 2), half * (i % 2 + 1)))
           for i in range(1 if n else N_NOM // half)]
    jobs = [a for a in nom + jobs if not os.path.exists(a[0])]
    t0, work = time.time(), 0.0
    with Pool(nproc, initializer=low_priority) as pool:
        for k, s in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            work += s
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print("decay requirement: %d of %d, %.0f s elapsed, %.0f core-s" % (k + 1, len(jobs), time.time() - t0, work), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    import tube_settle_report as tr
    if sys.argv[2] == "run":
        run(sys.argv[1], *(int(x) for x in sys.argv[3:5]))
        sys.exit()
    getattr(tr, sys.argv[2])(sys.argv[1], *(int(x) for x in sys.argv[3:5]))
