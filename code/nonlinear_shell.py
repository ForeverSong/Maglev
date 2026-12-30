"""Transient model of the magnet above the evacuated steel tube with wall modes (tube_shell.py), with the exact electromagnetic equations and a limited
voltage (Sections 6.1 and 6.8, Supplement S11 and S13).

The tube is a ring of S spans; its radial displacement is expanded in cos(n theta) cos(kappa x), cos(n theta) sin(kappa x) with kappa = 2 pi m / (S L).  Each term is an
oscillator whose stiffness, damping and mass follow from the dynamic stiffness S_n(kappa, w) at low frequency (axial and circumferential
displacements quasi-static in their inertia).  The columns are springs that couple all terms, solved exactly in every step; terms with a natural
frequency above WC act by their static compliance, at the magnet as one massless degree of freedom, at a column in series with its spring.
The equations of the vehicle, the amplifier and the magnet and the time stepping are those of nonlinear_ring.simulate.  No code is shared with the
frequency-domain table except S_n, so that the growth of a small offset checks the boundaries of the classifier.

Usage (from the code folder):   python nonlinear_shell.py <results dir> check | run | report | fixed [n_processes]
  check   gain at which an offset of 0.01 mm starts to grow, relative to the classifier boundary; ring length, time step, WC -> nonlinear_shell_check.txt
  run     largest Kp up to which an initial offset of 1 mm decays (both signs, criterion of combined_event.py) with the voltage limits UMAX,
          vehicle with suspension and amplifier lag, nominal parameters                                                       -> nonlinear_shell.npz
  report  these limits against the pooled beta = 3 frontier of analyse_tube_shell.py                                          -> nonlinear_shell.txt
  fixed   wall of 22 mm with a controller that keeps to a constant gap instead of the periodic gap of the steady state: periodic state on the
          pooled beta = 3 frontier and largest Kp as in run, also without voltage limit                                       -> nonlinear_shell_fixed.npz, .txt
run takes about 26 min with 10 processes, check about 1 h with 9 processes, fixed about 2.4 h with 2 processes (it can be interrupted and resumed).
"""
import os
import pickle
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from types import SimpleNamespace  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import nonlinear_ring as nt  # noqa: E402
import tube_shell as ts  # noqa: E402

WC = 1500.0                                                             # rad/s
UMAX = np.array([1e3, 3e3, 1e4])                                        # V
ROWS = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.4, 2.0, 3.0]) * 1e4  # V s/m
Z0, DIST, NC, NF = 1e-3, 3000.0, 14, 8                                  # m; numbers of gains of the coarse and the fine search


class Ring(nt.Ring):
    """Interface of nonlinear_ring.Ring for the tube p and the speed V."""

    def __init__(self, p, V, spans=64, steps=192, wc=WC, phase=0.0, sponge=0.6, reference=True):
        p.Cmag = p.C
        self.p, self.V, self.steps, self.h = p, V, steps, p.L / V / steps
        h, Lr, w1 = self.h, spans * p.L, 100.0
        kap = 2.0 * np.pi * np.arange(int(14.0 * Lr / (2.0 * np.pi)) + 1) / Lr
        kap[0] = 1e-6
        n = np.arange(p.Nc + 1)[:, None] * np.ones(len(kap), dtype=int)
        K = np.array([ts.stiffness(p, i, kap, 0.0, damping=False).real for i in range(p.Nc + 1)])
        Ms = np.array([(K[i] - ts.stiffness(p, i, kap, w1, damping=False).real) / w1 ** 2 for i in range(p.Nc + 1)])
        Ms[0] = p.rhoA                                                  # n = 0 (stiff membrane): radial inertia only
        P = np.pi * p.p0 * np.maximum(n ** 2 - 1.0, 0.0)
        top = np.array([ts.patch(i, kap, p.lm, p.bm, p.Rt) for i in range(p.Nc + 1)])
        bot = np.array([(-1) ** i * ts.patch(i, kap, p.ls, p.bs, p.Rt) for i in range(p.Nc + 1)])
        c = np.where(kap < 1e-3, 1.0, 2.0) / Lr                         # generalised force of a unit point load per unit length
        use = K < wc ** 2 * Ms
        res = lambda s: float((np.where(use, 0.0, s ** 2 * c / K)).sum())
        k1, Kr, Mr, Pr, t, b = np.broadcast_to(kap, K.shape)[use], K[use], Ms[use], P[use], top[use], bot[use]
        ci = np.broadcast_to(c, K.shape)[use]
        self.nk = len(k1)
        self.k1, self.t = k1, t
        two = lambda x: np.concatenate([x, x])
        kr = 1.0 / res(top)                                             # massless degree of freedom at the magnet
        # generalised coordinates scaled so that their force is that of a unit load times the shape
        self.K = np.append(two(Kr / ci), kr)
        self.M = np.append(two(Mr / ci), 0.0)
        self.C = np.append(two((Kr + Pr) / ci), kr) * p.zeta
        if getattr(p, "eta", 0.0) > 0.0:                                # loss factor of the wall: the same loss per cycle at the natural frequency of each term
            self.C = np.append(two((Kr + Pr) / ci * p.eta / np.sqrt(np.maximum(Kr, 1e-12 * Kr.max()) / Mr)), kr * p.eta / 130.0)
        self.D = 1.0 / (self.M + h / 2 * self.C + h * h / 4 * self.K)
        xs = p.L * np.arange(spans)
        self.Phi = np.vstack([b[:, None] * np.cos(np.outer(k1, xs)), b[:, None] * np.sin(np.outer(k1, xs)), np.zeros((1, spans))])           # (ndof, support)
        ks = 1.0 / (1.0 / p.ks + res(bot))
        d = h / 2 + p.zeta
        Z = h / 2 * self.Phi.T @ (self.D[:, None] * self.Phi)
        self.S = -ks * np.linalg.inv(np.eye(spans) + ks * d * Z)
        self.Pd = (self.D * h / 2)[:, None] * self.Phi @ self.S           # velocities caused by the supports for given Phi^T (q + d v)
        self.d = d
        self.b = SimpleNamespace(ndof=len(self.K))
        self.MD, self.KD = self.M * self.D, h / 2 * self.K * self.D
        x = (spans // 2 + phase) * p.L + V * (np.arange(steps) + 0.5) * h
        self.N = [self.shape(y) for y in x]
        self.N1 = [self.shape(y + V * h / 2)[0] for y in x]
        G = [h / 2 * self.D * nn for nn, _ in self.N]
        self.G = [g + self.Pd @ (self.Phi.T @ (d * g)) for g in G]
        self.rot = np.cos(k1 * p.L), np.sin(k1 * p.L)
        self.layer(np.broadcast_to(np.arange(len(kap)), K.shape)[use], n[use], spans, phase, sponge)
        if reference:
            self.reference()

    def shape(self, x):
        c, s = np.cos(self.k1 * x), np.sin(self.k1 * x)
        return np.concatenate([self.t * c, self.t * s, [1.0]]), self.V * np.concatenate([-self.t * self.k1 * s, self.t * self.k1 * c, [0.0]])

    def free(self, q, v):
        x = self.MD[:, None] * v - self.KD[:, None] * q
        return x + self.Pd @ (self.Phi.T @ (q + self.d * x))

    def layer(self, m, n, spans, phase, sponge, start=0.3):
        """Absorbing layer opposite to the vehicle: once per span the fields are multiplied by exp(-sponge s(x)), with s rising smoothly from 0 at the
        distance start S L from the vehicle to 1 at S L / 2; one matrix per circumferential mode."""
        self.mask, Lr = [], spans * self.p.L
        if not sponge:
            return
        for i in np.unique(n):
            j = np.flatnonzero(n == i)
            nx = 4 * (m[j].max() + 8 * spans // 8 + 8)
            x = Lr * np.arange(nx) / nx
            d = np.abs((x - (spans // 2 + phase) * self.p.L + Lr / 2) % Lr - Lr / 2) / Lr
            z = np.clip((d - start) / (0.5 - start), 0.0, 1.0)
            w = np.exp(-sponge * z ** 2 * (3 - 2 * z))
            ang = np.outer(x, self.k1[j])
            E = np.hstack([np.cos(ang), np.sin(ang)])
            c = np.tile(np.where(m[j] == 0, 1.0, 2.0) / nx, 2)
            A = (c[:, None] * E.T * w) @ E
            z0 = np.flatnonzero(m[j] == 0) + len(j)                    # sin(0 x) has no field
            A[z0] = A[:, z0] = 0.0
            self.mask.append((np.concatenate([j, j + self.nk]), A))

    def roll(self, q):
        (c, s), k = self.rot, self.nk
        a, b = q[:k], q[k:2 * k]
        q = np.vstack([c[:, None] * a + s[:, None] * b, -s[:, None] * a + c[:, None] * b, q[2 * k:]])
        for j, A in self.mask:
            q[j] = A @ q[j]
        return q

    def reference(self):
        """Periodic state under the moving weight by GMRES on the map over one span; contact deflection as in nonlinear_ring.Ring.reference."""
        from scipy.sparse.linalg import LinearOperator, gmres
        n, W = self.b.ndof, self.p.M * self.p.g
        scale = np.concatenate([np.ones(n), np.full(n, 1e-2)])

        def period(y, w, d=None):
            q, v = y[:n, None], y[n:, None]
            for i in range(self.steps):
                vm = self.free(q, v) + self.G[i][:, None] * w
                qm = q + self.h / 2 * vm
                q, v = q + self.h * vm, 2 * vm - v
                v[-1] = 0.0                                               # massless
                if d is not None:
                    d.append((self.N[i][0] @ qm[:, 0], self.N1[i] @ q[:, 0]))
            return np.concatenate([self.roll(q)[:, 0], self.roll(v)[:, 0]])

        b = period(np.zeros(2 * n), W) * scale
        x, info = gmres(LinearOperator((2 * n, 2 * n), matvec=lambda y: y - period(y / scale, 0.0) * scale), b, rtol=1e-9, atol=0.0, restart=150, maxiter=4)
        d = []
        y = period(x / scale, W, d)
        self.closure = float(np.abs((y * scale - x)[:n]).max() / np.abs(x[:n]).max())
        w = np.array(d)
        self.dm, self.de = (self.p.gap - (w - w.mean())).T
        self.sag = w.mean()


def nominal(h):
    """Nominal tube with a wall of h mm, vehicle models and lags of configurations 0 and 1."""
    import run_tube as rt
    p = ts.tube(h=1e-3 * h)
    return p, rt.SPEED, [rt.setting(c, p.M)[2:4] for c in (0, 1)]


def boundary(h, rows):
    """Classifier boundary of configurations 0 and 1 on the given rows."""
    import run_tube as rt
    import two_mass as tm
    p, V, _ = nominal(h)
    tab = ts.build(p, V, frac=tm.fractions(V, p.L, (tm.CONFIGS[1],))[0], N=6)
    out = []
    for c in (0, 1):
        s = rt.setting(c, p.M)
        out.append(tm.windows(p, tab, np.asarray(rows), *s[1:])[1])
    return np.array(out)


def growth(a):
    """Growth per span of an offset of 0.01 mm at the gains kp (all in one run); inf: contact within a few spans."""
    h, c, kp, kd, kw, distance = a
    t0 = time.time()
    p, V, veh = nominal(h)
    R = Ring(p, V, **kw)
    _, env, _ = nt.simulate(R, np.asarray(kp), np.asarray(kd), np.inf, np.full(len(kp), 1e-5), distance, *veh[c], small=0.0)
    g = []
    for e in env.T:                                                     # second half of the spans before the offset exceeds 0.2 mm
        big = np.flatnonzero((e > 2e-4) | (e <= 0))
        e = e[:big[0]] if len(big) else e
        y = np.log(e[len(e) // 2:])
        g.append(np.exp(np.polyfit(np.arange(len(y)), y, 1)[0]) if len(y) > 3 else np.inf)
    return np.array(g), R.b.ndof, R.closure, 1e3 * (R.dm.max() - R.dm.min()), 1e3 * R.sag, time.time() - t0


def onset(fac, g):
    """Factor at which the growth per span first exceeds 1 (linear interpolation); 0 or inf if that is outside fac."""
    k = np.flatnonzero(~(g < 1.0))
    if not len(k):
        return np.inf
    k = k[0]
    if k == 0:
        return 0.0
    if not np.isfinite(g[k]):
        return fac[k]
    return fac[k - 1] + (fac[k] - fac[k - 1]) * (1.0 - g[k - 1]) / (g[k] - g[k - 1])


def check(tmp, pool, rows=(0.3e4, 0.5e4, 0.7e4, 1.0e4, 1.4e4, 2.0e4, 3.0e4), fac=(0.5, 0.7, 0.8, 0.88, 0.92, 0.95, 0.98, 1.01, 1.04, 1.08, 1.12)):
    L, B = [], dict(zip((16, 22), pool.starmap(boundary, [(16, rows), (22, rows)])))
    kws = [("64 spans", {}, (0, 1)), ("96 spans", dict(spans=96, sponge=0.4), (0, 1)), ("half time step", dict(steps=384), (1,)), ("WC 2200", dict(wc=2200.0), (0, 1))]
    J = [(h, c, np.outer(B[h][c], fac).ravel(), np.repeat(rows, len(fac)), kw, 1280.0) for h in (16, 22) for _, kw, cs in kws for c in cs]
    names = [k for k, _, cs in kws for c in cs] * 2
    for a, (g, nd, cl, rng, sag, s), name in zip(J, pool.imap(growth, J, chunksize=1), names):
        g = g.reshape(len(rows), -1)
        L.append("wall %d mm, configuration %d, %-14s (%d degrees of freedom, periodic state to %.0e, gap range %.2f mm, sag %.1f mm, %.0f s): onset of the growth / Kp*: %s"
                 % (a[0], a[1], name, nd, cl, rng, sag, s, "; ".join("Kd %.2g: %.3f" % (kd, onset(fac, y)) for kd, y in zip(rows, g))))
        L += ["      Kd %.2g, growth per span at %s Kp*: %s" % (kd, "/".join("%.2f" % x for x in fac), " ".join("%.4f" % x for x in y)) for kd, y in zip(rows, g)]
        print(L[-len(rows) - 1], flush=True)
    return L


def scan(R, grid, kd, umax, veh):
    """Last value of the grid up to which offsets of both signs decay and the next one (inf if there is none)."""
    n = len(grid)
    st, env, _ = nt.simulate(R, np.tile(grid, 2), kd, umax, np.repeat([Z0, -Z0], n), DIST, *veh, small=0.05)
    ok = ((st == 0) | ((st == 3) & (env[-1] < 0.5 * Z0))).reshape(2, -1).all(axis=0)
    k = n if ok.all() else int(np.argmin(ok))
    return grid[k - 1] if k else 0.0, grid[k] if k < n else np.inf


def limit(a):
    """Largest Kp at which 1 mm decays for one wall, row and voltage limit."""
    h, kd, umax, star, kw = a
    t0 = time.time()
    p, V, veh = nominal(h)
    R = Ring(p, V, **kw)
    low = 1.5 * p.R * np.sqrt(p.M * p.g / p.C)
    top = min(star, 8.0 * umax / Z0)
    lo, hi = scan(R, np.geomspace(low, top, NC), kd, umax, veh[1])
    if lo == 0.0:
        return 0.0, low, time.time() - t0
    if np.isfinite(hi):
        l2, h2 = scan(R, np.geomspace(lo, hi, NF + 2)[1:-1], kd, umax, veh[1])
        lo, hi = l2 or lo, min(h2, hi)
    return lo, hi, time.time() - t0


def scan_fixed(R, grid, kd, umax, veh, first=False):
    """As scan for the constant set-point: after the distance, runs from offsets of both signs must agree with the run without offset within half
    the offset, and that run must be periodic (change of its envelope over 20 spans below a tenth of the offset).  With first, the smallest gains
    may fail; the range then starts at the first gain that is tolerated, which is returned as well."""
    n = len(grid)
    st, env, _, _ = nt.simulate(R, np.tile(grid, 3), kd, umax, np.repeat([0.0, Z0, -Z0], n), DIST, *veh, small=0.0, fixed=True)
    st = st.reshape(3, n)
    e = np.full((3, 2, n), np.inf)
    if len(env) == int(round(DIST / R.p.L)):
        e = np.stack([env[-1], env[-21]]).reshape(2, 3, n).transpose(1, 0, 2)
    ok = (st == 3).all(axis=0) & (np.abs(e[1:, 0] - e[0, 0]).max(axis=0) < 0.5 * Z0) & (np.abs(e[0, 0] - e[0, 1]) < 0.1 * Z0)
    k0 = int(np.argmax(ok)) if first and ok.any() else 0
    k = n if ok[k0:].all() else k0 + int(np.argmin(ok[k0:]))
    out = grid[k - 1] if k else 0.0, grid[k] if k < n else np.inf
    return out + (grid[k0],) if first else out


def fixed_part(a):
    """kind limit: largest Kp for one row and voltage limit; kind state: largest error of the gap and voltage per span at the gains kp."""
    kind, h, kd, umax, x, kw = a
    t0 = time.time()
    p, V, veh = nominal(h)
    R = Ring(p, V, **kw)
    if kind == "state":
        st, env, _, volt = nt.simulate(R, x, kd, umax, np.zeros(len(x)), DIST, *veh[1], small=0.0, fixed=True)
        return st, env[-1], volt[-1], env[-21] if len(env) > 21 else env[0], time.time() - t0
    lo, hi, first = scan_fixed(R, np.geomspace(1.5 * p.R * np.sqrt(p.M * p.g / p.C), x, NC), kd, umax, veh[1], first=True)
    if lo and np.isfinite(hi):
        l2, h2 = scan_fixed(R, np.geomspace(lo, hi, NF + 2)[1:-1], kd, umax, veh[1])
        lo, hi = l2 or lo, min(h2, hi)
    return lo, hi, first, time.time() - t0


def fixed(tmp, pool, h=22, kw=dict(spans=48)):
    import results
    S, U = np.load(results.path(tmp, "tube_shell")), np.append(UMAX, np.inf)
    j = [int(np.argmin(np.abs(S["rows_%d_1" % h] - x))) for x in ROWS]
    star, m = S["nom_%d_1" % h][j], S["m_all_%d_1" % h][j] / 100
    f3 = star * (1 - m)
    J = [("state", h, kd, np.inf, np.array([f3[i], 0.5 * star[i]]), kw) for i, kd in enumerate(ROWS)]
    J += [("limit", h, kd, u, star[i], kw) for u in U for i, kd in enumerate(ROWS)]
    part = os.path.join(tmp, "nonlinear_shell_fixed.part")               # finished parts, so that an interrupted run can be resumed
    r = {}
    if os.path.exists(part):
        with open(part, "rb") as fh:
            r = pickle.load(fh)
    todo = [k for k in range(len(J)) if k not in r]
    for k, x in zip(todo, pool.imap(fixed_part, [J[k] for k in todo], chunksize=1)):
        r[k] = x
        with open(part + "2", "wb") as fh:
            pickle.dump(r, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(part + "2", part)
        print("%d of %d: %s, Kd %.2g, %g kV: %s, %.0f s" % (k + 1, len(J), J[k][0], J[k][2], J[k][3] / 1e3, x[:-1], x[-1]), flush=True)
    r = [r[k] for k in range(len(J))]
    n = len(ROWS)
    state, lim = r[:n], np.array(r[n:])[:, :3].reshape(len(U), n, 3)
    g = lambda y: " ".join("%6.3g" % v for v in y)
    L = ["wall %d mm, suspension and lag 0.2 ms, constant set-point of the gap: Kd (1e4 V s/m) %s" % (h, g(ROWS / 1e4)),
         "   nominal boundary (1e5 V/m)              %s" % g(star / 1e5), "   pooled beta = 3 frontier                %s" % g(f3 / 1e5)]
    for i, name in enumerate(("on the frontier", "at half the boundary")):
        L += ["   periodic state %s: status %s; largest error of the gap (mm) %s; 20 spans before %s; largest voltage (kV) %s"
              % (name, " ".join("%d" % s[0][i] for s in state), g([1e3 * s[1][i] for s in state]), g([1e3 * s[3][i] for s in state]), g([s[2][i] / 1e3 for s in state]))]
    for k, u in enumerate(U):
        lo, hi = lim[k, :, 0], lim[k, :, 1]
        if lim[k, :, 2].max() > lim[k, :, 2].min():
            L.append("   smallest Kp of this range, %5g kV    %s" % (u / 1e3, g(lim[k, :, 2] / 1e5)))
        L.append("   1 mm decays up to Kp, %5g kV         %s | next gain %s | frontier lower on %d of %d rows; limit / boundary %.2f-%.2f" % (u / 1e3, g(lo / 1e5), g(hi / 1e5), (f3 <= lo).sum(), n, (lo / star).min(), (lo / star).max()))
    np.savez(os.path.join(tmp, "nonlinear_shell_fixed.npz"), rows=ROWS, umax=U, star=star, frontier=f3, lo=lim[..., 0], hi=lim[..., 1], first=lim[..., 2], status=np.array([s[0] for s in state]),
             gap=np.array([s[1] for s in state]), volt=np.array([s[2] for s in state]), z0=Z0)
    return L


def run(tmp, pool):
    path = os.path.join(tmp, "nonlinear_shell.npz")
    B = dict(zip((16, 22), pool.starmap(boundary, [(h, ROWS) for h in (16, 22)])))
    J = [(h, kd, u, B[h][1][j], dict(spans=48)) for h in (16, 22) for u in UMAX for j, kd in enumerate(ROWS)]
    r = []
    for k, x in enumerate(pool.imap(limit, J, chunksize=1)):
        r.append(x)
        print("%d of %d: wall %d mm, %g kV, Kd %.2g: %.3g-%.3g, %.0f s" % (k + 1, len(J), J[k][0], J[k][2] / 1e3, J[k][1], *x), flush=True)
    r = np.array(r).reshape(2, len(UMAX), len(ROWS), 3)
    np.savez(path, walls=np.array([16, 22]), rows=ROWS, umax=UMAX, star=np.array([B[h][1] for h in (16, 22)]), lo=r[..., 0], hi=r[..., 1], z0=Z0)
    return report(tmp)


def report(tmp, pool=None):
    import results
    D, S, L = np.load(os.path.join(tmp, "nonlinear_shell.npz")), np.load(results.path(tmp, "tube_shell")), []
    for i, h in enumerate(D["walls"]):
        r = S["rows_%d_1" % h]
        j = [int(np.argmin(np.abs(r - x))) for x in D["rows"]]
        f3 = S["nom_%d_1" % h][j] * (1 - S["m_all_%d_1" % h][j] / 100)
        L.append("wall %d mm, suspension and lag 0.2 ms: Kd (1e4 V s/m) %s" % (h, " ".join("%6.2g" % (x / 1e4) for x in D["rows"])))
        L.append("   nominal boundary (1e5 V/m)        %s" % " ".join("%6.3g" % (x / 1e5) for x in D["star"][i]))
        L.append("   pooled beta = 3 frontier          %s" % " ".join("%6.3g" % (x / 1e5) for x in f3))
        for n, u in enumerate(D["umax"]):
            lo, hi = D["lo"][i, n], D["hi"][i, n]
            k = np.where(np.isfinite(hi), np.sqrt(np.maximum(lo, 1e-9) * np.where(np.isfinite(hi), hi, 1.0)), lo)
            full = ~np.isfinite(hi) & (lo > 0.98 * D["star"][i])
            L.append("   1 mm decays up to Kp, %5g kV      %s | times z0 / U_max: %s | frontier lower on %d of %d rows"
                     % (u / 1e3, " ".join(("%6.3g" % (x / 1e5)) + ("*" if q else "") for x, q in zip(k, full)), " ".join("%.2f" % (x * Z0 / u) for x in k), (f3 < k).sum(), len(k)))
    L.append("*: up to the nominal boundary")
    return L


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    from multiprocessing import Pool
    from run_lowgain import low_priority
    t0_ = time.time()
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 16, initializer=low_priority) as pool_:
        text = dict(check=check, run=run, report=report, fixed=fixed)[sys.argv[2]](sys.argv[1], pool_)
    with open(os.path.join(sys.argv[1], "nonlinear_shell%s.txt" % ("_" + sys.argv[2] if sys.argv[2] in ("check", "fixed") else "")), "w", encoding="utf-8") as fh_:
        fh_.write("\n".join(text) + "\n")
    print("\n".join(text))
    print("%.0f s" % (time.time() - t0_))
