"""Check, run and evaluation of tube_event.py."""
import glob
import os
import sys
import time

import numpy as np
from multiprocessing import Pool
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import tube_event as te  # noqa: E402
import tube_steel as st  # noqa: E402

FAC = np.array([0.6, 0.8, 0.88, 0.92, 0.96, 0.99, 1.02, 1.05, 1.09, 1.14, 1.2])


def check_part(a):
    """Onset of the growth of an offset of 0.01 mm over the classifier boundary; settled oscillation and decay at the constant set-point."""
    name, steel, S, spans, dist, nom, rows = a
    import nonlinear_shell as ns
    import tube_shell as ts
    t0 = time.time()
    p, V, (dyn, tau) = st.steel() if steel else ts.tube(h=0.022), 1000 / 3.6, te.suspension()
    K = te.response(p, V, S, int(round(dist / p.L)), spans)
    t1 = time.time()
    r, f = (x.ravel() for x in np.meshgrid(np.arange(len(rows)), FAC, indexing="ij"))
    n = len(r)
    veh = np.repeat(np.array([[p.M], [p.C], [p.R], [p.gap]]), n, axis=1)
    e = te.simulate(K, V, p.L, veh, nom[r] * f, rows[r], np.full(n, 1e9), np.full(n, 1e-5), dyn, tau, distance=dist, trace=True, follow=True)[3]
    g = []
    for y in e.T:                                                       # second half of the spans before the offset exceeds 0.2 mm
        big = np.flatnonzero(~(y < 2e-4))
        y = np.log(y[:big[0]] if len(big) else y)
        g.append(np.exp(np.polyfit(np.arange(len(y) - len(y) // 2), y[len(y) // 2:], 1)[0]) if len(y) > 6 else np.inf)
    g = np.array(g).reshape(len(rows), -1)
    f3 = FRONT(rows)                                                     # largest gain kept at the constant set-point, 1 mm offset of both signs
    q = np.geomspace(0.12, 1.1, 24)
    r2, f2, z, u = (x.ravel() for x in np.meshgrid(np.arange(len(rows)), q, (1e-3, -1e-3), te.UMAX, indexing="ij"))
    lost, ch, _ = te.simulate(K, V, p.L, np.repeat(veh[:, :1], len(r2), axis=1), f3[r2] * f2, rows[r2], u, z, dyn, tau, distance=dist)
    lost = lost.reshape(len(rows), len(q), 2, -1).any(axis=2)
    top = np.array([[q[max(np.flatnonzero(~x))] if (~x).any() else 0.0 for x in y.T] for y in lost])        # largest share of the frontier that is kept
    low = np.array([[q[min(np.flatnonzero(~x))] if (~x).any() else 0.0 for x in y.T] for y in lost])
    hole = np.array([[(x[np.argmax(~x):len(x) - np.argmax(~x[::-1])]).sum() if (~x).any() else 0 for x in y.T] for y in lost])
    slow = ((ch.reshape(len(rows), len(q), 2, -1) > te.SETTLED).any(axis=2) & ~lost).sum(axis=1)
    return name, t1 - t0, time.time() - t1, np.array([ns.onset(FAC, y) for y in g]), top, low, hole, slow


def FRONT(rows):
    return te.frontier(TMP[0])[1]


TMP = [os.path.join(here, "..", "results")]


def check(tmp, nproc=8):
    from run_lowgain import low_priority
    import results
    with np.load(results.path(tmp, "tube_loss")) as d:
        rows, nv, nl = d["rows"], d["nom_tail"], d["nom_loss"]
    J = [("viscous, 64 steps, ring of 64 spans, 1 km", False, 64, 64, 992.0, nv, rows), ("steel, 64 steps, ring of 64 spans, 1 km", True, 64, 64, 992.0, nl, rows),
         ("steel, 96 steps, ring of 64 spans, 1 km", True, 96, 64, 992.0, nl, rows), ("steel, 64 steps, ring of 96 spans, 1 km", True, 64, 96, 992.0, nl, rows),
         ("steel, 64 steps, ring of 64 spans, 3 km", True, 64, 64, 3008.0, nl, rows), ("steel, 64 steps, ring of 48 spans, 1 km", True, 64, 48, 992.0, nl, rows)]
    f = lambda x: " ".join("%6.3f" % y for y in x)
    L = ["Kd (1e4 V s/m): " + f(rows / 1e4)]
    with Pool(nproc, initializer=low_priority) as pool:
        for name, s, s2, on, top, low, hole, slow in pool.imap(check_part, J, chunksize=1):
            L += ["%s (response %.0f s, runs %.0f s)" % (name, s, s2), "   onset of the growth / classifier boundary:             %s" % f(on)]
            for l, u in enumerate(te.UMAX):
                L += ["   constant set-point, %2.0f kV, offsets of 1 mm: kept up to %s of the pooled frontier (24 values, ratio 1.10)" % (u / 1e3, f(top[:, l])),
                      "                                               kept from  %s; lost in between %s; not settled %s"
                      % (f(low[:, l]), " ".join("%d" % x for x in hole[:, l]), " ".join("%d" % x for x in slow[:, l]))]
            print("\n".join(L[-8:]), flush=True)
    with open(os.path.join(tmp, "tube_event_check.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def folder(tmp):
    import tube_lines as tl
    return tl.folder(tmp, "steel_event", st.H)


def run(tmp, nproc=20, n=0):
    import analyse_tube_shell as at
    from run_lowgain import low_priority
    d = folder(tmp)
    os.makedirs(d, exist_ok=True)
    fac = at.load(tmp, st.H)[2]
    rows, f3, _ = te.frontier(tmp)
    jobs = [(os.path.join(d, "g_%04d.npz" % i), i, f, rows, f3) for i, f in enumerate(fac[:n or None])]
    jobs = [a for a in jobs if not os.path.exists(a[0])]
    t0, work = time.time(), 0.0
    with Pool(nproc, initializer=low_priority) as pool:
        for k, s in enumerate(pool.imap_unordered(te.one, jobs, chunksize=1)):
            work += s
            if (k + 1) % 10 == 0 or k + 1 == len(jobs):
                print("event: %d of %d, %.0f s elapsed, %.0f core-s" % (k + 1, len(jobs), time.time() - t0, work), flush=True)


def voltage(tmp):
    """Largest voltage of the periodic state at the constant set-point on the pooled beta = 3 frontier of the stability, nominal system without a limit."""
    from run_lowgain import low_priority
    low_priority()
    rows, f3, _ = te.frontier(tmp)
    L = []
    for name, p, k in (("loss factor of steel", st.steel(), f3),):
        dyn, tau = te.suspension()
        K = te.response(p, 1000 / 3.6)
        n = len(rows)
        veh = np.repeat(np.array([[p.M], [p.C], [p.R], [p.gap]]), n, axis=1)
        for dist in (te.DIST, 2 * te.DIST, 8 * te.DIST):
            lost, ch, up = te.simulate(K, 1000 / 3.6, p.L, veh, k, rows, np.full(n, 1e9), np.zeros(n), dyn, tau, distance=dist, settled=True)
            L.append("%s, %.0f m: lost %s; largest change of the gap between two spans %.1e m; voltage (kV) on the rows Kd %s: %s"
                     % (name, dist, lost.any(), ch.max(), " ".join("%g" % (x / 1e4) for x in rows), " ".join("%.2f" % (x / 1e3) for x in up)))
    print("\n".join(L))
    with open(os.path.join(tmp, "tube_event_voltage.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def load(tmp):
    """Samples of the run with the classifier boundaries of the same vehicles (tube_steel.py feedback); weights of the vehicles and of the guideways."""
    import analyse_tube_shell as at
    import tube_lines as tl
    which, fac, w = at.load(tmp, st.H)[1:]
    D, idx = tl.read(folder(tmp))
    F, jdx = tl.read(tl.folder(tmp, "steel_feedback", st.H))
    F = dict(zip(jdx, F))
    for i, d in zip(idx, D):
        assert np.allclose(d["factors"], fac[i]) and np.allclose(d["U"], F[i]["U_event"][:len(d["U"])])
    K = np.array([np.where(np.isnan(F[i]["K_event"]), 0.0, F[i]["K_event"])[:len(d["U"])] for i, d in zip(idx, D)])
    U = np.array([d["U"] for d in D])
    v = np.exp(-0.5 * (U ** 2).sum(axis=2) * (1 - 1 / st.SIG_E ** 2)) * st.SIG_E ** U.shape[2] / U.shape[1]
    return D, K, v, which[idx], w[idx] / w[idx].sum()


def extra(D, K, v):
    """Per guideway, gain, row and limit: weight of the vehicles that are stable and lose the levitation."""
    kp, out = D[0]["kp"], []
    for d, k, u in zip(D, K, v):
        bad = d["lost"] & (k[:, :, None] > kp)[..., None]                 # (vehicle, row, gain, limit)
        out.append(np.tensordot(u, bad, 1))
    return kp, np.array(out)


def frontiers(K, v, w, kp, E, p, nq=300):
    """Frontier of the stability and of the combined event for each limit (1 + limits, row): the part of the probability due to the limit is interpolated in ln Kp."""
    out = np.empty((1 + E.shape[3], K.shape[2]))
    e = np.tensordot(w, E, 1)                                            # (row, gain, limit)
    W = w[:, None] * v
    for j in range(K.shape[2]):
        q = np.geomspace(kp[j, 0], 1.02 * kp[j, -1], nq)
        o = np.argsort(K[:, :, j], axis=None)
        c = np.append(0.0, np.cumsum(W.ravel()[o]))
        ps = c[np.searchsorted(K[:, :, j].ravel()[o], q)]
        for l in range(1 + E.shape[3]):
            x = ps if l == 0 else ps + np.interp(np.log(q), np.log(kp[j]), e[j, :, l - 1])
            ok = np.flatnonzero(x <= p)
            out[l, j] = q[ok[-1]] if len(ok) else np.nan
    return out


def report(tmp, n_boot=200):
    import results
    D, K, v, which, w = load(tmp)
    rows, f3, nom = te.frontier(tmp)
    kp, E = extra(D, K, v)
    p3, row = norm.cdf(-3.0), lambda x, f="%.1f": " ".join(f % y for y in x)
    q = frontiers(K, v, w, kp, E, p3)
    rng, boot = np.random.default_rng(12), []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(np.where(which == k)[0], (which == k).sum()) for k in np.unique(which)])
        boot.append(frontiers(K[i], v[i], w[i] / w[i].sum(), kp, E[i], p3))
    b = np.array(boot)
    rel = b[:, 1:] / b[:, :1]
    lo, hi = np.nanquantile(rel, [0.05, 0.95], axis=0)
    L = ["combined event of the tube, constant set-point: %d guideway samples, %d vehicles and offsets each (standard deviation %.1f mm), %.0f m; %d of %d cases computed; response %.0f s, runs %.0f s (medians)"
         % (len(D), K.shape[1], 1e3 * te.Z_SD, te.DIST, sum(int(d["cases"]) for d in D), len(D) * E.shape[1] * E.shape[2] * E.shape[3] * K.shape[1], *np.median([d["seconds"] for d in D], axis=0)),
         "Kd (1e4 V s/m):                       " + row(rows / 1e4, "%6.2g"),
         "nominal boundary (1e5 V/m):           " + row(nom / 1e5, "%6.3g"),
         "beta = 3, stability, tube_loss.py:    " + row(f3 / 1e5, "%6.3g"),
         "beta = 3, stability, these vehicles:  " + row(q[0] / 1e5, "%6.3g") + " | ratio " + row(q[0] / f3, "%.3f")]
    P = np.tensordot(w, E, 1)
    save = dict(rows=rows, kp=kp, umax=te.UMAX, stability=q[0], combined=q[1:], nom=nom, f3=f3, low=lo, high=hi, extra=P)
    for l, u in enumerate(te.UMAX):
        r = q[1 + l] / q[0]
        m = 100 * (1 - q[1 + l] / nom)
        L += ["U_max %2.0f kV: combined frontier (1e5)   %s" % (u / 1e3, row(q[1 + l] / 1e5, "%6.3g")),
              "      over the frontier of the stability %s (90 %% intervals %s); below 0.98 on %d rows" % (row(r, "%6.3f"), " ".join("%.2f-%.2f" % x for x in zip(lo[l], hi[l])), (r < 0.98).sum()),
              "      margin to the nominal boundary (%%): %s, median %.1f; scaled to the frontier of tube_loss.py: %s, median %.1f"
              % (row(m), np.nanmedian(m), row(100 * (1 - r * f3 / nom)), np.nanmedian(100 * (1 - r * f3 / nom))),
              "      probability of a loss of the levitation while stable, largest over the gains %s; at the frontier of the stability %s" % (row(P[:, :, l].max(axis=1), "%.1e"), row(P[:, -1, l], "%.1e"))]
        save["ratio_%g" % u] = r
        for j in range(len(rows)):
            L.append("         Kd %.2g: Kp/f3 %s | %s" % (rows[j] / 1e4, row(kp[j] / f3[j], "%.2f"), row(P[j, :, l], "%.1e")))
    path = results.path(tmp, "tube_event")
    np.savez(path, **save)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
