"""Reference guideway at V/Vc = 0.8: gains admitted by a limited voltage against the pooled beta = 3 frontier (Section 6.8, Fig. S5(c), Supplement S13).

Usage (from the code folder):   python nonlinear_voltage.py <results dir> check | run | refine | report  [n_processes]     (check 1 min, run 5 min with 20 processes)

Model, start and sign convention of nonlinear_ring.py on the ring of the reference guideway (exact electromagnetic equations, total voltage clipped at
+-U_max, initial offset z0 of the gap in both directions, magnet force equal to the weight).  An offset is tolerated if the gap neither closes nor
exceeds 0.1 m and the deviation falls to 5 % of the offset, or is below half of it after the distance given (slow decay at small Kp / Kd).
  run     offset   largest tolerated offset on the pooled beta = 3 frontier, rows of small gains (run_lowgain.py) and of large gains
          gain     largest Kp up to which an offset of 1 mm or 0.3 mm is tolerated, large gains, ideal voltage; 1 mm also with an amplifier lag of 0.2 ms
          -> nonlinear_voltage.npz, .txt
  refine  second search of the largest Kp between the two neighbouring values of the first one (last step of run, 0.5 % resolution)
  check   growth of a small offset around the boundary of the upper branch for several time steps; time step, ring length and starting point for the
          admissible Kp -> nonlinear_voltage_check.txt
  report  the text again from nonlinear_voltage.npz
"""
import os
import re
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import nonlinear_ring as nt  # noqa: E402  (sets one thread per process)
import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

UMAX = (1e3, 3e3, 1e4, 3e4, np.inf)                                    # V
Z = np.geomspace(0.02e-3, 14e-3, 56)                                   # m
F = np.geomspace(0.04, 0.99, 64)                                       # Kp / Kp*
Z0 = (1e-3, 0.3e-3)
BIG = np.array([1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.2, 3.6, 3.9, 4.2, 4.5, 4.8, 5.2, 5.6, 6.0]) * 1e5
RING, TAU = (0.8, 32, 160), 2e-4


def tolerated(key, kp, kd, umax, z0, distance, tau):
    """Boolean per case, both signs of the offset combined."""
    R, n = nt.ring(*key), max(np.size(kp), np.size(z0))
    kp, z = np.broadcast_to(kp, n), np.broadcast_to(z0, n)
    st, env, _ = nt.simulate(R, np.tile(kp, 2), kd, umax, np.concatenate([z, -z]), distance, None, tau, small=0.05)
    ok = (st == 0) | ((st == 3) & (env[-1] < 0.5 * np.tile(z, 2)))
    return ok.reshape(2, -1).all(axis=0), (st == 3).sum()


def job(a):
    """kind 'offset': largest offset of the list up to which all are tolerated; kind 'gain': largest Kp of the list, same rule.  Returns value, next one."""
    kind, key, kp, kd, umax, z0, distance, tau = a
    ok, slow = tolerated(key, kp, kd, umax, z0, distance, tau)
    x = z0 if kind == "offset" else kp
    k = np.flatnonzero(~ok)[0] if not ok.all() else len(x)
    return (x[k - 1] if k else 0.0), (x[k] if k < len(x) else np.inf), slow


def growth(a):
    steps, kp, kd = a
    R = nt.ring(0.8, 32, steps)
    _, env, _ = nt.simulate(R, kp, kd, np.inf, np.array([1e-5]), 3200.0, small=0.0)
    y = np.log(env[len(env) // 2:, 0])
    return np.exp(np.polyfit(np.arange(len(y)), y, 1)[0])


def frontiers(tmp):
    """Rows, nominal upper boundary and pooled beta = 3 frontier: small gains, large gains, large gains with the amplifier lag."""
    import pooled_best as pb
    import reliability as rl
    small, on = [], False
    for line in open(os.path.join(tmp, "lowgain_M075.txt"), encoding="utf-8"):
        if re.match(r"v\d+: ", line):
            on = line.startswith("v080")
        m = re.search(r"Kd=([\d.]+)e4: window [\d.]+-([\d.]+) \| upper end.*?all ([\d.]+) .*? best beta ([\d.]+)", line)
        if on and m and float(m.group(4)) > 3:                              # rows on which some gain reaches beta = 3
            small.append((float(m.group(1)) * 1e4, float(m.group(2)) * 1e4, float(m.group(2)) * 1e4 * (1 - float(m.group(3)) / 100)))
    s, d = pb.surrogate(tmp, "v080"), pb.direct(tmp, "v080")
    ok = np.isfinite(s["p3"])
    kd = np.concatenate([s["KDF"][ok], d["rows"]])
    f3 = np.concatenate([s["p3"][ok], d["est"][1]])
    o = np.argsort(kd)
    tab = dict(np.load(os.path.join(tmp, "gamma_table_v080.npz")))
    star = rl.boundary(tab, rl.vehicle_params(np.zeros(len(rl.VEHICLE))), BIG)[0]
    big = []
    for k, ks in zip(BIG, star):
        i = o[np.argmin(np.abs(kd[o] - k))]
        assert abs(kd[i] - k) < 1.0
        big.append((k, ks, f3[i]))
    lag, on = [], False
    for line in open(os.path.join(tmp, "actuator_v080_M075.txt"), encoding="utf-8"):
        if line.startswith("v080"):
            on = "lag 0.2 ms" in line and "voltage" in line
        m = re.search(r"Kd=([\d.e]+): nominal [\d.e+]+-([\d.e+]+) .*? direct ([\d.]+)", line)
        if on and m:
            lag.append((float(m.group(1)), float(m.group(2)), float(m.group(2)) * (1 - float(m.group(3)) / 100)))
    return [np.array(x).T for x in (small, big, lag)]


def run(tmp, pool):
    small, big, lag = frontiers(tmp)
    jobs, idx = [], []
    for g, fr in (("small", small), ("big", big)):
        for i, (kd, _, f3) in enumerate(fr.T):
            for n, u in enumerate(UMAX):
                jobs.append(("offset", RING, f3, kd, u, Z, 12000.0 if g == "small" else 3000.0, 0.0))
                idx.append(("offset_" + g, i, n))
    for m, z0 in enumerate(Z0):
        for i, (kd, k, _) in enumerate(big.T):
            for n, u in enumerate(UMAX):
                jobs.append(("gain", RING, F * k, kd, u, z0, 3000.0, 0.0))
                idx.append(("gain_%d" % m, i, n))
    for i, (kd, k, _) in enumerate(lag.T):
        for n, u in enumerate(UMAX):
            jobs.append(("gain", RING, F * k, kd, u, Z0[0], 3000.0, TAU))
            idx.append(("gain_lag", i, n))
    out = {k: np.full((sum(1 for x in idx if x[0] == k) // len(UMAX), len(UMAX), 3), np.nan) for k in dict.fromkeys(x[0] for x in idx)}
    for (k, i, n), r in zip(idx, pool.map(job, jobs, chunksize=1)):
        out[k][i, n] = r
    np.savez(os.path.join(tmp, "nonlinear_voltage.npz"), umax=np.array(UMAX), z0=np.array(Z0), small=small, big=big, lag=lag, **out)
    return refine(tmp, pool)


def refine(tmp, pool):
    D = dict(np.load(os.path.join(tmp, "nonlinear_voltage.npz")))
    jobs, idx = [], []
    for key, fr, z0, tau in (("gain_0", "big", Z0[0], 0.0), ("gain_1", "big", Z0[1], 0.0), ("gain_lag", "lag", Z0[0], TAU)):
        for i, kd in enumerate(D[fr][0]):
            for n, u in enumerate(D["umax"]):
                lo, hi = D[key][i, n, :2]
                if np.isfinite(hi) and hi > 1.01 * lo:                       # otherwise tolerated up to 0.99 Kp*, or refined already
                    jobs.append(("gain", RING, np.geomspace(lo, hi, 11)[1:-1], kd, u, z0, 3000.0, tau))
                    idx.append((key, i, n))
    for (key, i, n), (x, nxt, slow) in zip(idx, pool.map(job, jobs, chunksize=1)):
        D[key][i, n] = x or D[key][i, n, 0], min(nxt, D[key][i, n, 1]), D[key][i, n, 2] + slow
    np.savez(os.path.join(tmp, "nonlinear_voltage.npz"), **D)
    return report(tmp)


def report(tmp, pool=None):
    D, L = np.load(os.path.join(tmp, "nonlinear_voltage.npz")), []
    U, name = D["umax"], lambda u: "no limit" if np.isinf(u) else "%2.0f kV" % (u / 1e3)
    for g, text in (("small", "small gains"), ("big", "large gains")):
        kd, k, f3 = D[g]
        z = 1e3 * D["offset_" + g][:, :, 0]
        L.append("reference guideway, V/Vc = 0.8, ideal voltage, %s, pooled beta = 3 frontier" % text)
        L.append("   Kd (1e5 V s/m) " + " ".join("%6.3f" % (x / 1e5) for x in kd))
        L.append("   Kp (1e6 V/m)   " + " ".join("%6.3f" % (x / 1e6) for x in f3))
        for n, u in enumerate(U):
            x = z[:, n]
            L.append("   %-8s largest tolerated offset (mm) %s | median %.2f, range %.2f-%.2f" % (name(u), " ".join("%5.2f" % v for v in x), np.median(x), x.min(), x.max()))
        q = z[:, :-1] * 1e-3 * f3[:, None] / U[None, :-1]
        m = z[:, :-1] < 0.8 * z[:, -1:]                                    # cases in which the voltage, not the closing gap, sets the offset
        if m.any():
            L.append("   offset times Kp over U_max where the voltage sets the offset (%d of %d cases): %.2f-%.2f, median %.2f" % (m.sum(), m.size, q[m].min(), q[m].max(), np.median(q[m])))
    for key, fr, text in (("gain_0", "big", "ideal voltage, offset 1 mm"), ("gain_1", "big", "ideal voltage, offset 0.3 mm"), ("gain_lag", "lag", "amplifier lag 0.2 ms, offset 1 mm")):
        kd, k, f3 = D[fr]
        L.append("largest Kp (1e6 V/m) that tolerates the offset: %s" % text)
        L.append("   Kd (1e5 V s/m) " + " ".join("%6.2f" % (x / 1e5) for x in kd))
        L.append("   beta = 3       " + " ".join("%6.2f" % (x / 1e6) for x in f3))
        for n, u in enumerate(U):
            x = D[key][:, n, 0]
            act = x >= f3 * (1 - 1e-9)
            L.append("   %-8s       %s | frontier is the lower limit on %d of %d rows: %s" % (name(u), " ".join("%6.2f" % (v / 1e6) for v in x), act.sum(), len(x), " ".join("%.3g" % (v / 1e5) for v in kd[act])))
        for n, u in enumerate(U[:-1]):
            x, act = D[key][:, n, 0], D[key][:, n, 0] >= f3 * (1 - 1e-9)
            v = (x < 0.98 * D[key][:, -1, 0]) & (kd >= 2e5)                  # rows on which the voltage lowers the limit
            t = "   %-8s Kp/Kd of the limit, Kd >= 2e5, where the voltage lowers it (%d rows): " % (name(u), v.sum())
            t += "%.1f-%.1f 1/s, median %.1f" % ((x / kd)[v].min(), (x / kd)[v].max(), np.median((x / kd)[v])) if v.any() else "-"
            if v.any():
                e = x[v] * (Z0[1] if key == "gain_1" else Z0[0]) / u
                t += "; %.1f-%.1f times U_max/z0" % (e.min(), e.max())
            m = 100 * (1 - f3 / k)
            t += " | pooled beta = 3 margin where the frontier is the lower limit: %.1f-%.1f %%, median %.1f %%" % (m[act].min(), m[act].max(), np.median(m[act])) if act.any() else ""
            t += "; elsewhere the limit is %.2f-%.2f of the frontier" % ((x / f3)[~act].min(), (x / f3)[~act].max()) if (~act).any() else ""
            L.append(t)
    L.append("cases that end between 5 and 50 %% of the offset or do not decay within the distance: %d" % sum(int(D[k][:, :, 2].sum()) for k in D.files if k.startswith(("offset", "gain"))))
    return L


def check(tmp, pool):
    L, (_, big, _) = [], frontiers(tmp)
    j = int(np.argmin(np.abs(big[0] - 5.2e5)))
    fac, steps = (0.985, 0.99, 0.995, 1.0, 1.005, 1.01), (37, 80, 160, 320)
    g = pool.map_async(growth, [(s, f * big[1][j], big[0][j]) for s in steps for f in fac], chunksize=1)
    sel = [(i, u) for i in (0, 9, j) for u in (3e3, 1e4)]
    var = (("base", RING), ("half time step", (0.8, 32, 320)), ("64 spans", (0.8, 64, 160)), ("start at 1/2 span", (0.8, 32, 160, 0.5)))
    v = pool.map(job, [("gain", k, F * big[1][i], big[0][i], u, Z0[0], 3000.0, 0.0) for _, k in var for i, u in sel], chunksize=1)
    L.append("growth per span of an offset of 0.01 mm, Kd=%.3g, unlimited voltage, at %s Kp*" % (big[0][j], " ".join("%g" % f for f in fac)))
    for s, x in zip(steps, np.array(g.get()).reshape(len(steps), len(fac))):
        L.append("   %3d steps per span (%.2f ms): %s; growth 1 at %.4f Kp*" % (s, 16.0 / nt.ring(0.8, 32, 160).V / s * 1e3, " ".join("%.5f" % y for y in x), np.interp(1.0, x, fac)))
    L.append("largest Kp that tolerates 1 mm (1e6 V/m); cases: " + "; ".join("Kd %.2g, %g kV" % (big[0][i], u / 1e3) for i, u in sel))
    for (n, _), x in zip(var, np.array(v)[:, 0].reshape(len(var), -1)):
        L.append("   %-18s %s" % (n, " ".join("%6.2f" % (y / 1e6) for y in x)))
    L.append("   step of the search: %.1f %%" % (100 * (F[1] / F[0] - 1)))
    return L


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    t0 = time.time()
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 20) as pool_:
        text = dict(check=check, run=run, refine=refine, report=report)[sys.argv[2]](sys.argv[1], pool_)
    with open(os.path.join(sys.argv[1], "nonlinear_voltage%s.txt" % ("_check" if sys.argv[2] == "check" else "")), "w", encoding="utf-8") as fh_:
        fh_.write("\n".join(text) + "\n")
    print("\n".join(text))
    print("%.0f s" % (time.time() - t0))
