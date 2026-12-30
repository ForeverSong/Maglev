"""Reliability of the evacuated steel tube at 1000 km/h with a frequency-independent loss factor of the wall instead of viscous damping
(vehicle with suspension and an amplifier lag of 0.2 ms, wall of 22 mm; Section 6.1, Supplement S11).

Usage (from the code folder):   python tube_loss.py <results dir> run [n_processes] [n_guideways, for a trial]          about 1 h with 20 processes
                                python tube_loss.py <results dir> report          (seconds; writes tube_loss_<TAG>.npz and .txt)
Needs the samples of tube_lines.py (kind tail).  A run can be interrupted and resumed.

The wall has the modulus E (1 + i eta sign(w)), eta = 0.002 for steel (Huber 2024, Table 3.1); the columns keep their viscous damping.  The
guideway samples of the two double loops and the vehicles of tube_lines.py are used again: the factor of the damping multiplies eta as well as
zeta.  512 vehicles per guideway sample (the first half of those of tube_lines.py) and 8192 on the nominal guideway, drawn by importance sampling (conditional_tail.py), so that the
pooled beta = 3 frontier, the frontiers met for 95 % of the guideways and the share of the guideway level follow from the same samples.  The
same evaluation of the stored samples with viscous damping checks it against analyse_tube_shell.py and tube_lines.py.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from scipy.stats import norm  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import tube_lines as tl  # noqa: E402

H, ETA, N_T = 22, 0.002, 512
FINER = 0.0166 / ETA                                                    # refinement of the frequency grid, as in check_tube_damping.py


def one(a):
    """Upper end of the stable interval for the vehicles U on one guideway; the table of a guideway is reused for all of its vehicles."""
    path, fac, U, fine = a
    if os.path.exists(path):
        return 0.0
    import conditional_tail as ct
    import reliability as rl
    import tube_shell as ts
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell%d" % H
    import run_tube as rt
    t0 = time.time()
    p = tl.shell(H, fac)
    p = replace(p, eta=ETA * p.zeta / ts.ZETA)
    rows, anchor, dyn, tau, _ = rt.setting(tl.CF, ts.tube(h=1e-3 * H).M)
    K, bad = np.full((len(U), len(rows)), np.nan), 0
    if ts.reserve(p) > 1.0:
        V, c = rt.SPEED * fac[4], FINER * fine
        tab = ts.build(p, V, frac=tm.fractions(V, p.L, (tm.CONFIGS[1],))[0], N=rt.N_SHELL[tl.CF], sym=True, dens=40.0 * c, per=int(35 * c * min(max(ts.ZETA / p.zeta, 1.0), 2.0)))
        t1 = time.time()
        for i, u in enumerate(U):
            try:
                _, K[i], _, n0 = ct.evaluate(rl.vehicle_params(u, p0=p), tab, rows, anchor, full=True, tau=tau, dyn=dyn)
                bad += int((n0 != 1).sum())
            except FloatingPointError:                                  # steady air gap not positive
                pass
    else:
        t1 = time.time()
    with open(path[:-4] + ".part.npz", "wb") as fh:                          # on the disk before it gets its name
        np.savez(fh, factors=fac, U=U, K=K, bad=bad, rows=rows, seconds=(t1 - t0, time.time() - t1))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(path[:-4] + ".part.npz", path)
    return time.time() - t0


def run(tmp, nproc=20, n=0):
    import analyse_tube_shell as at
    import conditional_tail as ct
    import results
    from run_lowgain import low_priority
    results.check_model()
    d = tl.folder(tmp, "loss", H) + ("_trial" if n else "")
    os.makedirs(d, exist_ok=True)
    fac, U = at.load(tmp, H)[2], ct.points(tl.N_NOM, 720)
    jobs = [(os.path.join(d, "g_%04d.npz" % i), f, ct.points(tl.N_T, 60000 + i)[:64 if n else N_T], 1.0) for i, f in enumerate(fac[:n or None])]
    if n:                                                               # grid of half the spacing
        jobs += [(os.path.join(d, "f_%04d.npz" % i), f, U_, 2.0) for i, (_, f, U_, _) in enumerate(jobs[:n])]
    else:
        m = 1024
        jobs = [(os.path.join(d, "nominal_%03d.npz" % i), np.ones(5), U[i * m:(i + 1) * m], 1.0) for i in range(len(U) // m)] + jobs
    t0, work = time.time(), 0.0
    with Pool(nproc, initializer=low_priority) as pool:
        jobs = [a for a in jobs if not os.path.exists(a[0])]
        for k, s in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            work += s
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print("loss factor, %d mm: %d of %d, %.0f s elapsed, %.0f core-s" % (H, k + 1, len(jobs), time.time() - t0, work), flush=True)


def pooled(D, w, p):
    """Quantile at p of Kp* over guideways and vehicles, share of the guideway level in the variance of ln Kp* (capped as in analyse_tube_shell.py)."""
    import conditional_tail as ct
    K = np.array([np.where(np.isnan(d["K"]), 0.0, d["K"]) for d in D])                                          # (guideway, vehicle, row)
    v = np.array([np.exp(ct.ln_weight(d["U"])) / len(d["U"]) for d in D])
    W = (w / w.sum())[:, None] * v
    q = np.empty((len(p), K.shape[2]))
    for j in range(K.shape[2]):
        o = np.argsort(K[:, :, j], axis=None)
        q[:, j] = K[:, :, j].ravel()[o][np.searchsorted(np.cumsum(W.ravel()[o]), p)]
    return q, K, v


def share(K, v, w, nom, fac):
    """Share of the guideway level in the variance of ln Kp* and, of it, first-order shares of the guideway variables (cubic polynomials)."""
    s, first = np.empty(len(nom)), np.empty((fac.shape[1], len(nom)))
    for j, k in enumerate(nom):
        ok = (K[:, :, j] > 0).all(axis=1)
        z = np.log(np.minimum(K[ok, :, j], 10 * k))
        u = v[ok] / v[ok].sum(axis=1, keepdims=True)
        mu = (u * z).sum(axis=1)
        s2, g = (u * (z - mu[:, None]) ** 2).sum(axis=1), w[ok] / w[ok].sum()
        b = (g * (mu - g @ mu) ** 2).sum()
        s[j] = b / (b + g @ s2)
        r = (mu - g @ mu) * np.sqrt(g)
        for i in range(fac.shape[1]):
            X = np.vander((fac[ok, i] - 1) / fac[:, i].std(), 4) * np.sqrt(g)[:, None]
            first[i, j] = 1 - ((r - X @ np.linalg.lstsq(X, r, rcond=None)[0]) ** 2).sum() / (r ** 2).sum()
    return s, first


def report(tmp, n_boot=200):
    import analyse_tube_shell as at
    import conditional_tail as ct
    import results
    old, lines = np.load(results.path(tmp, "tube_shell")), np.load(results.path(tmp, "tube_lines"))
    nomv = old["nom_%d_%d" % (H, tl.CF)]
    which, fac, w = at.load(tmp, H)[1:]
    med = lambda x: "%.1f-%.1f (median %.1f)" % (np.min(x), np.max(x), np.median(x))
    row = lambda x, f="%.1f": " ".join(f % y for y in x)
    B, L, save, P3 = list(ct.BETAS), [], {"betas": ct.BETAS}, norm.cdf(-3.0)
    for name, kind in (("viscous damping", "tail"), ("loss factor %.4g" % ETA, "loss")):
        d = tl.folder(tmp, kind, H)
        F, _ = tl.read(d, "nominal_*.npz")
        U, K = (np.concatenate([f[q] for f in F]) for q in ("U", "K"))
        D, idx = tl.read(d)
        assert np.array_equal(idx, np.arange(len(fac))) and np.allclose([x["factors"] for x in D], fac)
        if kind == "tail":
            nom, rows = nomv, D[0]["rows"]
        else:
            nom = nominal_boundary()
        q, Kg, v = pooled(D, w, np.array([P3]))
        sh, first = share(Kg, v, w, nom, fac)
        rng, boot = np.random.default_rng(12), []
        for _ in range(n_boot):
            i = np.concatenate([rng.choice(np.where(which == k)[0], (which == k).sum()) for k in (0, 1)])
            boot.append(pooled([D[k] for k in i], w[i], np.array([P3]))[0][0])
        Q = np.array([ct.quantiles(x["U"], x["K"]) for x in D])
        c = np.array([[ct.wq(Q[:, b, j], w, 0.05) for j in range(len(rows))] for b in range(len(B))])
        m = lambda x: 100 * (1 - x / nom)
        veh, bm = m(ct.quantiles(U, K)), m(np.array(boot))
        t = np.quantile(np.median(bm, axis=1), [0.05, 0.95])
        L += ["wall %d mm, suspension and lag 0.2 ms, %s: %d guideway samples with %d vehicles, %d on the nominal guideway; row reference other than 1: %d" % (H, name, len(D), len(D[0]["U"]), len(U), sum(int(x["bad"]) for x in D + F)),
              "   Kd (1e4 V s/m):            %s" % row(rows / 1e4, "%6.2g"),
              "   nominal boundary (1e5):    %s | against viscous damping (%%) %s, median %.0f" % (row(nom / 1e5, "%6.3g"), row(100 * (nom / nomv - 1), "%.0f"), np.median(100 * (nom / nomv - 1))),
              "   pooled beta = 3 frontier:  %s | against viscous damping (%%) %s" % (row(q[0] / 1e5, "%6.3g"), row(100 * (q[0] / (nomv * (1 - old["m_all_%d_%d" % (H, tl.CF)] / 100)) - 1), "%.0f")),
              "   margins beta = 3: vehicle level %s; all variables %s, 90 %% interval of the median %.1f-%.1f, per row %s (%s); frontier against the viscous nominal boundary %s"
              % (med(veh[B.index(3.0)]), med(m(q[0])), *t, row(m(q[0])), " ".join("%.0f-%.0f" % x for x in zip(*np.quantile(bm, [0.05, 0.95], axis=0))), med(100 * (1 - q[0] / nomv))),
              "   share of the guideway level: %.0f-%.0f %% (median %.0f), above one half on %d of %d rows; per row %s" % (100 * sh.min(), 100 * sh.max(), 100 * np.median(sh), (sh > 0.5).sum(), len(sh), row(100 * sh, "%.0f")),
              "   first-order shares of the guideway variables in it (%%): %s" % "; ".join("%s %s" % (n, row(100 * f, "%.0f")) for n, f in zip(at.GW, first))]
        for b in (2.0, 3.0, 5.6):
            L.append("   beta %.1f, met for 95 %% of the guideways: margin %s, per row %s; vehicle level %s" % (b, med(m(c[B.index(b)])), row(m(c[B.index(b)])), med(veh[B.index(b)])))
        if kind == "tail":
            L.append("   check: pooled margins of the double loops %s, share %s; tube_lines.py, 95 %% of the guideways at beta 5.6 %s"
                     % (row(old["m_all_%d_%d" % (H, tl.CF)]), row(100 * old["share_%d_%d" % (H, tl.CF)], "%.0f"), row(lines["c95_%d" % H][B.index(5.6)])))
        else:                                                           # table of Supplement S11
            g3 = lambda x: "%.3f" % x if x < 0.9995 else "%.2f" % x if x < 9.995 else "%.1f" % x
            sym = dict(zip(at.GW, (r"$k_{\mathrm s}$", "$E$", r"$\rho$", r"$\zeta$", "$V$")))
            L.append("   rows of the table: Kd, nominal boundary, vehicle level beta = 3 and 5.6, 95 % of the guideways beta = 3 and 5.6, pooled beta = 3, share, leading property")
            L += ["   $%.1f$ & $%s$ & $%.1f$ & $%.1f$ & $%.1f$ & $%.1f$ & $%.1f$ & $%.0f$ & %s\\\\"
                  % (rows[j] / 1e4, g3(nom[j] / 1e5), veh[B.index(3.0), j], veh[B.index(5.6), j], m(c)[B.index(3.0), j], m(c)[B.index(5.6), j], m(q[0])[j], 100 * sh[j], sym[at.GW[int(first[:, j].argmax())]]) for j in range(len(rows))]
        save.update({k + "_" + kind: x for k, x in dict(nom=nom, pooled=q[0], m_all=m(q[0]), share=sh, first=first, veh=veh, c95=m(c), boot=bm).items()}, rows=rows)
    path = results.path(tmp, "tube_loss")
    np.savez(path, **save)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


def nominal_boundary():
    """Nominal boundary with the loss factor on the grid of this script."""
    import tube_shell as ts
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell%d" % H
    import run_tube as rt
    p = replace(ts.tube(h=1e-3 * H), eta=ETA)
    tab = ts.build(p, rt.SPEED, frac=tm.fractions(rt.SPEED, p.L, (tm.CONFIGS[1],))[0], N=6, sym=True, dens=40.0 * FINER, per=int(35 * FINER))
    return tm.windows(p, tab, *rt.setting(tl.CF, p.M))[1]


if __name__ == "__main__":
    a = sys.argv
    if len(a) < 3:
        raise SystemExit(__doc__)
    if a[2] == "report":
        report(a[1])
    else:
        run(a[1], int(a[3]) if len(a) > 3 else 20, int(a[4]) if len(a) > 4 else 0)
