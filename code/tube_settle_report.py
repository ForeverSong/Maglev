"""Check, run and evaluation of tube_settle.py."""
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
import tube_settle as ss  # noqa: E402
import tube_steel as st  # noqa: E402

V0 = 1000 / 3.6
f = lambda x, q="%.3f": " ".join(q % y for y in np.ravel(x))


def nominal_boundary(tmp, kc):
    """Rows and nominal boundary of the stability."""
    import results
    if kc == 0:
        with np.load(os.path.join(tmp, "tube_dense_nominal.npz")) as d:
            return d["rows"], d["nom"]
    with np.load(results.path(tmp, "tube_steel")) as d:
        return d["rows"], d["kc%g_nom" % kc]


def check_part(a):
    """Upper and lower ends of the range on the nominal tube for one setting."""
    tmp, kc, name, S, t_end, spans, start, up, fine = a
    t0 = time.time()
    p, (dyn, tau), (rows, nom) = st.steel(), te.suspension(), nominal_boundary(tmp, kc)
    K = ss.prepare(p, V0, S=S, t_end=t_end, spans=spans)
    veh = np.array([[p.M], [p.C], [p.R], [p.gap]])
    x, small = ss.search(K, V0, p.L, veh, nom[None], rows, dyn, tau, kc, up=up, fine=fine, t_end=t_end, start=start)
    return kc, name, x[:, :, 0], small[:, 0], time.time() - t0


TIMES, LONG = np.array([0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.4, 3.0, 4.0, 5.0, 6.0, 6.8]), 6.91     # s


def history(a):
    """Largest deviation over the offset after the times TIMES at the gains kp of one row, nominal tube, runs over 120 spans."""
    tmp, kd, kp = a
    p, (dyn, tau), n = st.steel(), te.suspension(), len(kp)
    K = ss.prepare(p, V0, t_end=LONG, spans=96)
    veh = np.repeat(np.array([[p.M], [p.C], [p.R], [p.gap]]), n, axis=1)
    return ss.remaining(K, V0, p.L, veh, np.asarray(kp, float), np.full(n, kd), dyn, tau, t_req=TIMES, t_end=LONG)


def against(kc):
    """Linearised model of tube_settle.py against the nonlinear model of tube_event.py with an offset of 0.1 micrometre: 40 gains on three rows, nominal tube."""
    p, (dyn, tau), spans = st.steel(), te.suspension(), 52
    K, div = ss.prepare(p, V0, t_end=spans * p.L / V0), (p.R + kc) * np.sqrt(p.M * 9.81 / p.C)
    kd = np.repeat([0.4e4, 1.4e4, 3e4], 40)
    kp = np.tile(div * np.geomspace(1.05, 60 if kc == 0 else 8, 40), 3)
    n = len(kp)
    veh = np.repeat(np.array([[p.M], [p.C], [p.R], [p.gap]]), n, axis=1)
    e = te.simulate(K, V0, p.L, veh, kp, kd, np.full(n, 1e12), np.full(n, 1e-7), dyn, tau, distance=spans * p.L, trace=True, follow=True, kc=kc)[3] / 1e-7
    q = ss.remaining(K, V0, p.L, veh, kp, kd, dyn, tau, kc, t_req=np.array([18, 35]) * p.L / V0 + 1e-6 * p.L / V0 / 64, t_end=spans * p.L / V0)
    out = []
    for a, b in ((18, q[0]), (35, q[1])):
        x = np.nanmax(e[a:], axis=0)
        ok = np.isfinite(e[-1]) & (x < 1) & (x > 1e-6)
        d = np.abs(b / x - 1)[ok]
        out.append("   Kc %g ohm, largest deviation from %.2f s on: %d cases, largest relative difference %.1e, median %.1e" % (kc, a * p.L / V0, ok.sum(), d.max(), np.median(d)))
    return out


def check(tmp, nproc=8):
    from run_lowgain import low_priority
    dense = np.geomspace(0.05, 0.999, 120)
    sets = [("base", 64, ss.T_END, 64, 0, ss.UP, ss.FINE), ("96 steps per span", 96, ss.T_END, 64, 0, ss.UP, ss.FINE), ("window to 3 s", 64, 3.0, 64, 0, ss.UP, ss.FINE),
            ("window to 5 s", 64, 5.0, 96, 0, ss.UP, ss.FINE), ("ring of 96 spans", 64, ss.T_END, 96, 0, ss.UP, ss.FINE), ("start at mid-span", 64, ss.T_END, 64, 32, ss.UP, ss.FINE),
            ("120 gains", 64, ss.T_END, 64, 0, dense, ss.FINE)]
    J = [(tmp, kc) + s for kc in (0.0, 200.0) for s in sets]
    import results
    import tube_design as td
    with np.load(results.path(tmp, "tube_dense")) as d:
        j = int(np.argmin(abs(d["rows"] - td.KD0)))
        kp = d["nom"][j] * np.array([1 - d["pooled"][j] / 100, 1 - d["year_margins"][list(d["year_targets"]).index(1e-3)][j] / 100, 0.6])
    with Pool(nproc, initializer=low_priority) as pool:
        H = pool.apply_async(history, ((tmp, td.KD0, kp),))
        N = pool.map_async(against, (0.0, 200.0), chunksize=1)
        R = pool.map(check_part, J, chunksize=1)
        H, N = H.get(), N.get()
    L, out = ["remaining deviation below %.0f %% of the offset from the time given on, up to %.3g s; nominal tube" % (100 * ss.TOL, ss.T_END)], {}
    for kc in (0.0, 200.0):
        q = [r for r in R if r[0] == kc]
        out.update({"rows%g" % kc: nominal_boundary(tmp, kc)[0], "nom%g" % kc: nominal_boundary(tmp, kc)[1], "lim%g" % kc: q[0][2][0], "low%g" % kc: q[0][2][1]})
        rows, nom = nominal_boundary(tmp, kc)
        L.append("Kc %g ohm, rows Kd (1e4 V s/m): %s" % (kc, f(rows / 1e4, "%.3g")))
        for k, t in enumerate(ss.T_REQ):
            b = q[0][2][0, k]
            L.append("  below %.0f %% from %.3g s on: upper end over the boundary of the stability %s | lower end (1e5) %s" % (100 * ss.TOL, t, f(b / nom, "%.3f"), f(q[0][2][1, k] / 1e5, "%.2f")))
            for r in q[1:]:
                with np.errstate(divide="ignore", invalid="ignore"):
                    e, lo = r[2][0, k] / b - 1, r[2][1, k] / q[0][2][1, k] - 1
                L.append("     %-20s upper end, difference (%%): median %.2f, largest %.1f | per row %s | lower end: largest %.1f" % (r[1], 100 * np.nanmedian(np.abs(e)), 100 * np.nanmax(np.abs(e)), f(100 * e, "%.1f"), 100 * np.nanmax(np.abs(lo))))
        L.append("  seconds per setting: %s" % f([r[4] for r in q], "%.0f"))
    L.append("nominal tube, Kd %.3g: largest deviation (%% of the offset) from the time t on, up to %.1f s; t (s) %s" % (td.KD0, LONG, f(TIMES, "%.2f")))
    for k, name in enumerate(("beta = 3 frontier of the stability", "annual frontier 1e-3", "0.6 of the boundary")):
        x = H[:, k]
        L.append("   Kp %.3g (%s): %s | average rate up to 1 s %.2f 1/s, from 2.4 to 6 s %.2f 1/s" % (kp[k], name, f(100 * x, "%.2f"), -np.log(x[5]) / 1.0, np.log(x[8] / x[12]) / (TIMES[12] - TIMES[8])))
    L.append("linearised model against the nonlinear model of tube_event.py, nominal tube")
    L += [x for y in N for x in y]
    print("\n".join(L))
    np.savez(os.path.join(tmp, "tube_settle_nominal.npz"), t_req=ss.T_REQ, tol=ss.TOL, **out)
    with open(os.path.join(tmp, "check_tube_settle.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


N_BOOT, P3 = 200, norm.cdf(-3.0)
med = lambda x: "%.1f-%.1f (median %.1f)" % (np.min(x), np.max(x), np.median(x))


def tails(a):
    """Of one row, for the weights W (case, guideway): largest gain missed by the probability P3 (upper ends), smallest gain above which the lower ends are
    exceeded with P3."""
    import tube_dense_report as dr
    hi, lo, v, W = a
    return dr.pooled_boot((hi, v, W)), 1.0 / dr.pooled_boot((1.0 / lo, v, W))


def miss(a):
    """Probability per run (guideway, gain) that the requirement is missed at the gains g of one row."""
    hi, lo, v, g = a
    return ((hi[:, :, None] < g) | (lo[:, :, None] > g)).transpose(0, 2, 1) @ v[..., None]


def report(tmp, nproc=8, partial=0):
    import analyse_tube_shell as at
    import conditional_tail as ct
    import pooled_tail_mis as pm
    import results
    import tube_design as td
    import tube_lines as tl
    import tube_loss as tls
    from run_lowgain import low_priority
    t0, L, save = time.time(), [], {}
    which, fac, w = at.load(tmp, st.H)[1:]
    d = tl.folder(tmp, "settle", st.H)
    files = [x for x in sorted(glob.glob(os.path.join(d, "g_*.npz"))) if ".part" not in x]
    idx = np.array([int(os.path.basename(x)[2:6]) for x in files])
    if not partial:
        assert np.array_equal(idx, np.arange(len(fac)))
    which, fac, w = which[idx], fac[idx], w[idx] / w[idx].sum()
    D = [dict(np.load(x)) for x in files]
    N = [dict(np.load(x)) for x in sorted(glob.glob(os.path.join(d, "nominal_*.npz"))) if ".part" not in x]
    assert np.allclose([x["factors"] for x in D], fac)
    nomi, dense = np.load(os.path.join(tmp, "tube_settle_nominal.npz")), np.load(results.path(tmp, "tube_dense"))
    T = np.array([x["seconds"] for x in D])
    L.append("requirement: deviation of the gap below %.0f %% of the initial offset from t_req to %.3g s; %d guideway samples with %d vehicles, %d on the nominal guideway; seconds per guideway %s (medians)"
             % (100 * ss.TOL, ss.T_END, len(D), D[0]["hi0"].shape[1], sum(len(x["U0"]) for x in N), f(np.median(T, axis=0), "%.0f")))
    rng, C = np.random.default_rng(12), [w]
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(np.where(which == k)[0], (which == k).sum()) for k in np.unique(which)])
        C.append(np.bincount(i, minlength=len(w)) * w)
    C.append(w * np.exp(pm.logdens(fac, {"EI": 0.03, "rhoA": 0.03}) - pm.logdens(fac, {})))
    C, b3 = np.array(C), list(ct.BETAS).index(3.0)
    iv = lambda x: "%.1f-%.1f" % tuple(np.quantile(np.median(x, axis=1), [0.05, 0.95]))
    pool = Pool(nproc, initializer=low_priority)
    for c in ("0", "%g" % ss.KC):
        rows, nom = nomi["rows" + c], nomi["nom" + c]
        n = len(rows)
        v = np.array([np.exp(ct.ln_weight(x["U" + c])) / len(x["U" + c]) for x in D])
        vn = v / v.sum(axis=1, keepdims=True)
        star = np.array([x["star" + c] for x in D])
        Un = np.concatenate([x["U" + c] for x in N])
        L += ["", "feedback of the current %s ohm, %d rows, Kd (1e4 V s/m): %s" % (c, n, f(rows / 1e4, "%.3g")), "   boundary of the stability Kp* (1e5): %s" % f(nom / 1e5, "%.3g")]
        m = lambda x: 100 * (1 - x / nom)
        stab = np.array(pool.map(tails, [(star[:, :, j], np.ones_like(star[:, :, j]), v, C) for j in range(n)], chunksize=1))[:, 0]
        sv = ct.quantiles(Un, np.concatenate([x["star" + c] for x in N]))[b3]
        L.append("   stability, beta = 3, below Kp* (%%): vehicle level %s; pooled %s; interval of the median %s | %s" % (med(m(sv)), med(m(stab[:, 0])), iv(np.array([m(x) for x in stab.T[1:N_BOOT + 1]])), f(m(stab[:, 0]), "%.1f")))
        if c == "0":
            L.append("      pooled, minus the frontier of 512 vehicles (points): largest %.2f; medians %.2f and %.2f" % (np.abs(m(stab[:, 0]) - dense["pooled"]).max(), np.median(m(stab[:, 0])), np.median(dense["pooled"])))
        for k, t in enumerate(ss.T_REQ):
            hi, lo = np.array([x["hi" + c][k] for x in D], float), np.array([x["lo" + c][k] for x in D], float)
            none = hi == 0
            lo = np.where(none | np.isnan(lo), 1.0, lo)                 # already failed at every gain by hi = 0
            q = pool.map(tails, [(hi[:, :, j], lo[:, :, j], v, C) for j in range(n)], chunksize=1)
            up, dn = (np.array([x[i] for x in q]).T for i in (0, 1))     # (case, row)
            veh = ct.quantiles(Un, np.concatenate([x["hi" + c][k] for x in N]).astype(float))[b3]
            lim, low = nomi["lim" + c][k], nomi["low" + c][k]
            sh, first = tls.share(hi, v, w, lim, fac)
            g = np.stack([lim, up[0], stab[:, 0]] + ([(1 - dense["year_margins"][list(dense["year_targets"]).index(1e-3)] / 100) * nom] if c == "0" else []), axis=1)
            R = np.array([miss((hi[:, :, j], lo[:, :, j], vn, g[j])) for j in range(n)])[..., 0]                                       # (row, guideway, gain)
            P = np.tensordot(w, R, (0, 1))                               # (row, gain)
            L.append("  below %.0f %% from %.3g s on" % (100 * ss.TOL, t))
            L.append("     nominal limit over Kp*: %.3f-%.3f (median %.3f) | %s" % (*np.quantile(lim / nom, [0, 1]), np.median(lim / nom), f(lim / nom, "%.2f")))
            L.append("     nominal limit below Kp* (%%): %s" % med(m(lim)))
            L.append("     beta = 3 below Kp* (%%): vehicle level %s; pooled %s; interval of the median %s | %s" % (med(m(veh)), med(m(up[0])), iv(np.array([m(x) for x in up[1:N_BOOT + 1]])), f(m(up[0]), "%.1f")))
            a, b = 100 * (1 - veh / lim), 100 * (1 - up[0] / lim)
            L.append("     beta = 3 below the nominal limit (%%): vehicle level %s | pooled %s; interval of the median %s; larger than the vehicle level on %d of %d rows | vehicle %s | pooled %s"
                     % (med(a), med(b), iv(100 * (1 - up[1:N_BOOT + 1] / lim)), (b > a).sum(), n, f(a, "%.1f"), f(b, "%.1f")))
            L.append("     frontier over that of the stability: %.2f-%.2f (median %.2f) | %s" % (*np.quantile(up[0] / stab[:, 0], [0, 1]), np.median(up[0] / stab[:, 0]), f(up[0] / stab[:, 0], "%.2f")))
            L.append("     share of the guideway level (%%): %.0f-%.0f (median %.0f), above one half on %d of %d rows | %s" % (100 * sh.min(), 100 * sh.max(), 100 * np.median(sh), (sh > 0.5).sum(), n, f(100 * sh, "%.0f")))
            L.append("        leading variable: %s" % " ".join(at.GW[int(i)] for i in first.argmax(axis=0)))
            o = up[0] > dn[0]                                              # rows on which a gain meets beta = 3
            L.append("     rows with a gain that meets beta = 3: %d of %d; on them below the nominal limit (%%): vehicle level %s, pooled %s, interval of the median %s; share %.0f-%.0f (median %.0f), above one half on %d"
                     % (o.sum(), n, med(a[o]), med(b[o]), iv(100 * (1 - up[1:N_BOOT + 1] / lim)[:, o]), 100 * sh[o].min(), 100 * sh[o].max(), 100 * np.median(sh[o]), (sh[o] > 0.5).sum()))
            if c != "0":
                z0 = np.interp(np.log(rows), np.log(save["rows0"]), save["0_%d_up" % k])
                z = up[0] / np.where(z0 > 0, z0, np.inf)
                L.append("     frontier over that without the feedback on these rows: %.2f-%.2f (median %.2f) | %s" % (z[o].min(), z[o].max(), np.median(z[o]), f(z, "%.2f")))
            L.append("     lower end: nominal (1e5) %s | beta = 3 %s | upper over lower beta = 3 frontier %.2f-%.2f: %s" % (f(low / 1e5, "%.2f"), f(dn[0] / 1e5, "%.2f"), (up[0] / dn[0]).min(), (up[0] / dn[0]).max(), f(up[0] / dn[0], "%.1f")))
            L.append("     probability per run that the requirement is missed: at the nominal limit %.2g-%.2g (median %.2g); on its frontier %.2g-%.2g; on the pooled beta = 3 frontier of the stability %.2g-%.2g (median %.2g)%s"
                     % (*np.quantile(P[:, 0], [0, 1, .5]), *np.quantile(P[:, 1], [0, 1]), *np.quantile(P[:, 2], [0, 1, .5]), "; on the annual 1e-3 frontier of the stability %.2g-%.2g (median %.2g)" % tuple(np.quantile(P[:, 3], [0, 1, .5])) if c == "0" else ""))
            L.append("        per row, on the frontier of the stability: %s" % f(P[:, 2], "%.2g"))
            st3 = 100 * (1 - up[-1] / lim)
            L.append("     CoV of E and rho 0.03: pooled below the nominal limit %s, below Kp* %s" % (med(st3), med(m(up[-1]))))
            L.append("     vehicles for which no gain meets the requirement: %.2g of the samples; weighted %.2g" % (none.mean(), (w[:, None, None] * vn[..., None] * none).sum(axis=(0, 1)).max()))
            if c == "0":
                y = np.array([np.interp(x, dense["q"], dense["year"][:, j]) for j, x in enumerate(up[0] / nom)])
                L.append("     probability of an unstable run in a year on the frontier of the requirement: %.1g-%.1g (median %.1g), below 1e-3 on %d of %d rows | %s" % (y.min(), y.max(), np.median(y), (y < 1e-3).sum(), n, f(y, "%.1g")))
                save["%d_year" % k] = y
                ry = up[0] / g[:, 3]
                L.append("     frontier over the annual 1e-3 frontier of the stability: %.2f-%.2f (median %.2f), below it on %d of %d rows; the lower of the two below Kp* (%%): %s" % (ry.min(), ry.max(), np.median(ry), (ry < 1).sum(), n, med(m(np.minimum(up[0], g[:, 3])))))
                j0 = int(np.argmin(abs(rows - td.KD0)))
                L.append("     example Kd = %.2g: Kp* %.3g, nominal limit %.3g (%.1f %% below), vehicle level %.3g (%.1f %%), pooled %.3g (%.1f %%, interval %.1f-%.1f), lower frontier %.3g; share %.0f %%"
                         % (rows[j0], nom[j0], lim[j0], m(lim)[j0], veh[j0], m(veh)[j0], up[0][j0], m(up[0])[j0], *np.quantile(m(up[1:N_BOOT + 1])[:, j0], [0.05, 0.95]), dn[0][j0], 100 * sh[j0]))
                for q_, name in ((up[0][j0], "frontier of the requirement"), (veh[j0], "its vehicle level")):
                    r1 = np.interp(q_ / nom[j0], dense["q"], dense["run"][:, j0])
                    L.append("        %s: below the nominal limit %.1f %%; stability there: beta per run %.2f, probability of an unstable run in a year %.2g" % (name, 100 * (1 - q_ / lim[j0]), -norm.ppf(r1), np.interp(q_ / nom[j0], dense["q"], dense["year"][:, j0])))
                L.append("        probability per run that the requirement is missed: at the nominal limit %.2g, on the beta = 3 frontier of the stability %.2g, on its annual 1e-3 frontier %.2g" % tuple(P[j0, [0, 2, 3]]))
            save.update({"%s_%d_%s" % (c, k, a_): x for a_, x in dict(lim=lim, low=low, veh=veh, up=up[0], dn=dn[0], up_boot=up[1:N_BOOT + 1], share=sh, first=first, miss=P).items()})
        save.update({"rows" + c: rows, "nom" + c: nom, "stab" + c: stab[:, 0], "stabveh" + c: sv})
    pool.close()
    E = []
    for x in sorted(glob.glob(d + "_window3s" + os.sep + "g_*.npz")):      # trial samples with the window to 3 s
        y = os.path.join(d, os.path.basename(x))
        if os.path.exists(y):
            with np.load(x) as a, np.load(y) as b:
                E.append([np.where(b[h][k] > 0, a[h][k] / np.maximum(b[h][k], 1.0), 1.0).ravel() - 1 for k in range(len(ss.T_REQ)) for h in ("hi0", "hi200")])
    for k, t in enumerate(ss.T_REQ if E else []):
        e = np.abs(np.concatenate([np.concatenate(x[2 * k:2 * k + 2]) for x in E]))
        L.append("check: window to 3 s instead of %.3g s on %d guideway samples, requirement from %.3g s on: upper end differs by more than 1 %% for %.2g of the cases, median %.1e" % (ss.T_END, len(E), t, (e > 0.01).mean(), np.median(e)))
    L.append("%.0f s" % (time.time() - t0))
    print("\n".join(L))
    out = results.path(tmp, "tube_settle") if not partial else os.path.join(d, "report_partial.npz")
    np.savez(out, t_req=ss.T_REQ, tol=ss.TOL, kc=ss.KC, **save)
    with open(out[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
