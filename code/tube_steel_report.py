"""Evaluation of tube_steel.py: frontier for a year of operation, commissioning test and feedback of the current for the steel tube with a loss factor.

Usage (from the code folder):   python tube_steel.py <results dir> report [n_processes]      -> tube_steel_<TAG>.npz and .txt (a few minutes)
"""
import os
import sys

import numpy as np
from multiprocessing import Pool
from scipy.stats import norm, qmc

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import tube_lines as tl  # noqa: E402
import tube_steel as st  # noqa: E402

P3 = norm.cdf(-3.0)
med = lambda x: "%.1f-%.1f (median %.1f)" % (np.min(x), np.max(x), np.median(x))
row = lambda x, f="%.1f": " ".join(f % y for y in x)


def record(f):
    """ln of the three records of the commissioning test for the tube with the loss factor; nan for a collapsed tube."""
    import tube_shell as ts
    import tube_test as tt
    p = st.steel(f)
    return tt.observables(p) if ts.reserve(p) > 1.001 else np.full(3, np.nan)


def loss_samples(tmp, kind="loss"):
    """Samples of tube_loss.py: boundaries (guideway, vehicle, row), weights of the vehicles; double loop, factors and weights of the guideways."""
    import analyse_tube_shell as at
    import conditional_tail as ct
    D, idx = tl.read(tl.folder(tmp, kind, st.H))
    which, fac, w = at.load(tmp, st.H)[1:]
    assert np.array_equal(idx, np.arange(len(fac))) and np.allclose([x["factors"] for x in D], fac)
    K = np.array([np.where(np.isnan(d["K"]), 0.0, d["K"]) for d in D])
    return K, np.array([np.exp(ct.ln_weight(d["U"])) / len(d["U"]) for d in D]), which, fac, w / w.sum(), D[0]["rows"]


# ---------------------------------------------------------------- a year of operation of one line

def line_year(K, v, w, k):
    """Probability that a random line has an unstable run in RUNS_YEAR runs for the gains k (gain, row)."""
    out = np.empty(k.shape)
    for j in range(k.shape[1]):
        P = np.empty((len(K), len(k)))
        for i in range(len(K)):
            o = np.argsort(K[i, :, j])
            c = np.append(0.0, np.cumsum(v[i][o]))
            P[i] = np.minimum(c[np.searchsorted(K[i, o, j], k[:, j])], 1.0)
        out[:, j] = w @ -np.expm1(st.RUNS_YEAR * np.log1p(-np.minimum(P, 1 - 1e-15)))
    return out


def year_part(a):
    """Line-year frontiers (target, row) of one damping law, and the probability on given gains (gain, row)."""
    tmp, kind, nom, on, n_boot = a
    K, v, which, _, w, _ = loss_samples(tmp, kind)
    q = np.geomspace(0.04, 1.0, 1500)
    k = q[:, None] * nom

    def front(p):
        return np.array([[k[np.argmax(np.append(p[:, j] > y, True)[:-1]) - 1 if (p[:, j] > y).any() else -1, j] for j in range(len(nom))] for y in st.YEAR])

    p = line_year(K, v, w, k)
    # bootstrap over the guideways with the same conditional probabilities
    c = [line_year(K[i:i + 1], v[i:i + 1], np.ones(1), k) for i in range(len(K))]
    rng, b = np.random.default_rng(12), []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(np.where(which == m)[0], (which == m).sum()) for m in (0, 1)])
        b.append(front(np.tensordot(w[i] / w[i].sum(), np.array([c[x] for x in i]), 1)))
    return front(p), np.array(b), line_year(K, v, w, on)


def year(tmp, pool, L, save, n_boot=100):
    import results
    with np.load(results.path(tmp, "tube_loss")) as d, np.load(results.path(tmp, "tube_lines")) as t:
        B = list(d["betas"])
        A = []
        for kind in ("loss", "tail"):
            nom = d["nom_" + kind]
            c = nom * (1 - d["c95_" + kind] / 100)
            A.append((tmp, kind, nom, np.array([d["pooled_" + kind], c[B.index(3.0)], c[B.index(5.6)]]), n_boot))
    for a, (f, b, on) in zip(A, pool.imap(year_part, A)):
        m = 100 * (1 - f / a[2])
        t = np.quantile(np.median(100 * (1 - b / a[2]), axis=2), [0.05, 0.95], axis=0)
        L.append("line-year (%.0g runs), %s" % (st.RUNS_YEAR, "loss factor" if a[1] == "loss" else "viscous damping"))
        for i, y in enumerate(st.YEAR):
            L.append("   an unstable run on a random line with probability %g: margin %s, 90 %% interval of the median %.1f-%.1f, per row %s" % (y, med(m[i]), t[0][i], t[1][i], row(m[i])))
        for n, x in zip(("pooled beta = 3 frontier", "beta = 3, 95 % of the lines", "beta = 5.6, 95 % of the lines"), on):
            L.append("   probability on the %-30s %s %%, per row %s" % (n + ":", med(100 * x), row(100 * x)))
        save.update({"year_" + a[1]: f, "year_margin_" + a[1]: m, "year_on_" + a[1]: on})


# ---------------------------------------------------------------- commissioning test

class Mixture(tl.Mixture):
    """As in tube_lines.py, for the samples with the loss factor."""

    def __init__(self, tmp, pool, n=0):
        import analyse_lowgain as al
        import pooled_tail_mis as pm
        D, _ = tl.read(tl.folder(tmp, "steel_pool", st.H))
        D = D[:n or None]
        K, v, which, fac, _, self.rows = loss_samples(tmp)
        self.np_, self.fac = len(D), np.vstack([[d["factors"] for d in D], fac])
        self.w = pm.weights(self.fac, [al.RUNS[0], al.RUNS[1], ("pool", tl.OVER)], np.concatenate([np.full(len(D), 2), which]))
        U = np.array([d["U"] for d in D])
        self.wv = np.exp(-0.5 * (U ** 2).sum(axis=2) * (1 - 1 / tl.SIGMA ** 2)) * tl.SIGMA ** 4 / U.shape[1]
        self.K = np.array([d["K"] for d in D])
        x = np.concatenate([self.K.reshape(-1, self.K.shape[2]), K.reshape(-1, K.shape[2])])
        self.x = np.where(np.isnan(x), 0.0, x)
        self.g = np.concatenate([np.repeat(np.arange(len(D)), U.shape[1]), np.repeat(len(D) + np.arange(len(K)), K.shape[1])])
        self.v = np.concatenate([self.wv.ravel(), v.ravel()])
        self.order = np.argsort(self.x, axis=0)
        self.obs = np.array(pool.map(record, list(self.fac), chunksize=20))
        self.bad = sum(int(d["bad"]) for d in D)


def update(tmp, pool, L, save):
    import results
    from reliability import GUIDEWAY
    with np.load(results.path(tmp, "tube_loss")) as d:
        nom, old = d["nom_loss"], d["m_all_loss"]
    X = Mixture(tmp, pool)
    prior = X.frontier(X.w[None])[0]
    pf = 100 * (1 - prior / nom)
    L.append("commissioning test, loss factor: %d guideway samples of the pool with %d vehicles, %d of tube_loss.py; row reference other than 1: %d; nominal records %s"
             % (X.np_, tl.N_V, len(X.fac) - X.np_, X.bad, row(np.exp(record(np.ones(5))) * np.array([7650 * 9.81e3, 1 / (2 * np.pi), 1.0]), "%.4g")))
    L.append("   without measurement: margin %s, per row %s; tube_loss.py alone %s, per row %s" % (med(pf), row(pf), med(old), row(old)))
    u = norm.ppf(qmc.LatinHypercube(d=5, seed=11).random(tl.N_LINE))
    ft = np.column_stack([rv.x_factor(u[:, i]) for i, rv in enumerate(GUIDEWAY)])
    ot, eps = np.array(pool.map(record, list(ft), chunksize=5)), norm.ppf(qmc.LatinHypercube(d=3, seed=12).random(tl.N_LINE))
    ok = np.isfinite(ot).all(axis=1)
    names = [s for s in tl.SC if s != "none"]
    err = {s: tl.ERR * np.array(tl.SC[s], float) for s in tl.SC}
    rec = {s: ot[ok] + eps[ok] * np.where(np.isfinite(err[s]), err[s], 0.0) for s in tl.SC}
    p = X.w[:X.np_] * np.isfinite(X.obs[:X.np_]).all(axis=1)
    cal, lines = ("dfx", "dfx*0.5", "dfx*2"), np.where(p > 0)[0]
    blocks = np.array_split(lines, max(1, len(lines) // 200))
    c_ = pool.map_async(tl.calibration_task, [(X, b, err[s], n) for s in cal for n, b in enumerate(blocks)], chunksize=1)
    res = dict(zip(names, pool.map(tl.update_task, [(X, rec[s], err[s]) for s in names], chunksize=1)))
    res["none"] = np.tile(prior, (ok.sum(), 1)), np.full(ok.sum(), X.w.sum() ** 2 / (X.w ** 2).sum())
    for s in tl.SC:
        F, ess = res[s]
        m = 100 * (1 - np.median(F, axis=0) / nom)
        L.append("   %-8s median line: margin %s, per row %s; expected gain %s %%, per row %s; share of lines below the frontier without measurement %s %%, all rows %.0f %%; effective guideways 5 %% %.0f, median %.0f"
                 % (s, med(m), row(m), med(100 * (F.mean(axis=0) / prior - 1)), row(100 * (F.mean(axis=0) / prior - 1), "%.0f"), med(100 * (F < prior).mean(axis=0)), 100 * (F < prior).mean(), np.quantile(ess, 0.05), np.median(ess)))
        save["F_" + s] = F
    c_ = c_.get()
    for n, s in enumerate(cal):
        T, v = np.concatenate(c_[n * len(blocks):(n + 1) * len(blocks)]), p[lines] / p[lines].sum()
        m = v @ T
        L.append("   calibration %-8s mean true Pf on the updated frontier over %d lines (1e-3), per row: %s; mean of the rows %.2f +- %.2f (target 1.35)"
                 % (s, len(lines), row(1e3 * m, "%.2f"), 1e3 * m.mean(), 1e3 * np.sqrt((v ** 2 * (T.mean(axis=1) - m.mean()) ** 2).sum())))
    save.update(prior=prior, prior_margin=pf, test_margin=100 * (1 - np.median(res["dfx"][0], axis=0) / nom), rows=X.rows, nom=nom)


# ---------------------------------------------------------------- feedback of the current

def kc_nominal(kc):
    import conditional_tail as ct
    import reliability as rl
    import tube_quad as tq
    import tube_shell as ts
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell%d" % st.H
    import run_tube as rt
    p = st.steel()
    rows, anchor, dyn, tau, _ = rt.setting(tl.CF, ts.tube(h=1e-3 * st.H).M)
    tab = tq.build(p, rt.SPEED, tm.fractions(rt.SPEED, p.L, (tm.CONFIGS[1],))[0], N=rt.N_SHELL[tl.CF], tol=2e-4)
    return ct.evaluate(rl.vehicle_params(np.zeros(4), p0=p), tab, rows, anchor, full=True, tau=tau, dyn=dyn, kc=kc)[1], (p.R + kc) * np.sqrt(p.M * 9.81 / p.C)


def feedback(tmp, pool, L, save, n_boot=200):
    import analyse_tube_shell as at
    import conditional_tail as ct
    import results
    from reliability import vehicle_params
    from tube_loss import share
    D, idx = tl.read(tl.folder(tmp, "steel_feedback", st.H))
    F, _ = tl.read(tl.folder(tmp, "steel_feedback", st.H), "nominal_*.npz")
    which, fac, w = at.load(tmp, st.H)[1:]
    assert np.array_equal(idx, np.arange(len(fac)))
    w = w / w.sum()
    with np.load(results.path(tmp, "tube_loss")) as d:
        n0, m0, v0, s0 = d["nom_loss"], d["m_all_loss"], d["veh_loss"][list(d["betas"]).index(3.0)], d["share_loss"]
    L.append("feedback of the current Kc (ohm), loss factor: %d guideway samples with %d vehicles, %d on the nominal guideway; row reference other than 1: %d"
             % (len(D), len(D[0]["U_50"]), sum(len(f["U_50"]) for f in F), sum(int(d["bad"]) for d in D + F)))
    L.append("   Kc 0 (tube_loss.py): nominal %s; vehicle level %s; pooled %s; share %s" % (row(n0 / 1e5, "%.3g"), med(v0), med(m0), row(100 * s0, "%.0f")))
    nominal = pool.map(kc_nominal, st.KC, chunksize=1)
    for kc, (nom, div) in zip(st.KC, nominal):
        c = "%g" % kc
        U, K = (np.concatenate([f[q + "_" + c] for f in F]) for q in ("U", "K"))
        veh = 100 * (1 - ct.quantiles(U, K)[list(ct.BETAS).index(3.0)] / nom)
        Kg = np.array([np.where(np.isnan(d["K_" + c]), 0.0, d["K_" + c]) for d in D])
        v = np.array([np.exp(ct.ln_weight(d["U_" + c])) / len(d["U_" + c]) for d in D])

        def pooled(i, w):
            W, q = (w[:, None] * v[i]).ravel(), np.empty(len(nom))
            for j in range(len(nom)):
                x = Kg[i, :, j].ravel()
                o = np.argsort(x)
                cs = np.cumsum(W[o])
                q[j] = x[o][np.searchsorted(cs, P3 * cs[-1])]
            return q

        q = pooled(np.arange(len(D)), w)
        rng, boot = np.random.default_rng(12), []
        for _ in range(n_boot):
            i = np.concatenate([rng.choice(np.where(which == k)[0], (which == k).sum()) for k in (0, 1)])
            boot.append(np.median(100 * (1 - pooled(i, w[i]) / nom)))
        m, sh = 100 * (1 - q / nom), share(Kg, v, w, nom, fac)[0]
        u = norm.ppf(qmc.Sobol(4, seed=5).random_base2(14))
        lo = np.quantile([(p.R + kc) * np.sqrt(p.M * 9.81 / p.C) for p in (vehicle_params(x) for x in u)], 1 - P3)
        L += ["   Kc %s: nominal upper end (1e5) %s, divergence boundary %.3g; lower beta = 3 frontier %.0f %% above it" % (c, row(nom / 1e5, "%.3g"), div / 1e5, 100 * (lo / div - 1)),
              "      beta = 3 margins: vehicle level %s, per row %s; pooled %s, 90 %% interval of the median %.1f-%.1f, per row %s" % (med(veh), row(veh), med(m), *np.quantile(boot, [0.05, 0.95]), row(m)),
              "      pooled frontier (1e5) %s; above the lower beta = 3 frontier on %d of %d rows; share of the guideway level %s, above one half on %d rows (median %.0f)"
              % (row(q / 1e5, "%.3g"), (q > lo).sum(), len(q), row(100 * sh, "%.0f"), (sh > 0.5).sum(), 100 * np.median(sh))]
        save.update({"kc%s_%s" % (c, k): x for k, x in dict(nom=nom, div=div, veh=veh, m_all=m, share=sh, low=lo).items()})


# ---------------------------------------------------------------- damping law not known

def laws(tmp, pool, L, save):
    """Pooled beta = 3 frontier if the loss factor and the viscous damping are equally likely, and the commissioning test of a line with the loss factor
    that is evaluated with the viscous model."""
    import results
    Ks, vs, which, fac, w, rows = loss_samples(tmp, "loss")
    Kv, vv, _, fv, wv, _ = loss_samples(tmp, "tail")
    with np.load(results.path(tmp, "tube_loss")) as d:
        ns, nv, fs, fvis = d["nom_loss"], d["nom_tail"], d["pooled_loss"], d["pooled_tail"]

    def front(parts):
        x, y = np.concatenate([a[0].reshape(-1, len(rows)) for a in parts]), np.concatenate([(a[1][:, None] * a[2]).ravel() for a in parts])
        q = np.empty(len(rows))
        for j in range(len(rows)):
            o = np.argsort(x[:, j])
            c = np.cumsum(y[o])
            q[j] = x[o, j][np.searchsorted(c, P3 * c[-1])]
        return q

    q = front([(Ks, w, vs), (Kv, wv, vv)])
    one = front([(Ks, w, vs)])
    L.append("damping law not known, loss factor and viscous damping equally likely: pooled beta = 3 frontier over that of the loss factor alone, per row %s; margin to the nominal boundary with the loss factor %s, per row %s; check, loss factor alone against tube_loss.py %.4f-%.4f"
             % (row(q / one, "%.3f"), med(100 * (1 - q / ns)), row(100 * (1 - q / ns)), (one / fs).min(), (one / fs).max()))
    on = lambda k: np.array([(w[:, None] * vs * (Ks[:, :, j] < k[j])).sum() for j in range(len(rows))])
    L.append("   pooled failure probability with the loss factor on the pooled beta = 3 frontier of the viscous damping, per row %s" % row(on(fvis), "%.1e"))
    X = tl.Mixture(tmp, st.H, pool)
    ob = np.array(pool.map(record, list(fac), chunksize=20))
    ok = np.isfinite(ob).all(axis=1)
    eps = norm.ppf(qmc.LatinHypercube(d=3, seed=12).random(ok.sum()))
    F = X.frontier(X.posterior(ob[ok] + eps * tl.ERR, tl.ERR))
    P = np.array([(vs[ok][:, :, None] * (Ks[ok] < F[:, None, :])).sum(axis=1)])[0]
    m = w[ok] / w[ok].sum() @ P
    L.append("   test of %d lines with the loss factor, evaluated with the viscous model: mean true failure probability on the updated beta = 3 frontier, per row %s (target 1.35e-3); beta %s" % (ok.sum(), row(m, "%.1e"), row(-norm.ppf(m), "%.2f")))
    save.update(laws_frontier=q, laws_ratio=q / one, laws_test_pf=m)


def report(tmp, nproc=12):
    import results
    L, save = [], {}
    with Pool(nproc) as pool:
        for part in (year, laws, feedback, update):
            part(tmp, pool, L, save)
            print("\n".join(L), flush=True)
            L.append("")
    path = results.path(tmp, "tube_steel")
    np.savez(path, **save)
    with open(path[:-4] + ".txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(x for x in L if x) + "\n")
