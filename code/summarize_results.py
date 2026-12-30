"""All numbers of the results section, computed from the result files of the current result set.

Usage:  python summarize_results.py <results dir> [section ...]      sections: tab s61 s62 s63 s64 s64var s64dir s64tail s65 s65dir s66 s67 s67form s71 schk
Run with RESS_RESULT_TAG= (empty) and RESS_M_HALF_WIDTH=0.135 to print the same numbers for the first
result set.  Every number is printed with the quantity it stands for, so that the manuscript can be checked
line by line.  Margins are relative reductions of Kp below the deterministic boundary on the same Kd row.
"""
import sys, os
import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "legacy")]
import reliability as rl
import frontier_analysis as fa
import results
from karel_hill import KarelParameters

OUT = []


def say(key, text):
    line = "%-34s %s" % (key, text)
    OUT.append(line)
    print(line, flush=True)


def rng_(m, d=1, pct=True):
    """'a-b (median c)' of an array of margins."""
    m = np.asarray(m, float)
    m = m[np.isfinite(m)]
    if m.size == 0:
        return "n/a"
    f = 100.0 if pct else 1.0
    return "%.*f-%.*f (median %.*f)" % (d, f * m.min(), d, f * m.max(), d, f * np.median(m))


def load(tmp, base, sub=""):
    p = results.path(tmp, base, sub)
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def kdet_rows(tmp, f, tag="0p80"):
    """Deterministic boundary on the rows of a vehicle-level result file."""
    if f is not None and "k_det" in f.files:
        return f["k_det"]
    tpath = os.path.join(tmp, "gamma_table_v080.npz") if tag == "0p80" else os.path.join(tmp, "tables", "speed_%s.npz" % tag)
    k, _ = rl.boundary(dict(np.load(tpath)), KarelParameters(), f["KDF"])
    return k


def vehicle(tmp, tag):
    f = load(tmp, {"0p30": "frontier_vehicle_0p30", "0p80": "frontier_vehicle_v080", "1p25": "frontier_vehicle_1p25"}[tag])
    k = kdet_rows(tmp, f, tag)
    return f, k, f["valid"].astype(bool), list(f["betas"])


def margin(F, k):
    return 1.0 - F / k


# ------------------------------------------------------------------------------------------------
def s61(tmp):
    f, k, v, b = vehicle(tmp, "0p80")
    KDF = f["KDF"]
    say("s61 rows used", "%d of %d; not used: %s" % (v.sum(), len(KDF), [float(x) for x in KDF[~v] / 1e5]))
    for beta in (2, 3, 4):
        say("s61 vehicle beta=%d margin" % beta, rng_(margin(f["frontier"][b.index(float(beta))][v], k[v])))
    say("s61 beta=0 vs boundary", "max |1-F0/k| = %.2f %%" % (100 * np.max(np.abs(margin(f["frontier"][b.index(0.0)][v], k[v])))))
    j = int(np.argmin(abs(KDF - 3.2e5)))
    F3 = f["frontier"][b.index(3.0)][j]
    say("s61 example Kd=3.2e5", "boundary %.3g, beta3 %.3g, %.1f %% lower" % (k[j], F3, 100 * (1 - F3 / k[j])))
    fn = load(tmp, "frontier_vehicle_v080_normalM")
    if fn is not None:
        vn = v & (fn["valid"].astype(bool) if "valid" in fn.files else True)
        say("s61 normal M beta=3 margin", rng_(margin(fn["frontier"][list(fn["betas"]).index(3.0)][vn], k[vn])))
    mc = load(tmp, "mc_v080_table2")
    if mc is not None:
        pf = (mc["n_unstable"] > 0).mean(axis=0)                     # (12 Kd, 16 Kp)
        nom = nominal_grid(tmp, mc["Kp"], mc["Kd"])
        st = nom == 0
        say("s61 MC cells nominal-stable", "%d; Pf>0.01: %d; Pf>0.1: %d" % (st.sum(), (pf[st] > 0.01).sum(), (pf[st] > 0.1).sum()))
        jk, ik = int(np.argmin(abs(mc["Kd"] - 3.25e5))), int(np.argmin(abs(mc["Kp"] - 4.25e7)))
        say("s61 MC cell (4.25e7,3.25e5)", "Pf = %.3f (nominal %s)" % (pf[jk, ik], "stable" if st[jk, ik] else "unstable"))
        i = np.argsort(-np.where(st, pf, -1).ravel())[:3]
        say("s61 MC most critical stable cells", "; ".join("Kp=%.3g Kd=%.3g Pf=%.3f" % (mc["Kp"][q % 16], mc["Kd"][q // 16], pf.ravel()[q]) for q in i))


_NOM = {}


def nominal_grid(tmp, KP, KD):
    key = (tuple(KP), tuple(KD))
    if key not in _NOM:
        import prob_stability as ps
        tab = dict(np.load(os.path.join(tmp, "gamma_table_v080.npz")))
        nu, _, _ = ps.stability_map(KarelParameters(), float(tab["V"]), tab["frac"], tab["H"], tab["cp"], np.asarray(KP),
                                    np.asarray(KD), N=int(tab["N"]), cp_order=int(tab["cp_order"]),
                                    gamma_order=int(tab["gamma_order"]))
        _NOM[key] = nu
    return _NOM[key]


# ------------------------------------------------------------------------------------------------
def s62(tmp):
    mc = load(tmp, "mc_v080_table2")
    if mc is not None:
        nu, parts, KP, KD = mc["n_unstable"], mc["parts"], mc["Kp"], mc["Kd"]
        fail = nu > 0
        rows = KD >= 1.25e5
        fr = fail[:, rows]
        hopf = (parts[:, rows][..., 1] > 0) & fr
        say("s62 MC Hopf share Kd>=1.25e5", "%.1f %% of failed sample-cell pairs involve a Hopf exponent" % (100 * hopf.sum() / fr.sum()))
        j = int(np.argmin(abs(KD - 1.75e5)))
        pf = fail[:, j].mean(axis=0)
        z = KP[pf == 0]
        t2 = ((parts[:, j, :, 2] > 0) & fail[:, j]).sum(axis=0) / np.maximum(fail[:, j].sum(axis=0), 1)
        say("s62 row Kd=1.75e5", "Pf=0 for Kp<=%.3g; " % (z[z < KP[np.argmax(pf > 0)]].max() if (pf > 0).any() else np.nan)
            + "; ".join("Kp=%.3g: Pf=%.2f (2T %.0f%%)" % (KP[i], pf[i], 100 * t2[i]) for i in range(len(KP)) if KP[i] <= 2.0e7))
    d = load(tmp, "mechanism_map_v080")
    if d is None:
        return
    n, nf, nm, no = int(d["n"]), d["n_fail"], d["n_mech"], d["n_only"]
    KP, KD = d["Kp"], d["Kd"]
    pf = nf / n
    st = nominal_grid(tmp, KP, KD) == 0
    tz = (pf > 0) & (pf < 1)
    say("s62 map cells", "%d of %d in 0<Pf<1" % (tz.sum(), pf.size))
    say("s62 map nominal-stable", "%d cells; Pf>0: %d; Pf>=0.1: %d; max Pf %.2f" % (st.sum(), (pf[st] > 0).sum(), (pf[st] >= 0.1).sum(), pf[st].max()))
    say("s62 map nominal-unstable", "%d cells with P(stable)>0; max %.2f" % (((1 - pf)[~st] > 0).sum(), (1 - pf)[~st].max()))
    tot = nf[tz].sum()
    say("s62 map mechanism shares (tz)", "only Hopf %.1f %%, with 2T %.1f %%, with Omega=0 %.1f %%"
        % (100 * no[1][tz].sum() / tot, 100 * nm[2][tz].sum() / tot, 100 * nm[0][tz].sum() / tot))
    c2 = tz & (nm[2] > 0)
    J, I = np.nonzero(c2)
    say("s62 map 2T cells", "Kd %.2f-%.2f e5, Kp %.2f-%.2f e7" % (KD[J].min() / 1e5, KD[J].max() / 1e5, KP[I].min() / 1e7, KP[I].max() / 1e7) if len(J) else "none")
    c2m = tz & (nm[2] > 0.5 * nf)
    J, I = np.nonzero(c2m)
    say("s62 map 2T-dominated cells (>50 % of failures)", "%d cells; Kd %.2f-%.2f e5, Kp %.2f-%.2f e7" % (c2m.sum(), KD[J].min() / 1e5, KD[J].max() / 1e5, KP[I].min() / 1e7, KP[I].max() / 1e7) if len(J) else "none")
    c0 = tz & (nm[0] > 0)
    J, I = np.nonzero(c0)
    say("s62 map Omega=0 cells", "Kd %.2f-%.2f e5, Kp >= %.2f e7" % (KD[J].min() / 1e5, KD[J].max() / 1e5, KP[I].min() / 1e7) if len(J) else "none")
    low = (KD[:, None] < 1e5) & st
    say("s62 map lower end Kd<1e5", "nominal stable up to Kp %.3g; max Pf %.2f" % (KP[np.nonzero(low)[1]].max(), pf[low].max()))
    if "seconds" in d.files:
        say("s62 map cost", "%.0f s with %d processes" % (float(d["seconds"]), int(d["nproc"])))


# ------------------------------------------------------------------------------------------------
def s63(tmp):
    f, k, v, b = vehicle(tmp, "0p80")
    KDF, S, A3, coef = f["KDF"], f["sobol"], f["alpha3"], f["coef"]
    away = v & (KDF >= 2.1e5) & ~((KDF >= 4.1e5) & (KDF <= 5.0e5))
    say("s63 S_M Kd>=2.1e5 away from tip", "min %.3f; share of rows > 0.95: %.0f %%" % (S[0, away].min(), 100 * np.mean(S[0, away] > 0.95)))
    hi = v & (KDF >= 2.1e5)
    low = hi & (S[0] < 0.85)
    say("s63 rows Kd>=2.1e5 with S_M<0.85", "%s (S_M %.2f-%.2f)" % ([float(x) for x in KDF[low] / 1e5], S[0, low].min() if low.any() else np.nan,
                                                               S[0, low].max() if low.any() else np.nan))
    say("s63 rows Kd>=2.1e5 with S_M>0.95", "%d of %d" % ((hi & (S[0] > 0.95)).sum(), hi.sum()))
    say("s63 elasticity M (same rows)", "%+.2f to %+.2f" % (coef[1, away].min(), coef[1, away].max()))
    rise = v & (KDF >= 2.4e5 - 1) & (KDF <= 4.1e5 + 1)
    say("s63 rising branch Kd=2.4-4.1e5", "%d rows; S_M min %.3f, > 0.95 on %d; elasticity M %+.2f to %+.2f"
        % (rise.sum(), S[0, rise].min(), (S[0, rise] > 0.95).sum(), coef[1, rise].min(), coef[1, rise].max()))
    tip = v & (KDF >= 4.1e5) & (KDF <= 5.0e5)
    below = v & (KDF < 1.6e5)
    say("s63 S_C near tip / below 2T", "max %.0f %% / %.0f-%.0f %%" % (100 * S[1, tip].max(), 100 * S[1, below].min(), 100 * S[1, below].max()))
    a2 = A3[v] ** 2
    say("s63 alpha^2 of C at beta=3", ">=40 %% on %.0f %% of rows; median %.0f %%" % (100 * np.mean(a2[:, 1] >= 0.4), 100 * np.median(a2[:, 1])))
    say("s63 alpha^2 of M at beta=3", "median %.0f %%" % (100 * np.median(a2[:, 0])))
    say("s63 S_R + S_gap max", "%.2f %%" % (100 * (S[2, v] + S[3, v]).max()))
    say("s63 S_M overall", rng_(S[0, v], 2, pct=False))
    sdM = np.median(coef[1, away]) * rl.VEHICLE[0].cov_effective
    say("s63 shift per SD of M", "%.1f %% (median elasticity x CoV %.3f)" % (100 * sdM, rl.VEHICLE[0].cov_effective))


# ------------------------------------------------------------------------------------------------
def s64(tmp):
    f, k, vv, bv = vehicle(tmp, "0p80")
    d = load(tmp, "frontier_double_loop_v080")
    KDF, v, b = d["KDF"], d["valid"].astype(bool), list(d["betas"])
    assert np.allclose(KDF, f["KDF"])
    say("s64 valid rows", "%d of %d; not used: %s" % (v.sum(), len(KDF), [float(x) for x in KDF[~v] / 1e5]))
    for beta in (2, 3):
        say("s64 pooled beta=%d" % beta, rng_(margin(d["pooled"][b.index(float(beta))][v], k[v])))
    mv = margin(f["frontier"][bv.index(3.0)][v], k[v])
    mp = margin(d["pooled"][b.index(3.0)][v], k[v])
    say("s64 vehicle beta3 same rows", rng_(mv) + "; factor of medians %.2f" % (np.median(mp) / np.median(mv)))
    sh, names = d["share"], [str(x) for x in d["share_vars"]]
    gs = 1 - sh[-1]
    say("s64 guideway share", rng_(gs[v], 0))
    r2 = d["r2"]
    say("s64 R2 conditional mean", "valid rows %s; lowest two: %s" % (rng_(r2[v], 0), np.round(100 * np.sort(r2[v])[:2]).tolist()))
    for nm in ("ks", "rhoA", "EI", "V", "zeta"):
        say("s64 share %s" % nm, rng_(sh[names.index(nm)][v], 1))
    ub = v & (KDF >= 4.8e5)
    say("s64 share zeta upper branch", rng_(sh[names.index("zeta")][ub], 0) + " ; ks there " + rng_(sh[names.index("ks")][ub], 0))
    say("s64 share vehicle", rng_(sh[-1][v], 1))
    i3, i2 = b.index(3.0), b.index(2.0)
    cond = d["cond"]                                            # (g, beta, row)
    q05, q50, q95 = np.quantile(cond[:, i3, :], [0.05, 0.5, 0.95], axis=0)
    say("s64 cond beta3 spread q95-q05", rng_(((q95 - q05) / k)[v], 0))
    say("s64 median-guideway cond beta3", rng_(margin(q50[v], k[v])))
    say("s64 95%-confidence beta3", rng_(margin(q05[v], k[v])))
    c2 = np.quantile(cond[:, i2, :], 0.05, axis=0)
    say("s64 95%-confidence beta2", rng_(margin(c2[v], k[v])))
    i4 = b.index(4.0)
    c4, m4 = np.quantile(cond[:, i4, :], [0.05, 0.5], axis=0)
    say("s64 95%-confidence beta4", rng_(margin(c4[v], k[v])))
    say("s64 median-guideway cond beta4", rng_(margin(m4[v], k[v])))
    say("s64 epistemic share", rng_(d["epistemic_share"][v], 2, pct=False))
    bt = load(tmp, "double_loop_bootstrap_v080")
    if bt is not None:
        hw = bt["half_width"]
        tg = list(bt["targets"]) if "targets" in bt.files else [2.0, 3.0]
        h3 = hw[:, tg.index(3.0)]
        KB = bt["KDF"]
        say("s64 bootstrap half-width beta3", rng_(h3, 0) + "; rows < 9 %%: %d of %d" % ((h3 < 0.09).sum(), len(h3)))
        say("s64 bootstrap rows <=1.3e5", rng_(h3[KB <= 1.3e5], 0))
        big = np.argsort(-h3)[:3]
        say("s64 bootstrap largest", "; ".join("Kd=%.2fe5: %.0f %%" % (KB[i] / 1e5, 100 * h3[i]) for i in big))
        say("s64 bootstrap half-width beta2", "max %.0f %%" % (100 * hw[:, tg.index(2.0)].max()))


def s64var(tmp):
    """Comparison with the double loops with larger scatter of ks and zeta, on the common rows."""
    f, k, _, _ = vehicle(tmp, "0p80")
    base = load(tmp, "frontier_double_loop_v080")
    for sub, var in (("ks035", "ks"), ("zeta060", "zeta"), ("rhoA010", "rhoA")):
        d = load(tmp, "frontier_double_loop_v080", sub)
        if d is None:
            continue
        v = base["valid"].astype(bool) & d["valid"].astype(bool)
        b = list(d["betas"])
        txt = []
        for beta in (2, 3):
            mb = margin(base["pooled"][b.index(float(beta))][v], k[v])
            mn = margin(d["pooled"][b.index(float(beta))][v], k[v])
            txt.append("beta=%d %.1f -> %.1f %%" % (beta, 100 * np.median(mb), 100 * np.median(mn)))
        names = [str(x) for x in d["share_vars"]]
        g0, g1 = 1 - base["share"][-1][v], 1 - d["share"][-1][v]
        say("s64 %s (%d rows of own %d)" % (sub, v.sum(), d["valid"].sum()), "; ".join(txt)
            + "; guideway share %.0f -> %.0f %%; %s share %.0f %%" % (100 * np.median(g0), 100 * np.median(g1), var,
                                                                    100 * np.median(d["share"][names.index(var)][v])))
        say("s64 %s %s share base -> new" % (sub, var), "median %.0f -> %.0f %%, max %.0f -> %.0f %%" % (
            100 * np.median(base["share"][names.index(var)][v]), 100 * np.median(d["share"][names.index(var)][v]),
            100 * base["share"][names.index(var)][v].max(), 100 * d["share"][names.index(var)][v].max()))
        for beta in (2, 3):
            mb = margin(base["pooled"][b.index(float(beta))][v], k[v])
            mn = margin(d["pooled"][b.index(float(beta))][v], k[v])
            say("s64 %s beta=%d ranges" % (sub, beta), "%.1f-%.1f -> %.1f-%.1f %%; change per row %+.1f to %+.1f points (median %+.1f)" % (
                100 * mb.min(), 100 * mb.max(), 100 * mn.min(), 100 * mn.max(), 100 * (mn - mb).min(), 100 * (mn - mb).max(),
                100 * np.median(mn - mb)))
        ub = v & (base["KDF"] >= 4.8e5)
        if var == "zeta":
            txt = []
            for beta in (2, 3):
                mb = margin(base["pooled"][b.index(float(beta))][ub], k[ub])
                mn = margin(d["pooled"][b.index(float(beta))][ub], k[ub])
                txt.append("beta=%d %.1f -> %.1f %%" % (beta, 100 * np.median(mb), 100 * np.median(mn)))
            say("s64 zeta060 upper branch (%d rows)" % ub.sum(), "; ".join(txt))


def s64dir(tmp):
    d = load(tmp, "frontier_double_loop_direct_v080")
    rows, nom = d["rows"], d["nominal"]
    m = 1 - d["frontier_interp"] / nom
    lo, hi = 1 - d["ci_hi"][1] / nom, 1 - d["ci_lo"][1] / nom
    tip, band, above = rows >= 4.0e5, (rows >= 1.5e5) & (rows <= 1.8e5), (rows >= 1.9e5) & (rows <= 2.2e5)
    say("s64dir tip beta2 / beta3", rng_(m[0, tip]) + " / " + rng_(m[1, tip]))
    say("s64dir 2T band 1.5-1.8 beta3", rng_(m[1, band]))
    say("s64dir above 1.9-2.2 beta3", rng_(m[1, above]) + "; 90%% interval %.0f-%.0f %%" % (100 * np.nanmin(lo[above]), 100 * np.nanmax(hi[above])))
    say("s64dir above nominal Kp", "%.2g-%.2g" % (nom[above].min(), nom[above].max()))
    say("s64dir 2T guideways at beta3", "%s per row; mean ks factor %s" % (d["n_2t_guideways"].tolist(),
        np.round(d["factors_2t_mean"][:, 0], 2).tolist()))
    k3 = [min(int(np.searchsorted(d["Kp"], d["frontier_interp"][1, r])), len(d["Kp"]) - 1) for r in range(len(rows))]
    say("s64dir 2T share at beta3 frontier", np.round([d["share_2t"][r, k3[r]] for r in range(len(rows))], 2).tolist())
    say("s64dir all 16 rows beta2 / beta3", rng_(m[0]) + " / " + rng_(m[1]))
    import pooled_best as pb
    for case in ("v080", "v030"):
        q = pb.direct(tmp, case)
        if q is None or not q["combined"].any():
            continue
        c = q["combined"]
        mb = 1 - q["est"] / q["nominal"]
        l3, h3 = 1 - q["hi"][1] / q["nominal"], 1 - q["lo"][1] / q["nominal"]
        say("s64dir %s combined rows" % case, "%s; beta2 %s; beta3 %s" % (np.round(q["rows"][c] / 1e5, 2).tolist(), rng_(mb[0, c]), rng_(mb[1, c])))
        say("s64dir %s all direct rows" % case, "%d (combined %d); beta2 %s; beta3 %s" % (len(c), c.sum(), rng_(mb[0]), rng_(mb[1])))
        hw = 0.5 * (q["hi"] - q["lo"]) / q["est"]
        say("s64dir %s 90%% half-width beta3" % case, rng_(hw[1, c]))
        for i in np.where(c)[0]:
            say("s64dir %s Kd=%.2fe5" % (case, q["rows"][i] / 1e5), "beta2 %.1f %%, beta3 %.1f %% (90%% interval %.1f-%.1f %%), Kp %.2fe7"
                % (100 * mb[0, i], 100 * mb[1, i], 100 * l3[i], 100 * h3[i], q["est"][1, i] / 1e7))
        mis = load(tmp, "frontier_double_loop_direct_mis_" + case)
        say("s64dir %s largest single share" % case, rng_(mis["share"], 2, pct=False))
        p0 = 1 - mis["plain"] / mis["nominal"]
        say("s64dir %s plain loop, same rows" % case, "beta2 %s; beta3 %s; combined minus plain beta3 %+.1f to %+.1f points"
            % (rng_(p0[0]), rng_(p0[1]), 100 * np.min(1 - mis["frontier_interp"][1] / mis["nominal"] - p0[1]),
               100 * np.max(1 - mis["frontier_interp"][1] / mis["nominal"] - p0[1])))
        say("s64dir %s 2T share at beta3" % case, np.round(mis["share_2t"], 2).tolist())


def s64tail(tmp):
    """Echo the tail check of the pooled frontier and the value of identification (Section 6.6).
    Produced by pooled_tail_mis.py (seconds) and value_of_information.py (minutes); neither runs the classifier."""
    for key, base, sub in (("s64mis", "pooled_tail_mis_v080", ""),
                           ("s64mis indep.", "pooled_tail_mis_v080", "baseline_tailIS"),
                           ("s64mis v030", "pooled_tail_mis_v030", "baseline_tailIS"),
                           ("s64mis v125", "pooled_tail_mis_v125", "baseline_tailIS"),
                           ("s64voi", "value_of_information_v080", "")):
        p = results.path(tmp, base, sub).replace(".npz", ".txt")
        if not os.path.exists(p):
            say(key, "missing: %s" % os.path.basename(p))
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh.read().splitlines()[1:]:
                say(key, line.strip())
    # the independent combination (baseline + tailIS) row by row: the pooled frontiers quoted in Section 6.5 and Table 3
    d = load(tmp, "pooled_tail_mis_v080", "baseline_tailIS")
    if d is None:
        return
    f, k, vv, bv = vehicle(tmp, "0p80")
    KD, kd = d["KDF"], d["kdet"]
    j = np.array([int(np.argmin(np.abs(f["KDF"] - x))) for x in KD])
    mb3, mc3 = margin(d["base_pooled"][3], kd), margin(d["est"][1], kd)
    mb2, mc2 = margin(d["base_pooled"][2], kd), margin(d["est"][0], kd)
    hw = (d["hi"][1] - d["lo"][1]) / 2 / d["est"][1]
    poor = d["share_err3"] > 0.5
    mv = margin(f["frontier"][bv.index(3.0)][j], k[j])
    say("s64is rows", "%d; poorly resolved (> 50 %% of the pooled Pf from samples with surrogate error >= 3 %%): %s"
        % (len(KD), ["%.2fe5" % (x / 1e5) for x in KD[poor]]))
    say("s64is pooled beta=2", rng_(mc2) + " (plain MC on the same rows %s)" % rng_(mb2))
    say("s64is pooled beta=3", rng_(mc3) + " (plain MC on the same rows %s)" % rng_(mb3))
    say("s64is pooled beta=3 without poorly resolved rows", rng_(mc3[~poor]))
    say("s64is vehicle beta3 same rows", rng_(mv) + "; factor of medians %.2f" % (np.median(mc3) / np.median(mv)))
    say("s64is 90% half-width beta3", rng_(hw[~poor], 1) + " without the poorly resolved rows; those: %s" % rng_(hw[poor], 1))
    say("s64is largest single-sample share", rng_(d["share"], 2, pct=False))
    e1 = d["share_err1"]
    say("s64is share of pooled Pf from samples with error >= 1 %, without poorly resolved rows",
        "max %.2f; rows > 0.1: %s" % (e1[~poor].max(), ["%.2fe5" % (x / 1e5) for x in KD[~poor & (e1 > 0.1)]]))
    rw = load(tmp, "sensitivity_reweight_v080")
    if rw is not None:
        c95 = np.array([rw["conf95_beta3"][int(np.argmin(np.abs(rw["KDF"] - x)))] for x in KD])
        dm = mc3 - margin(c95, kd)
        say("s64is pooled minus 95%-confidence beta3", "%+.1f to %+.1f points; rows where pooled is shallower: %d"
            % (100 * dm.min(), 100 * dm.max(), (dm < 0).sum()))
    for name, sel in (("lower end Kd<=1.4e5", KD <= 1.4e5), ("rising branch 2.4-3.9e5", (KD >= 2.4e5) & (KD <= 3.9e5)),
                      ("upper branch >=4.8e5", KD >= 4.8e5), ("upper branch >=5.3e5", KD >= 5.3e5)):
        say("s64is change, %s" % name, "%d rows; combined minus plain MC %+.1f to %+.1f points; combined %s"
            % (sel.sum(), 100 * (mc3 - mb3)[sel].min(), 100 * (mc3 - mb3)[sel].max(), rng_(mc3[sel])))


def s63c(tmp):
    """Echo of screen_vehicle_vars.py: Table S5 and the values for a deterministic C in Section 6.3."""
    with open(results.path(tmp, "screen_vehicle_vars").replace(".npz", ".txt"), encoding="utf-8") as fh:
        head = ""
        for line in fh.read().splitlines():
            if not line.startswith(" "):
                head = line
            say("s63c", line if line == head else "%s: %s" % (head.split(",")[0] + "," + ",".join(head.split(",")[1:-1]), line.strip()))


def s63d(tmp):
    """Echo of vehicle_covC.py: row C CoV 0.10 of Table S5 (vehicle level, classifier only)."""
    with open(results.path(tmp, "vehicle_covC010").replace(".npz", ".txt"), encoding="utf-8") as fh:
        head = ""
        for line in fh.read().splitlines():
            if not line.startswith(" "):
                head = line.split(",")[0]
            say("s63d", line if not line.startswith(" ") else "%s: %s" % (head, line.strip()))


def s64cov(tmp):
    """Sensitivity to the assumed coefficients of variation from the 600 samples of both loops (cov_sensitivity_mis.py):
    rows of Table S6 and Fig. 8(d)-(f), then the full text output."""
    d = load(tmp, "cov_sensitivity_mis_v080")
    up = d["KDF"] >= 4.75e5
    for nm in ("ks", "zeta", "rhoA"):
        for key in sorted(x for x in d.files if x.startswith("med_" + nm + "_")):
            c = key.rsplit("_", 1)[1]
            q, ok, m = d[key], d["ok_%s_%s" % (nm, c)], 100 * d["m_%s_%s" % (nm, c)][1]
            say("s64cov table %s %s" % (nm, c), "ESS %.0f | rows %d | beta=2 %.1f | beta=3 %.1f (%.1f-%.1f) | below tip %.1f | upper branch %.1f | baseline same rows %.1f, %.1f"
                % (d["ess_%s_%s" % (nm, c)], ok.sum(), q[0, 0], q[0, 1], q[1, 1], q[2, 1], np.median(m[ok & ~up]), np.median(m[ok & up]), q[3, 0], q[3, 1]))
    with open(results.path(tmp, "cov_sensitivity_mis_v080").replace(".npz", ".txt"), encoding="utf-8") as fh:
        for line in fh.read().splitlines():
            say("s64cov echo", line.strip())


# ------------------------------------------------------------------------------------------------
def s65(tmp):
    for tag, sub in (("0p30", "v030"), ("0p80", ""), ("1p25", "v125")):
        f, k, v, b = vehicle(tmp, tag)
        KDF = f["KDF"]
        say("s65 %s vehicle rows" % tag, "%d of %d; not used %s" % (v.sum(), len(KDF), [float(x) for x in KDF[~v] / 1e5]))
        for beta in (2, 3):
            say("s65 %s vehicle beta=%d" % (tag, beta), rng_(margin(f["frontier"][b.index(float(beta))][v], k[v])))
        d = load(tmp, "frontier_double_loop_v080", sub)
        if d is None or tag == "0p80":
            continue
        assert np.allclose(d["KDF"], KDF)
        dv = d["valid"].astype(bool) & np.isfinite(d["pooled"]).all(axis=0) & v
        bd = list(d["betas"])
        say("s65 %s double-loop rows" % tag, "%d (own valid %d); Kd %s" % (dv.sum(), d["valid"].sum(), [float(x) for x in KDF[dv] / 1e5]))
        for beta in (2, 3):
            say("s65 %s pooled beta=%d" % (tag, beta), rng_(margin(d["pooled"][bd.index(float(beta))][dv], k[dv])))
        mv = margin(f["frontier"][b.index(3.0)][dv], k[dv])
        mp = margin(d["pooled"][bd.index(3.0)][dv], k[dv])
        say("s65 %s vehicle beta3 same rows" % tag, rng_(mv) + "; factor %.2f" % (np.median(mp) / np.median(mv)))
        import pooled_best as pb
        q = pb.surrogate(tmp, sub)
        if q["combined"]:
            u = np.isfinite(q["p3"]) & v
            m0 = margin(d["pooled"][bd.index(3.0)], k)
            m3, mv3 = margin(q["p3"], k), margin(f["frontier"][b.index(3.0)], k)
            say("s65 %s combined rows" % tag, "%d; Kd %s" % (u.sum(), [float(x) for x in KDF[u] / 1e5]))
            say("s65 %s combined beta=2" % tag, rng_(margin(q["p2"], k)[u]))
            say("s65 %s combined beta=3" % tag, rng_(m3[u]) + "; plain on the same rows " + rng_(m0[u]))
            say("s65 %s combined minus plain beta3" % tag, "%+.1f to %+.1f points" % (100 * np.nanmin((m3 - m0)[u]), 100 * np.nanmax((m3 - m0)[u])))
            say("s65 %s combined 90%% half-width beta3" % tag, rng_((0.5 * (q["hi3"] - q["lo3"]) / q["p3"])[u]))
            say("s65 %s vehicle beta3, combined rows" % tag, rng_(mv3[u]) + "; factor %.2f" % (np.median(m3[u]) / np.median(mv3[u])))
            mis = load(tmp, "pooled_tail_mis_" + sub, "baseline_tailIS")
            say("s65 %s largest single-sample share" % tag, rng_(mis["share"], 2, pct=False))
            say("s65 %s Pf share, surrogate error >= 1 / 3 %%" % tag, rng_(mis["share_err1"], 2, pct=False) + " / " + rng_(mis["share_err3"], 2, pct=False))
        names = [str(x) for x in d["share_vars"]]
        say("s65 %s guideway share" % tag, rng_((1 - d["share"][-1])[dv], 0))
        for nm in ("ks", "rhoA", "zeta"):
            say("s65 %s share %s" % (tag, nm), rng_(d["share"][names.index(nm)][dv], 0))
        c05 = np.quantile(d["cond"][:, bd.index(3.0), :], 0.05, axis=0)
        c205 = np.quantile(d["cond"][:, bd.index(2.0), :], 0.05, axis=0)
        say("s65 %s 95%%-conf beta2 / beta3" % tag, rng_(margin(c205[dv], k[dv])) + " / " + rng_(margin(c05[dv], k[dv])))
        if "fr_det" in f.files:
            say("s65 %s Omega*/omega1 on these rows" % tag, "%.2f-%.2f" % (np.nanmin(f["fr_det"][dv]), np.nanmax(f["fr_det"][dv])))
        p = load(tmp, "double_loop_pack", "M075_" + sub if results.TAG else sub) if False else None
    pk = os.path.join(tmp, results.name("double_loop_pack", "v125")) if results.TAG else None
    if pk and os.path.exists(pk):
        P = np.load(pk)
        j = int(np.argmin(abs(P["KDF"] - 0.9e5)))
        allnan = np.isnan(P["K_fit"][:, :, j]).all(axis=1)
        say("s65 1p25 guideways without stable gain at Kd=0.9e5", "%d; ks factors %s" % (allnan.sum(), np.round(P["factors"][allnan, 0], 2).tolist()))
        nn = np.isnan(P["K_fit"][:, :, j]).sum(axis=1)
        gw = int(np.argmax(nn))
        say("s65 1p25 design points without stable gain at Kd=0.9e5", "at most %d of %d (guideway %d, ks factor %.2f); guideways with any: %d; "
            "lower bound of pooled Pf for every Kp: %.2e (all) / %.2e (that guideway)"
            % (nn[gw], P["K_fit"].shape[1], gw, P["factors"][gw, 0], (nn > 0).sum(), (nn / P["K_fit"].shape[1]).mean(),
               nn[gw] / P["K_fit"].shape[1] / len(nn)))


def s65dir(tmp):
    """Direction of the guideway effects at the three speeds, and the optimum of the pooled frontier at V/Vc = 0.3."""
    import pooled_best as pb
    for case in ("v030", "v080", "v125"):
        d = load(tmp, "frontier_double_loop_v080", "_".join(x for x in (pb.SUB[case], "tailIS") if x))
        q = pb.surrogate(tmp, case)
        if d is None or not q["combined"]:
            continue
        names = [rv.name for rv in rl.GUIDEWAY]
        j = np.where(np.isfinite(q["p3"]))[0]
        y = np.log(d["cond"][:, 0, j])
        ok = np.isfinite(y).all(axis=1)
        X = np.column_stack([np.ones(ok.sum()), np.log(d["factors"][ok])])
        e = np.linalg.lstsq(X, y[ok], rcond=None)[0][1:]                            # regression elasticities of the median boundary
        kd = q["KDF"][j]
        for lab, s_ in (("all rows", kd > 0),) if case != "v080" else (("Kd<=1.4e5", kd <= 1.45e5), ("Kd>=2.4e5", kd >= 2.35e5)):
            say("s65dir %s elasticity, %s" % (case, lab), "; ".join("%s %+.2f to %+.2f" % (n, e[i][s_].min(), e[i][s_].max())
                                                                    for i, n in enumerate(names) if n in ("ks", "rhoA", "zeta")))
    f, k, v, b = vehicle(tmp, "0p30")
    q, g = pb.surrogate(tmp, "v030"), pb.direct(tmp, "v030")
    if g is None:
        return
    KDF, p3 = f["KDF"], q["p3"].copy()
    for i, x in enumerate(g["rows"]):
        p3[int(np.argmin(np.abs(KDF - x)))] = g["est"][1, i]
    jd, j3 = int(np.nanargmax(k)), int(np.nanargmax(p3))
    ok = np.where(np.isfinite(p3))[0]
    n0, n1 = ok[ok <= jd][-1], ok[ok >= jd][0]                                      # nearest rows with a pooled frontier
    say("s65dir v030 optima, all rows", "deterministic Kd=%.2fe5, Kp %.3fe7; pooled beta3 on the nearest rows Kd=%.2f / %.2fe5: %.3f / %.3fe7; highest pooled beta3 "
        "Kd=%.2fe5 (largest Kd considered %.2fe5), Kp %.3fe7; ratio %.2f / %.2f" % (KDF[jd] / 1e5, k[jd] / 1e7, KDF[n0] / 1e5, KDF[n1] / 1e5, p3[n0] / 1e7, p3[n1] / 1e7,
                                                                                 KDF[j3] / 1e5, KDF[-1] / 1e5, p3[j3] / 1e7, p3[j3] / p3[n0], p3[j3] / p3[n1]))
    say("s65dir v030 pooled Pf at half the deterministic boundary", ", ".join(
        "%.3f (Kd %.2f)" % (np.interp(0.5 * g["nominal"][i], g["Kp"], g["pf"][i]), x / 1e5) for i, x in enumerate(g["rows"])))
    fb = load(tmp, "frontier_double_loop_v080", "v125")["factors"]
    say("s65dir baseline guideway samples", "%d, ks factors %.2f-%.2f, zeta %.2f-%.2f" % (len(fb), fb[:, 0].min(), fb[:, 0].max(), fb[:, 3].min(), fb[:, 3].max()))
    m = 0.4
    say("s65dir v030 margin 40 % on the direct rows", "pooled beta %s" % ", ".join(
        "%.2f (Kd %.2f)" % (-norm.ppf(max(np.interp((1 - m) * g["nominal"][i], g["Kp"], g["pf"][i]), 1e-12)), x / 1e5) for i, x in enumerate(g["rows"])))


# ------------------------------------------------------------------------------------------------
def s66(tmp):
    for tag in ("0p30", "0p80", "1p25"):
        f, k, v, b = vehicle(tmp, tag)
        Y = fa.sample(f["coef"], rl.VEHICLE, 400_000, seed=11)
        out = []
        for mm in (0.05, 0.10, 0.15, 0.20):
            kp = (1 - mm) * k
            pf = np.array([np.mean(Y[:, j] <= np.log(kp[j])) for j in range(len(k))])
            beta = np.where(pf > 0, -norm.ppf(np.maximum(pf, 1e-300)), np.inf)
            out.append("m=%.0f%%: min beta %.2f, beta>=3 on %.0f %%, no failure on %.0f %%"
                       % (100 * mm, beta[v].min(), 100 * np.mean(beta[v] >= 3), 100 * np.mean(pf[v] == 0)))
        say("s66 %s fixed margin" % tag, " | ".join(out))
        F3 = f["frontier"][b.index(3.0)]
        KDF = f["KDF"]
        jd, j3 = int(np.nanargmax(np.where(v, k, np.nan))), int(np.nanargmax(np.where(v, F3, np.nan)))
        say("s66 %s optima" % tag, "deterministic Kd=%.2fe5 (%.3g); beta3 Kd=%.2fe5 (%.3g); beta3 at det. optimum %.3g (%.1f %% lower); "
            "margin at det. optimum %.1f %%" % (KDF[jd] / 1e5, k[jd], KDF[j3] / 1e5, F3[j3], F3[jd], 100 * (1 - F3[jd] / F3[j3]),
                                                100 * (1 - F3[jd] / k[jd])))


# ------------------------------------------------------------------------------------------------
def s67(tmp):
    mc = load(tmp, "mc_v080_table2")
    f, k, v, b = vehicle(tmp, "0p80")
    if mc is None:
        return
    nu, KP, KD, kps = mc["n_unstable"], mc["Kp"], mc["Kd"], mc["kp_star"]
    fail = nu > 0
    row = KP[None, None, :] >= kps[:, :, None]
    dis = fail != row
    J, I = np.nonzero(dis.any(axis=0))
    say("s67 row limit state agreement", "%.3f %%; %d disagreements in cells %s" % (100 * (1 - dis.mean()), dis.sum(),
        ["(%.3g, %.3g)" % (KP[i], KD[j]) for j, i in zip(J, I)]))
    # surrogate probabilities at the cells, on the rows where the surrogate is used
    Y = fa.sample(f["coef"], rl.VEHICLE, 4_000_000, seed=7)
    KDF = f["KDF"]
    n = fail.shape[0]
    inside, tot, dmax, zero_max = 0, 0, 0.0, 0.0
    nz = 0
    for jj, kd in enumerate(KD):
        r = np.nonzero(np.isclose(KDF, kd))[0]
        if not len(r):
            rr = None
        else:
            rr = r[0]
        # rows of the MC grid are at odd multiples of 2.5e4 and not on the surrogate rows: interpolate in ln Kp*
        lo = np.searchsorted(KDF, kd) - 1
        if lo < 0 or lo + 1 >= len(KDF) or not (v[lo] and v[lo + 1]):
            continue
        w = (kd - KDF[lo]) / (KDF[lo + 1] - KDF[lo])
        y = (1 - w) * Y[:, lo] + w * Y[:, lo + 1]
        for ii, kp in enumerate(KP):
            p_mc = fail[:, jj, ii].mean()
            p_s = np.mean(y <= np.log(kp))
            if 0 < p_mc < 1:
                c = fail[:, jj, ii].sum()
                z = 1.96
                ph = c / n
                den = 1 + z * z / n
                cen = (ph + z * z / (2 * n)) / den
                hw = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
                tot += 1
                inside += abs(p_s - cen) <= hw
                dmax = max(dmax, abs(p_s - p_mc))
            elif p_mc == 0:
                nz += 1
                zero_max = max(zero_max, p_s)
    say("s67 surrogate vs MC (cells 0<Pf<1)", "%d of %d inside 95%% Wilson; max |diff| %.3f" % (inside, tot, dmax))
    say("s67 cells without failure", "%d cells; surrogate Pf max %.1e; 95%% bound for 0 of %d: %.1e" % (nz, zero_max, n, 1 - 0.05 ** (1 / n)))
    t = load(tmp, "tail_check_v080")
    if t is not None:
        say("s67 tail check keys", sorted(t.files))


def s67form(tmp):
    """FORM on the vehicle-level surrogates against sampling of the same surrogates (form_check.py)."""
    d = load(tmp, "form_check")
    if d is None:
        say("s67form", "form_check file missing: run form_check.py")
        return
    betas = list(d["betas"])
    names = list(d["names"])
    for tag in ("0p80", "0p30", "1p25"):
        nr = d["%s_KDF" % tag].size
        for b in (2.0, 3.0, 4.0):
            ib = betas.index(b)
            mm, mf = d["%s_m_mc" % tag][ib], d["%s_m_form" % tag][ib]
            hl, ih = d["%s_hl_conv" % tag][ib], d["%s_ih_conv" % tag][ib]
            a2 = d["%s_alpha" % tag][ib] ** 2
            say("s67form %s beta=%g" % (tag, b),
                "rows %d; FORM-MC margin %s pts; beta_MC(FORM frontier) %s; beta_FORM(MC frontier) %s; "
                "HL-RF not conv %d, iHL-RF not conv %d; alpha2 M %.2f C %.2f (medians)"
                % (nr, rng_(mf - mm, 2, pct=False), rng_(d["%s_b_mc_at_form" % tag][ib], 2, pct=False),
                   rng_(d["%s_b_form_at_mc" % tag][ib], 2, pct=False), (~hl).sum(), (~ih).sum(),
                   np.median(a2[:, names.index("M")]), np.median(a2[:, names.index("C")])))
        al = d["%s_alpha" % tag]
        dom = np.argmax(al ** 2, axis=2)
        say("s67form %s dominant switch" % tag, "dominant design-point variable differs between beta=2 and 4 on "
            "%d of %d rows" % ((dom[betas.index(2.0)] != dom[betas.index(4.0)]).sum(), nr))


def tab(tmp):
    """The rows of Table 3 (margins of the pooled and the 95 %-confidence frontiers) from the best available estimates."""
    import pooled_best as pb
    for case in ("v030", "v080", "v125"):
        f, k, v, b = vehicle(tmp, pb.TAG[case])
        say("tab vehicle %s" % case, "%d/%d | %s | %s" % (v.sum(), len(k), rng_(margin(f["frontier"][b.index(2.0)], k)[v]), rng_(margin(f["frontier"][b.index(3.0)], k)[v])))
    for case in ("v030", "v080", "v125"):
        f, k, v, _ = vehicle(tmp, pb.TAG[case])
        q = pb.surrogate(tmp, case)
        u = np.isfinite(q["p3"]) & v
        say("tab pooled %s" % case, "%d/%d | %s | %s | %s" % (u.sum(), len(k), rng_(margin(q["p2"], k)[u]), rng_(margin(q["p3"], k)[u]),
                                                            "combined, %d guideways" % q["n_guideway"] if q["combined"] else "plain loop"))
    for case in ("v030", "v080"):
        q = pb.direct(tmp, case)
        if q is not None:
            m = 1 - q["est"] / q["nominal"]
            say("tab direct %s" % case, "%d | %s | %s | rows with both loops: %d" % (len(q["rows"]), rng_(m[0]), rng_(m[1]), q["combined"].sum()))
    import combined_checks as cc                          # both loops (600 guideway samples), weighted quantiles
    for case in ("v030", "v080", "v125"):
        D = cc.load(tmp, case)
        a = np.arange(len(D["w"]))
        say("tab conf95 %s" % case, "%d | %s | %s | combined" % (len(D["k"]), *(rng_(1 - cc.conf(D, a, x, 0.05) / D["k"]) for x in (2, 3))))


def s64conf(tmp):
    """Conditional frontiers over the guideway samples of both loops (weighted quantiles), and echo of the light re-analyses
    of the 600 samples (combined_checks.py, value_of_information_mis.py)."""
    import combined_checks as cc
    for case in ("v030", "v080", "v125"):
        D = cc.load(tmp, case)
        a = np.arange(len(D["w"]))
        q = {(x, p): cc.conf(D, a, x, p) for x in (2, 3, 4) for p in (0.05, 0.5, 0.95)}
        for x in (2, 3, 4):
            say("s64conf %s beta=%d" % (case, x), "95 %% of guideways %s; median guideway %s" % (rng_(1 - q[x, 0.05] / D["k"]), rng_(1 - q[x, 0.5] / D["k"])))
        say("s64conf %s spread q95-q05 of cond beta3" % case, rng_((q[3, 0.95] - q[3, 0.05]) / D["k"], 0))
        for x in (2, 3):
            m = (q[x, 0.05] - D["est"][x - 2]) / D["k"]
            say("s64conf %s pooled minus 95%% margin beta=%d" % (case, x), "%+.1f to %+.1f points (median %+.1f)" % (100 * m.min(), 100 * m.max(), 100 * np.median(m)))
    for key, name_ in (("s64conf echo", "combined_checks"), ("s64voi both v080", "value_of_information_mis_v080"),
                       ("s64voi both v030", "value_of_information_mis_v030"), ("s64voi both v125", "value_of_information_mis_v125")):
        p = results.path(tmp, name_).replace(".npz", ".txt")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                for line in fh.read().splitlines():
                    say(key, line.strip())
    # rows of the identification table: median margin that remains, at 0.8 also split at the tip of the stable domain
    order = ("none", "ks", "zeta", "rhoA", "ks_zeta", "ks_zeta_rhoA")
    for case in ("v030", "v080", "v125"):
        d = load(tmp, "value_of_information_mis_" + case)
        up = d["KDF"] >= 4.8e5
        for s in order + ("all",):
            m = 1 - (d["all_known"] if s == "all" else np.median(d["S_" + s], axis=1)) / d["kdet"]
            say("s64voi table %s %s" % (case, s), "%.1f" % (100 * np.median(m)) + (
                "; Kd<=3.9e5 %.1f, upper branch %.1f" % (100 * np.median(m[~up]), 100 * np.median(m[up])) if case == "v080" else ""))
        m = 1 - d["est"] / d["kdet"]
        say("s64voi table %s pooled" % case, "%.1f" % (100 * np.median(m)) + ("; Kd<=3.9e5 %.1f, upper branch %.1f" % (
            100 * np.median(m[~up]), 100 * np.median(m[up])) if case == "v080" else ""))


def s71(tmp):
    """Worked gain choice at V/Vc = 0.8: optima of the frontiers and what a fixed margin at the deterministic optimum gives.
    Pooled values: importance sampling on the surrogate rows; direct double loop on the others (with the widened loop on
    the rows of the tip where frontier_double_loop_direct_mis_v080 exists)."""
    f, k, v, b = vehicle(tmp, "0p80")
    KDF = f["KDF"]
    row = lambda x: int(np.argmin(np.abs(KDF - x)))                                # noqa: E731
    p = {2: np.full(len(KDF), np.nan), 3: np.full(len(KDF), np.nan)}
    lo, hi = np.full(len(KDF), np.nan), np.full(len(KDF), np.nan)
    dd, im = load(tmp, "frontier_double_loop_direct_v080"), load(tmp, "pooled_tail_mis_v080", "baseline_tailIS")
    # the bootstrap of the ratio further below uses both direct loops where the widened one exists
    dm = load(tmp, "frontier_double_loop_direct_mis_v080")
    pf_rows, KP = {}, dd["Kp"]
    for d, est, l, h in [(dd, dd["frontier_interp"], dd["ci_lo"][1], dd["ci_hi"][1])] + (
            [(dm, dm["frontier_interp"], dm["ci_lo"][1], dm["ci_hi"][1])] if dm is not None else []):
        for i, x in enumerate(d["rows"]):
            j = row(x)
            p[2][j], p[3][j], lo[j], hi[j], pf_rows[j] = est[0, i], est[1, i], l[i], h[i], d["pf"][i]
    for i, x in enumerate(im["KDF"]):
        j = row(x)
        p[2][j], p[3][j], lo[j], hi[j] = im["est"][0, i], im["est"][1, i], im["lo"][1, i], im["hi"][1, i]
    say("s71 pooled tip rows from", "direct double loops, " + ("baseline and widened sample" if dm is not None else "plain sample"))
    jd = int(np.nanargmax(np.where(v, k, np.nan)))
    F3 = np.where(v, f["frontier"][b.index(3.0)], np.nan)
    jv, j2, j3 = int(np.nanargmax(F3)), int(np.nanargmax(p[2])), int(np.nanargmax(p[3]))
    say("s71 optimum deterministic", "Kd %.1fe5, Kp %.2fe7" % (KDF[jd] / 1e5, k[jd] / 1e7))
    say("s71 optimum vehicle beta=3", "Kd %.1fe5, Kp %.2fe7" % (KDF[jv] / 1e5, F3[jv] / 1e7))
    say("s71 optimum pooled beta=2", "Kd %.1fe5, Kp %.2fe7" % (KDF[j2] / 1e5, p[2][j2] / 1e7))
    say("s71 optimum pooled beta=3", "Kd %.1fe5, Kp %.2fe7 (90 %% interval %.2f-%.2f); at the deterministic optimum row %.2fe7 (%.2f-%.2f); ratio %.2f"
        % (KDF[j3] / 1e5, p[3][j3] / 1e7, lo[j3] / 1e7, hi[j3] / 1e7, p[3][jd] / 1e7, lo[jd] / 1e7, hi[jd] / 1e7, p[3][j3] / p[3][jd]))
    kdiv = 9.71 * np.sqrt(7650 * 9.81 / 0.05)                                       # R sqrt(Mg/C), Eq. (13), Table 1
    say("s71 static stiffness, Eq. (21)", "at the pooled beta=3 optimum %.1f %% below that at the deterministic optimum"
        % (100 * (1 - (p[3][j3] / kdiv - 1) / (k[jd] / kdiv - 1))))
    pfat = lambda j, kp: float(np.interp(kp, KP, pf_rows[j]))                       # noqa: E731
    for m in (0.10, 0.15, 0.20, 0.30, 0.40):
        q = pfat(jd, (1 - m) * k[jd])
        say("s71 margin %.0f %% at det. optimum" % (100 * m), "Kp %.2fe7: pooled Pf %.2e, beta %.2f" % ((1 - m) * k[jd] / 1e7, q, -norm.ppf(q) if q > 0 else np.inf))
    if j3 in pf_rows:
        kp = p[3][j3]
        q0, q1 = pfat(jd, kp), pfat(j3, kp)
        say("s71 same Kp %.2fe7 on both rows" % (kp / 1e7), "Pf %.2e at Kd %.1fe5 (beta %.2f), %.2e at Kd %.1fe5" % (q0, KDF[jd] / 1e5, -norm.ppf(q0), q1, KDF[j3] / 1e5))
    # paired bootstrap over the guideway samples of the plain direct loop: ratio of the beta = 3 frontiers on the two rows
    import pooled_direct_mis as pdm
    base = pdm.read(tmp, "")
    if base is not None and all(np.any(np.isclose(dd["rows"], KDF[j])) for j in (jd, j3)):
        i0, i1 = [int(np.argmin(np.abs(dd["rows"] - KDF[j]))) for j in (j3, jd)]
        nf = base["p"][:, [i0, i1]]
        t = norm.cdf(-3.0)
        P, w, which = nf, np.ones(len(nf)), np.zeros(len(nf), int)
        if dm is not None:
            wide = pdm.read(tmp, "tailIS")
            s0, s1 = [int(np.argmin(np.abs(wide["rows"] - KDF[j]))) for j in (j3, jd)]
            P = np.concatenate([nf, wide["p"][:, [s0, s1]]])
            w, which = dm["weights"], dm["which"]
            assert len(w) == len(P) and np.allclose(dm["factors"][len(nf):], wide["fac"])

        def front(pf):
            i = int(np.argmax(pf > t))
            return KP[i - 1] if pf[i - 1] <= 0 else KP[i - 1] + (KP[i] - KP[i - 1]) * np.log(t / pf[i - 1]) / np.log(pf[i] / pf[i - 1])
        rng = np.random.default_rng(1)
        q = []
        for _ in range(2000):
            idx = np.concatenate([rng.choice(np.where(which == n)[0], np.sum(which == n)) for n in np.unique(which)])
            q.append([front(x) for x in np.tensordot(w[idx], P[idx], axes=(0, 0)) / w[idx].sum()])
        q = np.array(q)
        q = q[:, 0] / q[:, 1]
        say("s71 ratio of beta=3 frontiers", "Kd %.1f / %.1fe5: 90 %% interval %.2f-%.2f, above one in %.1f %% of 2000 bootstrap samples (%s, %d guideways)"
            % (KDF[j3] / 1e5, KDF[jd] / 1e5, np.quantile(q, 0.05), np.quantile(q, 0.95), 100 * (q > 1).mean(),
               "both direct loops" if dm is not None else "plain direct loop", len(P)))
    # tip of the stable domain (row of the highest median boundary) of the guideways that govern the deterministic optimum
    pk = load(tmp, "double_loop_pack")
    if base is not None and pk is not None:
        s = pk["KDF"] >= 3.0e5
        tip = pk["KDF"][s][np.argmax(np.nanmedian(pk["K_fit"], axis=1)[:, s], axis=1)]
        fac = load(tmp, "frontier_double_loop_v080")["factors"]
        c = np.array([np.interp(p[3][j3], KP, x[1]) for x in nf])                    # baseline loop
        w = np.argsort(-c)[:5]
        say("s71 governing guideways at det. optimum", "five samples carry %.0f %% of Pf: tip at Kd %.1f-%.1fe5, ks %.2f-%.2f, zeta %.2f-%.2f (median tip of all samples %.1fe5)"
            % (100 * c[w].sum() / c.sum(), tip[w].min() / 1e5, tip[w].max() / 1e5, fac[w, 0].min(), fac[w, 0].max(), fac[w, 3].min(), fac[w, 3].max(), np.median(tip) / 1e5))
    for x in (3.8e5, 3.9e5, 4.0e5, 4.1e5, 4.2e5, 4.3e5):
        j = row(x)
        say("s71 row Kd=%.1fe5" % (x / 1e5), "boundary %.2f, vehicle beta3 %.2f, pooled beta2 %.2f, beta3 %.2f (%.2f-%.2f) e7"
            % (k[j] / 1e7, F3[j] / 1e7, p[2][j] / 1e7, p[3][j] / 1e7, lo[j] / 1e7, hi[j] / 1e7))


def schk(tmp):
    """Echo the finite-element checks on the governing guideways and with non-identical supports."""
    for key, name_ in (("schk FE guideways", results.path(tmp, "fe_check_guideways").replace(".npz", ".txt")),
                       ("schk tail speeds", results.path(tmp, "check_tail_speeds").replace(".npz", ".txt")),
                       ("schk supports", os.path.join(tmp, "support_variability.txt"))):
        if not os.path.exists(name_):
            say(key, "missing: %s" % os.path.basename(name_))
            continue
        with open(name_, encoding="utf-8") as fh:
            for line in fh.read().splitlines():
                say(key, line.strip())
    p = os.path.join(tmp, "support_variability.npz")
    if os.path.exists(p):
        d = np.load(p)
        for i, c in enumerate(d["covs"]):
            say("schk supports CoV %.2f" % c, "; ".join("V/Vc=%s: %+.1f to %+.1f %%" % (t, 100 * d["pooled_" + t][i].min(), 100 * d["pooled_" + t][i].max())
                                                       for t in ("0.30", "0.80", "1.25")))


def _echo(tmp, key, base, prefix=True):
    p = results.path(tmp, base).replace(".npz", ".txt")
    if not os.path.exists(p):
        say(key, "missing: %s" % os.path.basename(p))
        return
    head = ""
    with open(p, encoding="utf-8") as fh:
        for line in fh.read().splitlines():
            if not line.startswith(" "):
                head = line.split(":")[0].split(",")[0]
            say(key, line if not (prefix and line.startswith(" ")) else "%s: %s" % (head, line.strip()))


def s3jump(tmp):
    """Crossings at small gains: former tracking-jump test, FE checks and guideways without a stable gain (check_jump_test.py)."""
    for mode in ("nominal", "controls", "fe", "soft"):
        _echo(tmp, "s3jump %s" % mode, "check_jump_test_" + mode, prefix=False)
    _echo(tmp, "s3soft", "check_soft_fe", prefix=False)
    _echo(tmp, "s3low", "check_low_crossings", prefix=False)


def s7direct(tmp):
    """Pooled frontiers with the governing guideway samples classified directly (check_pooled_direct.py), Supplement S7."""
    _echo(tmp, "s7direct", "check_pooled_direct")


def s7low(tmp):
    """Small derivative gains (analyse_lowgain.py) and scatter of C with all variables pooled (covC_pooled.py), Sections 6.7 and 6.7."""
    _echo(tmp, "s7low", "lowgain")
    _echo(tmp, "s7lowfe", "lowgain_fe", prefix=False)
    _echo(tmp, "s7covC", "covC_pooled")


def s7act(tmp):
    """Lagging amplifier and current command (analyse_actuator.py) with the FE checks (check_actuator.py), Section 6.7 and Supplement S8."""
    for case in ("v030", "v080", "v125"):
        _echo(tmp, "s7act", "actuator_" + case, prefix=False)
    _echo(tmp, "s7actsum", "actuator_summary", prefix=False)
    _echo(tmp, "s1map", "pooled_map_v080", prefix=False)
    _echo(tmp, "s71ratio", "optimum_ratio", prefix=False)
    for name in ("check_actuator.txt", "check_actuator_current.txt", "check_actuator_guideways.txt", "check_actuator_delay.txt"):
        for line in open(os.path.join(tmp, name), encoding="utf-8").read().splitlines():
            say("s7actfe", line)


def s9susp(tmp):
    """Vehicle with a secondary suspension (analyse_twomass.py) with the FE check (check_twomass.py), Section 7.2 and Supplement S9."""
    _echo(tmp, "s9susp", "twomass", prefix=False)
    for line in open(os.path.join(tmp, "check_twomass.txt"), encoding="utf-8").read().splitlines():
        say("s9suspfe", line)


def s7beta6(tmp):
    """Frontiers for a given guideway up to beta = 6 from the classifier (conditional_tail.py) and further checks (extra_checks.py):
    Table S12 (fixed margins), Sections 5.3, 6.3, 6.5, S6, Supplement S7 and S9."""
    _echo(tmp, "s7beta6", "conditional_tail", prefix=False)
    _echo(tmp, "s7extra", "extra_checks", prefix=False)
    for line in open(os.path.join(tmp, "speed_range_nominal.txt"), encoding="utf-8").read().splitlines():      # Section 7.1, step 4
        say("s71speed", line)


def s10range(tmp):
    """Speeds passed during acceleration (analyse_speedrange.py) with the FE checks, and the checks of the frequency grid (gamma_fast.py),
    Section 6.7, Supplement S1.6, S10."""
    _echo(tmp, "s10range", "speedrange", prefix=False)
    for key, name in (("s1grid", "check_gamma_fast.txt"), ("s1grid", "check_grid_effect.txt"), ("s10tab", "tables_range_tube_M075.txt")):
        for line in open(os.path.join(tmp, name), encoding="utf-8").read().splitlines():
            say(key, line)
    for line in open(os.path.join(tmp, "check_tube.txt"), encoding="utf-8").read().splitlines():               # FE boundary at three speeds passed
        if line.startswith(("V/Vc", "range")):
            say("s10fe", line)


def s69tube(tmp):
    """Evacuated steel tube with wall modes at 1000 km/h (tube_shell.py, run_tube.py with RESS_TUBE=shell16 and shell22, analyse_tube_shell.py), its checks
    and the gains admitted by a limited voltage (nonlinear_shell.py), Sections 6.1 and 6.8, Fig. 5, Supplement S11 and S13;
    steel damping: commissioning test, year of operation, current feedback (tube_steel.py), nominal boundary at 200-1000 km/h (check_tube_steel_nominal.py),
    combined failure event with a constant set-point (tube_event.py), settling of an offset within a given time (tube_settle.py), Fig. 5(f)."""
    for key, name in (("s69tab", "tables_tube_shell_M075.txt"), ("s69tube", "tube_shell_M075.txt"), ("s69line", "tube_lines_M075.txt"), ("s69test", "check_tube_test.txt"), ("s69half", "check_tube_half.txt"), ("s69shell", "check_tube_shell.txt"), ("s69damp", "check_tube_damping.txt"), ("s69loss", "tube_loss_M075.txt"), ("s69rad", "check_radiation_tube.txt"),
                      ("s69tvolt", "nonlinear_shell.txt"), ("s69tfixed", "nonlinear_shell_fixed.txt"), ("s69tcheck", "nonlinear_shell_check.txt"),
                      ("s69notes", "check_tube_notes.txt"), ("s69steel", "tube_steel_M075.txt"), ("s61dense", "tube_dense_M075.txt"), ("s61dcheck", "check_tube_dense.txt"), ("s62design", "tube_design_M075.txt"), ("s62decay", "check_tube_decay.txt"), ("s24gap", "check_gap_voltage.txt"), ("s69snom", "tube_steel_nominal.txt"), ("s69event", "tube_event_M075.txt"), ("s69echeck", "tube_event_check.txt"), ("s69evolt", "tube_event_voltage.txt"),
                      ("s68settle", "tube_settle_M075.txt"), ("s68scheck", "check_tube_settle.txt"), ("s61assume", "tube_assumptions_M075.txt")):
        if not os.path.exists(os.path.join(tmp, name)):
            say(key, "missing: " + name)
            continue
        for line in open(os.path.join(tmp, name), encoding="utf-8").read().splitlines():
            say(key, line)


def s5rad(tmp):
    """Upper end of the stable interval without the energy taken by the beam (check_radiation.py), Section 6.5 and Supplement S5."""
    for line in open(os.path.join(tmp, "check_radiation.txt"), encoding="utf-8").read().splitlines():
        say("s5rad", line)


def s610event(tmp):
    """Frontier of the combined event instability or no recovery from 1 mm with a limited voltage (combined_event.py), Section 6.8, Fig. S5(c), Supplement S13."""
    for line in open(os.path.join(tmp, "combined_event.txt"), encoding="utf-8").read().splitlines():
        say("s610event", line)


def s69volt(tmp):
    """Gains admitted by a limited voltage at V/Vc = 0.8 against the pooled beta = 3 frontier (nonlinear_voltage.py), Section 6.8, Fig. S5(c), Supplement S13."""
    for key, name in (("s69volt", "nonlinear_voltage.txt"), ("s69vcheck", "nonlinear_voltage_check.txt"), ("s13ring", "nonlinear_ring_check.txt")):
        for line in open(os.path.join(tmp, name), encoding="utf-8").read().splitlines():
            say(key, line)


def s4joint(tmp):
    """Joint scaling of the guideway coefficients of variation (joint_cov.py), Section 6.5 and Supplement S4; both levels changed, scatter of rho A
    for the tube, pooled Pf at the frontiers for 95 % of the guideways and at Kd up to 7e5 (extra_sensitivity.py), Sections 6.5, S6, 6.1, Supplement S4, S7, S11."""
    _echo(tmp, "s4joint", "joint_cov", prefix=False)
    _echo(tmp, "s4both", "extra_sensitivity", prefix=False)


def s2damp(tmp):
    """Damping models against the published boundary (check_damping_model.py), Supplement S2."""
    for line in open(os.path.join(tmp, "check_damping_model.txt"), encoding="utf-8").read().splitlines():
        say("s2damp", line)


def s7mc(tmp):
    """Number of samples of the direct simulation (make_fig_mc_convergence.py), Section 6.4, Supplement S7 and Fig. S3; time-domain FE (check_time_domain.py), Supplement S2."""
    _echo(tmp, "s7mc", "mc_convergence", prefix=False)
    for name in ("check_time_domain.txt", "check_time_growth.txt"):
        for line in open(os.path.join(tmp, name), encoding="utf-8").read().splitlines():
            say("s2time", line)


def s64upd(tmp):
    """Frontiers updated with measurements (measurement_update.py), Section 6.6, Fig. 9 and Supplement S12."""
    for case in ("v030", "v080", "v125"):
        _echo(tmp, "s64upd " + case, "measurement_update_" + case, prefix=False)
    for line in open(os.path.join(tmp, "check_damping_record.txt"), encoding="utf-8").read().splitlines():
        say("s64upd", line)


SECTIONS = {"tab": tab, "s61": s61, "s62": s62, "s63": s63, "s63c": s63c, "s63d": s63d, "s64": s64, "s64var": s64var, "s64dir": s64dir, "s64tail": s64tail, "s64conf": s64conf, "s64cov": s64cov, "s64upd": s64upd, "s65": s65, "s65dir": s65dir, "s66": s66,
            "s67": s67, "s67form": s67form, "s71": s71, "schk": schk, "s3jump": s3jump,
            "s7direct": s7direct, "s7low": s7low, "s7act": s7act, "s4joint": s4joint, "s2damp": s2damp, "s7mc": s7mc, "s7beta6": s7beta6, "s9susp": s9susp, "s10range": s10range, "s69tube": s69tube, "s69volt": s69volt, "s5rad": s5rad, "s610event": s610event}

if __name__ == "__main__":
    tmp = sys.argv[1]
    secs = sys.argv[2:] or list(SECTIONS)
    print("result set: '%s'; vehicle level: %s" % (results.TAG, rl.vehicle_spec()))
    for s in secs:
        try:
            SECTIONS[s](tmp)
        except Exception as e:                                   # keep going, report what is missing
            say(s, "FAILED: %r" % e)
