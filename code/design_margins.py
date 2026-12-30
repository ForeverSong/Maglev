"""Reliability index attained along the boundary when the gains keep a fixed relative margin to the
deterministic boundary, from the existing surrogates (no classifier runs).

Usage:  python design_margins.py [results dir]
Inputs (results dir, current result set of results.py):
        frontier_vehicle_0p30 / _v080 / _1p25           vehicle-level surrogate per row
        double_loop_pack (_v030, _v125)                  per-guideway vehicle-level surrogates (200 guideways)
        frontier_double_loop_v080 (_v030, _v125)         rows on which the double loop is valid
Output: design_margins[_TAG].npz and .txt with, for each speed,
        beta_veh[m, row]  vehicle-level variables, margins M_VEH, 400 000 samples per row (as Table S12)
        beta_all[m, row]  all variables pooled over the guideway samples, margins M_ALL,
                          2 000 vehicle samples per guideway sample (400 000 per row)
        +inf where no sample fails; rows not represented by the surrogate are NaN.
When the double loop with the widened guideway distribution (tag tailIS) and the output of pooled_tail_mis.py for
'baseline,tailIS' exist for a speed, beta_all is pooled over both loops (600 guideway samples) with the balance-heuristic
weights of pooled_tail_mis.py, on the rows used there; the plain result of the baseline loop alone is kept as
beta_all_<speed>_plain.  A guideway sample without a stable gain at a design point counts as failed, as there.
"""
import sys, os
import numpy as np
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import reliability as rl
import frontier_analysis as fa

M_VEH = (0.05, 0.10, 0.15, 0.20)
M_ALL = (0.20, 0.30, 0.40)
SPEEDS = (("0p30", "frontier_vehicle_0p30", "v030"), ("0p80", "frontier_vehicle_v080", ""),
          ("1p25", "frontier_vehicle_1p25", "v125"))


def beta_of(pf):
    return np.where(pf > 0, -norm.ppf(np.maximum(pf, 1e-300)), np.inf)


def combined(tmp, tag, sub, P0, X, lim, KDF, v):
    """beta at the margins M_ALL pooled over the baseline and the tailIS double loop (importance weights)."""
    import pooled_tail_mis as pm
    p1 = results.path(tmp, "double_loop_pack", "_".join(x for x in (sub, "tailIS") if x))
    pmis = results.path(tmp, "pooled_tail_mis_" + (sub or "v080"), "baseline_tailIS")
    if not (os.path.exists(p1) and os.path.exists(pmis)):
        return None
    P1 = np.load(p1)
    rmis = np.load(pmis)
    runs = [(t, o) for t, o in pm.RUNS if t in ("", "tailIS")]
    fac = np.vstack([P0["factors"], P1["factors"]])
    which = np.concatenate([np.zeros(len(P0["factors"]), int), np.ones(len(P1["factors"]), int)])
    w = pm.weights(fac, runs, which)
    coef = np.concatenate([P0["coef"], P1["coef"]], axis=0)
    bad = np.concatenate([np.isnan(p["K_fit"]).any(axis=1) for p in (P0, P1)], axis=0)       # no stable gain: failed
    pf = np.zeros((lim.shape[0], len(KDF)))
    pf3 = np.zeros(len(KDF))
    k3 = np.full(len(KDF), np.nan)
    dv = np.isin(np.round(KDF), np.round(rmis["KDF"])) & v
    k3[dv] = np.log(rmis["est"][1])
    for g in range(coef.shape[0]):
        yg = X @ coef[g]
        pf += w[g] * np.where(bad[g], 1.0, (yg[None, :, :] <= lim[:, None, :]).mean(axis=1))
        pf3 += w[g] * np.where(bad[g], 1.0, (yg <= k3[None, :]).mean(axis=0))
    pf, pf3 = pf / w.sum(), pf3 / w.sum()
    ba = np.full(pf.shape, np.nan)
    ba[:, dv] = beta_of(pf)[:, dv]
    b3 = beta_of(pf3)[dv]
    line = (tag + ": pooled over the baseline and the tailIS loop (%d guideway samples, importance weights) on %d rows; "
            "check, beta at the combined beta=3 frontier of pooled_tail_mis.py: %.2f-%.2f"
            % (len(w), dv.sum(), b3.min(), b3.max()))
    return ba, dv, line


def main(tmp):
    out, lines = {}, []
    for tag, fname, sub in SPEEDS:
        f = np.load(results.path(tmp, fname))
        k, v, KDF = f["k_det"], f["valid"].astype(bool), f["KDF"]
        Y = fa.sample(f["coef"], rl.VEHICLE, 400_000, seed=11)            # same draws as Table S12
        bv = np.full((len(M_VEH), len(KDF)), np.nan)
        for i, m in enumerate(M_VEH):
            pf = np.mean(Y <= np.log((1 - m) * k)[None, :], axis=0)
            bv[i, v] = beta_of(pf)[v]
        del Y
        # all variables: per-guideway surrogates, common vehicle-level draws for all guideways
        P = np.load(results.path(tmp, "double_loop_pack", sub))
        d = np.load(results.path(tmp, "frontier_double_loop_v080", sub))
        assert np.allclose(P["KDF"], KDF) and np.allclose(d["KDF"], KDF)
        dv = d["valid"].astype(bool) & np.isfinite(d["pooled"]).all(axis=0) & v
        rng = np.random.default_rng(13)
        U = rng.standard_normal((2000, len(rl.VEHICLE)))
        X = fa.features(U, rl.VEHICLE)
        lim = np.log((1 - np.asarray(M_ALL))[:, None] * k[None, :])        # (m, row)
        q = norm.cdf(-np.array([2.0, 3.0]))
        nfail = np.zeros((len(M_ALL), len(KDF)))
        Yall = []
        for g in range(P["coef"].shape[0]):
            yg = X @ P["coef"][g]                                            # (n, row)
            nfail += (yg[None, :, :] <= lim[:, None, :]).sum(axis=1)
            Yall.append(yg[:, dv].astype(np.float32))
        n_tot = 2000 * P["coef"].shape[0]
        ba = np.full((len(M_ALL), len(KDF)), np.nan)
        ba[:, dv] = beta_of(nfail / n_tot)[:, dv]
        mis = combined(tmp, tag, sub, P, X, lim, KDF, v)
        if mis is not None:
            out["beta_all_%s_plain" % tag], out["valid_all_%s_plain" % tag] = ba.copy(), dv.copy()
            ba, dv_is, line = mis
            lines.append(line)
            for i, m in enumerate(M_ALL):
                b = out["beta_all_%s_plain" % tag][i, dv]
                lines.append("%s all (plain, baseline loop only) m=%2.0f%%: rows %d, min beta %.2f, median %.2f, beta>=3 on %.0f %%"
                             % (tag, 100 * m, dv.sum(), b.min(), np.median(b), 100 * np.mean(b >= 3)))
        Yall = np.vstack(Yall)
        chk = np.exp(np.quantile(Yall, q, axis=0))
        bd = list(d["betas"])
        ref = d["pooled"][[bd.index(2.0), bd.index(3.0)]][:, dv]
        dev = np.abs(chk / ref - 1)
        lines.append("%s: check against the stored pooled frontier on %d rows: max |dev| beta2 %.2f %%, beta3 %.2f %%"
                     % (tag, dv.sum(), 100 * dev[0].max(), 100 * dev[1].max()))
        if mis is not None:
            dv = dv_is
        for i, m in enumerate(M_VEH):
            b = bv[i, v]
            lines.append("%s vehicle m=%2.0f%%: rows %d, min beta %.2f, median %.2f, beta>=3 on %.0f %%, no failure on %.0f %%"
                         % (tag, 100 * m, v.sum(), b.min(), np.median(b), 100 * np.mean(b >= 3), 100 * np.mean(np.isinf(b))))
        for i, m in enumerate(M_ALL):
            b = ba[i, dv]
            lines.append("%s all     m=%2.0f%%: rows %d, min beta %.2f, median %.2f, max %s, beta>=3 on %.0f %%, no failure on %.0f %%"
                         % (tag, 100 * m, dv.sum(), b.min(), np.median(b), "%.2f" % b.max() if np.isfinite(b.max()) else "inf",
                            100 * np.mean(b >= 3), 100 * np.mean(np.isinf(b))))
        if tag == "0p80" and "beta_all_0p80_plain" in out:
            ub = dv & (KDF >= 4.8e5)
            for i, m in enumerate(M_ALL):
                b, bp = ba[i], out["beta_all_0p80_plain"][i]
                lines.append("0p80 all m=%2.0f%%: upper branch Kd>=4.8e5 (%d rows) beta %.2f-%.2f, plain loop no failure on %d of them; "
                             "rows with beta<3: %s" % (100 * m, ub.sum(), b[ub].min(), b[ub].max(), np.isinf(bp[ub]).sum(),
                                                       ["%.1f" % (x / 1e5) for x in KDF[dv & (b < 3)]]))
        out.update({"KDF_" + tag: KDF, "valid_veh_" + tag: v, "valid_all_" + tag: dv, "beta_veh_" + tag: bv,
                    "beta_all_" + tag: ba})
    np.savez(os.path.join(tmp, results.name("design_margins")), M_VEH=np.array(M_VEH), M_ALL=np.array(M_ALL),
             n_veh=400_000, n_all_per_guideway=2000, **out)
    txt = os.path.join(tmp, results.name("design_margins").replace(".npz", ".txt"))
    open(txt, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results"))
