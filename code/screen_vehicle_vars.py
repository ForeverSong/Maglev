"""Sensitivity of the frontiers to the assumed scatter of C, and screening of R and the nominal gap.

Usage:  python screen_vehicle_vars.py <results dir>

No new classifier evaluations: the vehicle-level surrogates already fitted (frontier_vehicle_*.npz) and the
per-guideway surrogates of the double loop (double_loop_pack.npz) are re-sampled with a narrower or fixed
distribution of some vehicle variables.  The surrogates were fitted over |u| <= 4 of the baseline distributions
(C +-20 %), so every variant evaluated here lies inside the fitted range.  A larger CoV of C than 0.05 would need
a new fit and is not done here.

Variants (the same standard-normal draws for all, only columns of u changed):
  base          C CoV 0.05 (the result set as published)
  C_cov002      u_C scaled by 0.4, i.e. C CoV 0.02
  C_fixed       u_C = 0, i.e. C deterministic
  R_gap_fixed   u_R = u_gap = 0, i.e. coil resistance and nominal gap deterministic

Vehicle level: 4e6 samples (seed 7) on the valid rows of each speed.
Pooled (all variables, V/Vc = 0.8), plain loop: per guideway the 20000 draws of run_double_loop.py (seed 9000 + g), on the
rows where 95 % of the guideway surrogates have a held-out error below 1 %.
Pooled, both loops (the values of the paper): the 600 guideway samples of the baseline and tailIS loops, 20000 draws each,
combined with the importance weights of pooled_tail_mis.py on its rows; 90 % interval of the change of the median by
bootstrap over the guideway samples (paired: the same resamples for all variants).
Margin = 1 - frontier / deterministic boundary, in per cent.

Output: screen_vehicle_vars<_tag>.npz and .txt in the results dir (tag from results.py).
"""
import os
import sys

import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frontier_analysis as fa  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402
import pooled_tail_mis as pt  # noqa: E402

BETAS = (2.0, 3.0)
NAMES = [rv.name for rv in rl.VEHICLE]
IC, IR, IG = NAMES.index("C"), NAMES.index("R"), NAMES.index("gap")
VARIANTS = ("base", "C_cov002", "C_fixed", "R_gap_fixed")
LABEL = {"base": "C CoV 0.05 (base)", "C_cov002": "C CoV 0.02", "C_fixed": "C fixed",
         "R_gap_fixed": "R, gap fixed"}


def apply(name, U):
    V = U.copy()
    if name == "C_cov002":
        V[:, IC] *= 0.02 / 0.05
    elif name == "C_fixed":
        V[:, IC] = 0.0
    elif name == "R_gap_fixed":
        V[:, [IR, IG]] = 0.0
    return V


def margins(Y, kdet):
    return {b: 100 * (1 - np.exp(np.quantile(Y, norm.cdf(-b), axis=0)) / kdet) for b in BETAS}


def combined(tmp, say, out, n_draw=20_000, n_boot=300):
    """All variables pooled over the guideway samples of both loops, V/Vc = 0.8."""
    runs = [r for r in pt.RUNS if r[0] in ("", "tailIS")]
    packs = [np.load(results.path(tmp, "double_loop_pack", t)) for t, _ in runs]
    ref = np.load(results.path(tmp, "pooled_tail_mis_v080", "baseline_tailIS"))
    KDF = packs[0]["KDF"]
    rows = np.array([int(np.argmin(abs(KDF - x))) for x in ref["KDF"]])
    kdet = ref["kdet"]
    fac = np.vstack([p["factors"] for p in packs])
    which = np.concatenate([np.full(len(p["factors"]), i) for i, p in enumerate(packs)])
    w = pt.weights(fac, runs, which)
    n, nr = len(w), len(rows)
    x = np.linspace(np.log(0.15), np.log(1.02), 1921)                    # grid in ln(Kp / deterministic boundary), step 0.001
    F = np.empty((len(VARIANTS), n, nr, len(x)), np.float32)             # conditional distribution functions
    i = 0
    for r, p in enumerate(packs):
        coef = p["coef"]
        for g in range(len(p["g"])):
            U = np.random.default_rng((9000, 19000)[r] + int(p["g"][g])).standard_normal((n_draw, len(rl.VEHICLE)))
            for v, name in enumerate(VARIANTS):
                Y = np.sort(fa.predict_log(coef[g][:, rows], apply(name, U), rl.VEHICLE) - np.log(kdet), axis=0)
                for j in range(nr):
                    F[v, i, j] = np.searchsorted(Y[:, j], x, side="right") / n_draw
            i += 1
    rs = np.random.default_rng(12)
    cnt = [np.ones(n)] + [np.concatenate([np.bincount(rs.integers(0, m, m), minlength=m) for m in np.bincount(which)]) for _ in range(n_boot)]
    W = np.array(cnt) * w
    W /= W.sum(axis=1, keepdims=True)
    M = np.empty((len(VARIANTS), len(W), len(BETAS), nr))                # margins in per cent
    for v in range(len(VARIANTS)):
        for j in range(nr):
            for b, Fp in enumerate(W @ F[v, :, j].astype(float)):
                M[v, b, :, j] = 100 * (1 - np.exp(np.interp(norm.cdf(-np.array(BETAS)), Fp, x)))
    say("V/Vc 0p80, all variables pooled, both loops, %d rows, %d guideways x %d" % (nr, n, n_draw))
    say("   check: base against pooled_tail_mis, beta=2 and 3, largest difference %.2f and %.2f points; medians %.2f and %.2f there"
        % (*(np.abs(M[0, 0, b] - 100 * (1 - ref["est"][b] / kdet)).max() for b in (0, 1)), *(np.median(100 * (1 - ref["est"][b] / kdet)) for b in (0, 1))))
    out["both_0p80_KDF"] = ref["KDF"]
    for v, name in enumerate(VARIANTS):
        for b, beta in enumerate(BETAS):
            m, d = M[v, 0, b], M[v, 0, b] - M[0, 0, b]
            dm = np.median(M[v, 1:, b], axis=1) - np.median(M[0, 1:, b], axis=1)
            out["both_0p80_%s_b%d" % (name, beta)] = m
            say("   %-18s beta=%g margin %.1f-%.1f (median %.1f); change of the median %+.1f [%+.1f, %+.1f]; per row %+.1f to %+.1f (median %+.1f)"
                % (LABEL[name], beta, m.min(), m.max(), np.median(m), np.median(m) - np.median(M[0, 0, b]), *np.quantile(dm, [0.05, 0.95]),
                   d.min(), d.max(), np.median(d)))


def main(tmp):
    results.check_model()
    out, lines = {}, ["result set %r; %s" % (results.TAG, rl.vehicle_spec())]
    say = lambda s: (print(s), lines.append(s))  # noqa: E731

    # vehicle level, three speeds
    for tag, base in (("0p30", "frontier_vehicle_0p30"), ("0p80", "frontier_vehicle_v080"),
                      ("1p25", "frontier_vehicle_1p25")):
        fv = np.load(results.path(tmp, base))
        ok = fv["valid"]
        coef, kdet = fv["coef"][:, ok], fv["k_det"][ok]
        U = np.random.default_rng(7).standard_normal((4_000_000, len(rl.VEHICLE)))
        out["vehicle_%s_KDF" % tag] = fv["KDF"][ok]
        say("V/Vc %s, vehicle level, %d rows" % (tag, ok.sum()))
        for v in VARIANTS:
            V = apply(v, U)
            Y = np.vstack([fa.predict_log(coef, V[k:k + 400_000], rl.VEHICLE) for k in range(0, len(V), 400_000)])
            m = margins(Y, kdet)
            for b in BETAS:
                out["vehicle_%s_%s_b%d" % (tag, v, b)] = m[b]
                say("   %-18s beta=%g margin %.1f-%.1f (median %.1f)" % (LABEL[v], b, m[b].min(), m[b].max(),
                                                                         np.median(m[b])))
        del U

    # all variables pooled, V/Vc = 0.8
    pk = np.load(results.path(tmp, "double_loop_pack"))
    fv = np.load(results.path(tmp, "frontier_vehicle_v080"))
    if not np.allclose(pk["KDF"], fv["KDF"]):
        raise SystemExit("Kd rows of the double loop and of the vehicle-level frontier differ")
    valid = np.mean(pk["err"] < 0.01, axis=0) >= 0.95
    kdet = fv["k_det"][valid]
    Ys = {v: [] for v in VARIANTS}
    for i, g in enumerate(pk["g"]):
        U = np.random.default_rng(9000 + int(g)).standard_normal((20_000, len(rl.VEHICLE)))
        for v in VARIANTS:
            Ys[v].append(fa.predict_log(pk["coef"][i][:, valid], apply(v, U), rl.VEHICLE))
    out["pooled_0p80_KDF"] = pk["KDF"][valid]
    say("V/Vc 0p80, all variables pooled, plain loop, %d rows, %d guideways x 20000" % (valid.sum(), len(pk["g"])))
    for v in VARIANTS:
        m = margins(np.vstack(Ys[v]), kdet)
        for b in BETAS:
            out["pooled_0p80_%s_b%d" % (v, b)] = m[b]
            say("   %-18s beta=%g margin %.1f-%.1f (median %.1f)" % (LABEL[v], b, m[b].min(), m[b].max(),
                                                                     np.median(m[b])))

    del Ys
    combined(tmp, say, out)

    npz = results.path(tmp, "screen_vehicle_vars")
    np.savez(npz, variants=np.array(VARIANTS), betas=np.array(BETAS), vehicle_spec=rl.vehicle_spec(),
             m_half_width=rl.M_HALF_WIDTH, **out)
    with open(npz[:-4] + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("written", os.path.basename(npz), "and .txt")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
