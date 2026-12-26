"""Frontiers updated with imperfect measurements on the built line (V/Vc = 0.8, 0.3, 1.25).

Usage (from the code folder):  python measurement_update.py <results dir> [n_proc] [cases]
e.g.  python measurement_update.py ../results 8 v080,v030,v125
No classifier runs.  About six minutes for the three speeds with 8 processes.

Commissioning test of a line, three observables with independent lognormal errors:
  d  static deflection at a support under a known load placed there        (infinite beam on discrete springs)
  f  first natural frequency, all supports in phase                        (closed-form frequency equation of one span)
  x  damping ratio of this mode, omega_0 * zeta / 2                        (exact for the complex stiffnesses of the model)
Both d * ks and f**2 * rhoA * L / ks depend only on kappa = ks L**3 / EI, so that they are tabulated once.

Bayesian updating.  A line is a draw of the five guideway factors, its record is the three observables of this draw times a
random error.  The posterior of the factors is sampled by importance sampling around its most probable point.  Each sample
carries the conditional quantiles of Kp* given by the emulator of value_of_information_mis.py (600 guideway samples; its
residual is resampled and stays unknown: all residuals are drawn equally often and weighted by their probabilities, so that
rare large ones are represented), and the weighted mean of the conditional distribution functions is the predictive
distribution of Kp* for this line; its quantile at Phi(-3) is the updated frontier.  Repeating this for N_LINE lines gives
the outcome expected before the test (preposterior analysis).  All scenarios use the same lines and the same error variates.

Checks: large errors must return the frontier without measurement; small errors of ks and zeta the exact identification of
value_of_information_mis.py; and the true failure probability at the updated frontier, averaged over many lines, must
be Phi(-3), because the lines are drawn from the prior.
Output: measurement_update_<case>[_TAG].npz and .txt.
"""
import sys, os, itertools
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import norm, qmc

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import reliability as rl
import summarize_results as sr
import pooled_tail_mis as pt
import value_of_information_mis as vm

EI, RHOA, KS, L, ZETA = 2.5e10, 1400.0, 4.48e8, 16.0, 7e-4            # Table 1
ERR = {"d": 0.05, "f": 0.02, "x": 0.20}                               # coefficients of variation of the measurement errors
N_POST, N_PRIOR, N_LINE, N_CAL = 2048, 2 ** 15, 200, 10    # posterior samples per line, samples without measurement, lines, calibration blocks
INF = np.inf


def scen(d=INF, f=INF, x=INF, k=INF, z=INF):
    """Errors of (d, f, x, ks, zeta); inf: not measured.  ks and zeta measured directly serve the checks only."""
    return (d, f, x, k, z)


SC = {"none": scen(), "d": scen(ERR["d"]), "f": scen(f=ERR["f"]), "x": scen(x=ERR["x"]), "df": scen(ERR["d"], ERR["f"]),
      "dx": scen(ERR["d"], x=ERR["x"]), "fx": scen(f=ERR["f"], x=ERR["x"]), "dfx": scen(ERR["d"], ERR["f"], ERR["x"])}
SCALES = (0.25, 0.5, 2.0, 4.0)
SC.update({"dfx*%g" % s: scen(s * ERR["d"], s * ERR["f"], s * ERR["x"]) for s in SCALES})
SC.update({"check ks": scen(k=0.01), "check ks,zeta": scen(k=0.01, z=0.03), "check wide": scen(5.0, 5.0, 5.0)})


def frequency_factor(kappa):
    """omega_0**2 * rhoA * L / ks of the mode with all supports in phase: 32 a**3 sin a / kappa = cos a + sin a coth a."""
    a = brentq(lambda s: 32 * s ** 3 * np.sin(s) / kappa - np.cos(s) - np.sin(s) / np.tanh(s), 1e-3, np.pi - 1e-6)
    return 16 * a ** 4 / kappa


def deflection_factor(kappa, n=40):
    """ks * deflection at a loaded support of a beam on 2n+1 springs (unit span and bending stiffness, spring kappa)."""
    m = 2 * n + 1
    K = np.zeros((2 * m, 2 * m))
    ke = np.array([[12, 6, -12, 6], [6, 4, -6, 2], [-12, -6, 12, -6], [6, 2, -6, 4]], float)
    for i in range(m - 1):
        K[2 * i:2 * i + 4, 2 * i:2 * i + 4] += ke
    K[np.arange(0, 2 * m, 2), np.arange(0, 2 * m, 2)] += kappa
    b = np.zeros(2 * m)
    b[2 * n] = 1.0
    return kappa * np.linalg.solve(K, b)[2 * n]


KAP = np.exp(np.linspace(np.log(2.0), np.log(2000.0), 160))
LGF, LGD = np.log([frequency_factor(k) for k in KAP]), np.log([deflection_factor(k) for k in KAP])


def observables(fac):
    """ln of (d, f, x, ks, zeta) for guideway factors fac (n, 5) in the order ks, EI, rhoA, zeta, V."""
    ks, ei, ra, ze = KS * fac[:, 0], EI * fac[:, 1], RHOA * fac[:, 2], ZETA * fac[:, 3]
    lk = np.log(ks * L ** 3 / ei)
    lw = 0.5 * (np.interp(lk, np.log(KAP), LGF) + np.log(ks / (ra * L)))
    return np.column_stack([np.interp(lk, np.log(KAP), LGD) - np.log(ks), lw, lw + np.log(ze / 2), np.log(ks), np.log(ze)])


def factors(u):
    return np.column_stack([rl.GUIDEWAY[i].x_factor(u[:, i]) for i in range(len(vm.NAMES))])


def features3(z, mu, sd):
    """vm.features of degree 3, built from the lower-degree columns; its first 21 columns are those of degree 2."""
    s = (z - mu) / sd
    X, at = [np.ones(len(s))], {(): 0}
    for d in (1, 2, 3):
        for c in itertools.combinations_with_replacement(range(5), d):
            at[c] = len(X)
            X.append(X[at[c[:-1]]] * s[:, c[-1]])
    return np.column_stack(X)


def cdf(lq, x):
    """Distribution functions (m, s, g) at x (m, g) from log quantiles lq (m, s, 5) at beta = 0..4: beta linear in ln Kp, extrapolated
    outside, as in value_of_information.pooled_quantile."""
    xs = np.minimum.accumulate(lq, axis=-1)[..., ::-1].astype(np.float32)
    x = x[:, None, :].astype(np.float32)
    for q in range(4):                                       # segments between beta = 4, 3, 2, 1, 0; the end segments extrapolate
        x0, x1 = xs[..., q, None], xs[..., q + 1, None]
        v = (4 - q) - (x - x0) / np.maximum(x1 - x0, np.float32(1e-6))
        be = v if q == 0 else np.where(x > x0, v, be)
    return ndtr(-be)


def solve(lq, p, lo, hi, b=3.0):
    """ln of the quantile at Phi(-b) of the weighted mixtures: three nested grids, beta interpolated against ln Kp."""
    m = len(lq)
    a, c = np.full(m, lo), np.full(m, hi)
    for n in (9, 5, 4):
        g = np.linspace(a, c, n, axis=1)
        be = -ndtri(np.clip(np.matmul(p[:, None, :], cdf(lq, g).astype(float))[:, 0, :], 1e-300, 1 - 1e-13))      # decreasing along the grid
        i = np.clip((be > b).sum(axis=1) - 1, 0, n - 2)
        r = np.arange(m)
        a, c, ba, bc = g[r, i], g[r, i + 1], be[r, i], be[r, i + 1]
    return a + (c - a) * np.clip((ba - b) / np.maximum(ba - bc, 1e-12), 0, 1)


def posterior(rec, err, xi):
    """Samples u (m, s, 5) and weights (m, s) of the guideway variables in standard normal space given the records rec (m, 5):
    Gauss-Newton for the most probable point, then importance sampling from a widened Gaussian (xi: standard normal points)."""
    m, on = len(rec), np.isfinite(err)
    if not on.any():
        return np.broadcast_to(xi, (m,) + xi.shape), np.full((m, len(xi)), 1.0 / len(xi)), np.full(m, float(len(xi)))
    u, iR = np.zeros((m, 5)), 1 / err[on] ** 2
    for _ in range(12):
        h = observables(factors(u))[:, on]
        J = np.stack([(observables(factors(u + 1e-4 * e))[:, on] - h) / 1e-4 for e in np.eye(5)], axis=2)       # (m, obs, 5)
        H = np.eye(5) + np.einsum("moi,o,moj->mij", J, iR, J)
        u = np.linalg.solve(H, np.einsum("moi,o,mo->mi", J, iR, rec[:, on] - h + np.einsum("moi,mi->mo", J, u))[..., None])[..., 0]
        u = np.clip(u, -6, 6)
    S = 1.25 * np.linalg.cholesky(np.linalg.inv(H))
    v = u[:, None, :] + np.einsum("mij,sj->msi", S, xi)
    lw = 0.5 * (xi ** 2).sum(axis=1)[None] - 0.5 * (v ** 2).sum(axis=2)
    o = observables(factors(v.reshape(-1, 5)))[:, on].reshape(m, len(xi), -1)
    lw -= 0.5 * (((rec[:, None, on] - o) / err[on]) ** 2).sum(axis=2)
    w = np.exp(lw - lw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    return v, w, 1 / (w ** 2).sum(axis=1)


def update_task(a):
    """Updated frontiers (rows, lines) for a block of records of one scenario."""
    rec, err, emu, xi, res_u = a
    v, w, ess = posterior(rec, err, xi)
    X, out = features3(np.log(factors(v.reshape(-1, 5))), emu[0][3], emu[0][4]), []              # mu, sd are the same on all rows
    for A, E, deg, mu, sd, p, lo, hi in emu:
        i = (res_u * len(E)).astype(int)
        lq = X[:, :len(A)] @ A + np.tile(E[i], (len(rec), 1))
        wr = w * p[i]
        out.append(np.exp(solve(lq.reshape(len(rec), len(xi), 5), wr / wr.sum(axis=1, keepdims=True), lo, hi)))
    return np.array(out), ess


def calibration_task(a):
    """True failure probability at the updated frontier for lines drawn from the prior (one row, one scenario)."""
    e, xi, res_u, seed, err, n_line = a
    rs = np.random.default_rng(seed)
    A, E, deg, mu, sd, p = e[:6]
    ft = factors(rs.standard_normal((n_line, 5)))
    i = rs.integers(0, len(E), n_line)                       # residual of the line, with the weight p[i] * len(E)
    lq_t = vm.features(np.log(ft), mu, sd, deg) @ A + E[i]
    rec = observables(ft) + rs.standard_normal((n_line, 5)) * np.where(np.isfinite(err), err, 0)
    x = np.log(np.concatenate([update_task((rec[s:s + 20], err, [e], xi, res_u))[0][0] for s in range(0, n_line, 20)]))
    return cdf(lq_t[:, None, :], x[:, None])[:, 0, 0] * p[i] * len(E)


def main(tmp, n_proc=8, case="v080"):
    KDF, rows, P, _, tasks, _ = vm.load(tmp, case)
    kd, k, est = KDF[rows], P["kdet"], P["est"][1]
    emu = []
    for z, Y, w, mu, sd, _ in tasks:
        fits = [vm.fit(z, Y, w, mu, sd, d) for d in (2, 3)]
        d = int(np.argmin([f[2] for f in fits]))
        emu.append((fits[d][0], fits[d][1], d + 2, mu, sd, w / w.sum(), Y.min() - 1.0, Y.max() + 0.2))
    q = np.clip(qmc.Sobol(6, seed=7).random(N_PRIOR), 1e-9, 1 - 1e-9)               # five factors and the emulator residual
    xi, res_u = norm.ppf(q[:, :5]), q[:, 5]
    ft = factors(norm.ppf(qmc.LatinHypercube(d=5, seed=11).random(N_LINE)))
    eps, ot = norm.ppf(qmc.LatinHypercube(d=5, seed=12).random(N_LINE)), observables(ft)
    errs = [np.array(SC[s]) for s in SC]
    recs = [ot + eps * np.where(np.isfinite(e), e, 0) for e in errs]
    cal_rows = [int(x) for x in np.linspace(0, len(rows) - 1, 4).round()]
    i_all, blocks = list(SC).index("dfx"), np.array_split(np.arange(N_LINE), N_LINE // 20)
    with Pool(n_proc) as pool:
        cal_ = pool.map_async(calibration_task, [(emu[r], xi[:N_POST], res_u[:N_POST], 100 + 50 * r + b, errs[i_all], 2000) for r in cal_rows for b in range(N_CAL)], chunksize=1)
        res = pool.map(update_task, [(rec[b], e, emu, xi[:N_POST], res_u[:N_POST]) for rec, e in zip(recs[1:], errs[1:]) for b in blocks], chunksize=1)
        f0 = pool.map(update_task, [(recs[0][:1], errs[0], [e], xi, res_u) for e in emu], chunksize=1)
        cal = np.array(cal_.get()).reshape(len(cal_rows), -1)
    prior = np.array([float(x[0][0, 0]) for x in f0])
    F = np.concatenate([np.tile(prior[:, None], N_LINE)] + [r[0] for r in res], axis=1).reshape(len(rows), len(SC), N_LINE)
    ess = np.concatenate([np.full(N_LINE, float(N_PRIOR))] + [r[1] for r in res]).reshape(len(SC), N_LINE)
    o1 = np.exp(observables(np.ones((1, 5))))[0]
    lines = ["frontiers updated with measurements, V/Vc = %g, result set '%s'; %d rows, %d posterior samples per line, %d lines; errors (CoV): deflection %g, frequency %g, damping %g"
             % (pt.CASES[case][1], results.TAG, len(rows), N_POST, N_LINE, ERR["d"], ERR["f"], ERR["x"]),
             "nominal line: first natural frequency %.1f Hz, damping ratio %.3f, support deflection times ks %.3f" % (o1[1] / 2 / np.pi, o1[2], o1[0] * KS),
             "without measurement: margin %s; against the pooled frontier by importance sampling %+.1f .. %+.1f %%"
             % (sr.rng_(1 - prior / k), 100 * (prior / est - 1).min(), 100 * (prior / est - 1).max())]
    out = {"KDF": kd, "kdet": k, "est": est, "scenarios": np.array(list(SC)), "errors": np.array(errs), "F": F, "factors": ft, "ess": ess, "calibration": cal}
    groups = [("below tip", kd < 4.8e5), ("upper branch", kd >= 4.8e5)] if case == "v080" else []
    for i, s in enumerate(SC):
        f = F[:, i, :]
        m = 1 - np.median(f, axis=1) / k
        t = "%-14s median line: margin %s" % (s, sr.rng_(m)) + "".join("; %s %.1f" % (g, 100 * np.median(m[sel])) for g, sel in groups)
        lines.append(t + "; expected gain %s; 5-95 %% of the lines (median row) %.1f to %.1f; share of lines with a frontier below the one without measurement %s; effective samples min %.0f, median %.0f"
                     % (sr.rng_(f.mean(axis=1) / prior - 1), 100 * np.median(1 - np.quantile(f, 0.95, axis=1) / k), 100 * np.median(1 - np.quantile(f, 0.05, axis=1) / k),
                        sr.rng_((f < prior[:, None]).mean(axis=1)), ess[i].min(), np.median(ess[i])))
    for r, x in zip(cal_rows, cal):
        lines.append("calibration, all three measured, Kd %.2fe5: mean true Pf at the updated frontier %.2e +- %.1e (target %.2e), %d lines"
                     % (kd[r] / 1e5, x.mean(), x.std() / np.sqrt(len(x)), norm.cdf(-3), len(x)))
    np.savez(results.path(tmp, "measurement_update_" + case), **out)
    with open(results.path(tmp, "measurement_update_" + case).replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    a = sys.argv
    for c_ in (a[3].split(",") if len(a) > 3 else ["v080", "v030", "v125"]):
        main(a[1], int(a[2]) if len(a) > 2 else 8, c_)
