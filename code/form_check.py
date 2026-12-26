"""FORM on the existing vehicle-level surrogates, compared with sampling of the same surrogates.

Usage:  python form_check.py <results dir>

No classifier evaluations.  The quadratic surrogates of ln Kp* fitted on the nominal guideway
(frontier_vehicle_*_M075.npz) are the limit state, g(u) = ln Kp*(u) - ln Kp, in the standard normal space of the
vehicle-level variables (M uniform, C normal, R uniform, gap normal).  Because both methods use the same
surrogate, the comparison isolates the error of the first-order approximation.

For every valid row and beta = 2, 3, 4:
  MC        quantile of ln Kp* at Phi(-beta) from 4e6 surrogate samples (seed 7, as screen_vehicle_vars.py)
  FORM      inverse FORM: smallest ln Kp* on the sphere |u| = beta (dense search over 50 000 directions and
            local refinement), i.e. the gain whose FORM index is beta; design point u*, alpha = u*/beta
  beta_MC   sampling reliability index of the FORM frontier, -Phi^-1(Pr[Kp* <= Kp_FORM])
  beta_FORM FORM index of the MC frontier gain: radius at which the smallest ln Kp* on the sphere equals it
  HL-RF     Hasofer-Lind-Rackwitz-Fiessler iteration at the MC frontier gain, started at u = 0;
            converged or not (|du| < 1e-5 and |g| < 1e-6 within 200 iterations), and whether it reached the
            global design point (|beta_HLRF - beta_FORM| < 0.01)
  iHL-RF    the same with an Armijo line search on the merit function (improved HL-RF), within 500 iterations
Margins are 1 - frontier / deterministic boundary, in per cent.

Output: form_check_<tag>.npz and .txt in the results dir (tag from results.py).  About 2-5 min on one core.
"""
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import frontier_analysis as fa  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402

RVS = rl.VEHICLE
NAMES = [rv.name for rv in RVS]
NV = len(RVS)
BETAS = (2.0, 3.0, 4.0)
SPEEDS = (("0p30", "frontier_vehicle_0p30"), ("0p80", "frontier_vehicle_v080"), ("1p25", "frontier_vehicle_1p25"))
N_MC, CHUNK, ROWS_PER_GROUP = 4_000_000, 400_000, 12

_rng = np.random.default_rng(11)
DIRS = _rng.standard_normal((50_000, NV))
DIRS = np.vstack([DIRS / np.linalg.norm(DIRS, axis=1, keepdims=True), np.eye(NV), -np.eye(NV)])


def h(c, U):
    """ln Kp* from the surrogate column c at the points U (n x NV)."""
    return fa.predict_log(c[:, None], np.atleast_2d(U), RVS)[:, 0]


def sphere_min(c, r, nref=4):
    """Local minima of ln Kp* on the sphere |u| = r, sorted; the first is the global one."""
    vals = h(c, r * DIRS)
    starts = []
    for i in np.argsort(vals):
        if all(DIRS[i] @ DIRS[j] < 0.95 for j in starts):
            starts.append(i)
        if len(starts) == nref:
            break
    found = []
    for i in starts:
        def f(v):
            return h(c, r * v / np.linalg.norm(v))[0]
        res = minimize(f, DIRS[i], method="BFGS", options=dict(gtol=1e-10, maxiter=500))
        v = res.x / np.linalg.norm(res.x)
        found.append((min(res.fun, vals[i]), r * v if res.fun <= vals[i] else r * DIRS[i]))
    found.sort(key=lambda t: t[0])
    loc = []
    for fv, u in found:
        if all(np.dot(u, w) / r ** 2 < 0.99 for _, w in loc):
            loc.append((fv, u))
    return loc


def form_index(c, y, rmax=8.0):
    """FORM reliability index of the gain exp(y): radius at which min over the sphere of ln Kp* equals y."""
    m = lambda r: sphere_min(c, r, nref=2)[0][0] - y  # noqa: E731
    if m(1e-6) <= 0:
        return 0.0
    if m(rmax) > 0:
        return np.inf
    return brentq(m, 1e-6, rmax, xtol=1e-5)


def grad(c, u, eps=1e-6):
    g = np.empty(NV)
    for i in range(NV):
        e = np.zeros(NV)
        e[i] = eps
        g[i] = (h(c, u + e)[0] - h(c, u - e)[0]) / (2 * eps)
    return g


def hlrf(c, y, maxit=200, tol=1e-5, gtol=1e-6, line_search=False):
    """HL-RF iteration for g(u) = ln Kp*(u) - y from u = 0; returns (converged, beta, iterations).

    line_search=False: the standard iteration (full step).  line_search=True: improved HL-RF (iHL-RF), the same
    search direction with an Armijo step on the merit function |u|^2/2 + c |g|, c > |u| / |grad g|.
    """
    u = np.zeros(NV)
    for k in range(1, maxit + 1):
        g, dg = h(c, u)[0] - y, grad(c, u)
        d = (dg @ u - g) * dg / (dg @ dg) - u
        lam = 1.0
        if line_search:
            cm = 2 * np.linalg.norm(u) / np.linalg.norm(dg) + 10.0
            merit = lambda v: 0.5 * v @ v + cm * abs(h(c, v)[0] - y)  # noqa: E731
            m0 = merit(u)
            while merit(u + lam * d) > m0 - 1e-4 * lam * (d @ d) and lam > 1e-6:
                lam *= 0.5
        un = u + lam * d
        if np.linalg.norm(un - u) < tol and abs(h(c, un)[0] - y) < gtol:
            return True, float(np.linalg.norm(un)), k
        u = un
    return False, float(np.linalg.norm(u)), maxit


def summary(x):
    x = np.asarray(x, float)
    return "%.2f to %.2f (median %.2f)" % (np.nanmin(x), np.nanmax(x), np.nanmedian(x))


def main(tmp):
    results.check_model()
    t0 = time.time()
    lines = ["result set %r; %s" % (results.TAG, rl.vehicle_spec()),
             "FORM on the vehicle-level surrogates (nominal guideway) against 4e6 samples of the same surrogates"]
    say = lambda s: (print(s, flush=True), lines.append(s))  # noqa: E731
    out = {}
    for tag, base in SPEEDS:
        fv = np.load(results.path(tmp, base))
        ok = np.flatnonzero(fv["valid"])
        coef, kdet, kdf = fv["coef"][:, ok], fv["k_det"][ok], fv["KDF"][ok]
        nr, nb = len(ok), len(BETAS)
        y_mc = np.full((nb, nr), np.nan)
        y_form = np.full((nb, nr), np.nan)
        b_mc_at_form = np.full((nb, nr), np.nan)
        b_form_at_mc = np.full((nb, nr), np.nan)
        hl_conv = np.zeros((nb, nr), bool)
        hl_beta = np.full((nb, nr), np.nan)
        ih_conv = np.zeros((nb, nr), bool)
        ih_beta = np.full((nb, nr), np.nan)
        alpha = np.full((nb, nr, NV), np.nan)
        n_local = np.zeros((nb, nr), int)
        gap_local = np.full((nb, nr), np.nan)

        # sampling of the surrogate, rows in groups (memory)
        for g0 in range(0, nr, ROWS_PER_GROUP):
            cols = slice(g0, min(nr, g0 + ROWS_PER_GROUP))
            U = np.random.default_rng(7).standard_normal((N_MC, NV))
            Y = np.vstack([fa.predict_log(coef[:, cols], U[k:k + CHUNK], RVS) for k in range(0, N_MC, CHUNK)])
            del U
            for jj, j in enumerate(range(cols.start, cols.stop)):
                Yj = np.sort(Y[:, jj])
                for ib, b in enumerate(BETAS):
                    y_mc[ib, j] = np.quantile(Yj, norm.cdf(-b))
                    loc = sphere_min(coef[:, j], b)
                    y_form[ib, j], ustar = loc[0]
                    alpha[ib, j] = ustar / b
                    n_local[ib, j] = len(loc)
                    if len(loc) > 1:
                        gap_local[ib, j] = loc[1][0] - loc[0][0]
                    pf = np.searchsorted(Yj, y_form[ib, j], side="right") / N_MC
                    b_mc_at_form[ib, j] = -norm.ppf(pf) if pf > 0 else np.inf
                    b_form_at_mc[ib, j] = form_index(coef[:, j], y_mc[ib, j])
                    hl_conv[ib, j], hl_beta[ib, j], _ = hlrf(coef[:, j], y_mc[ib, j])
                    ih_conv[ib, j], ih_beta[ib, j], _ = hlrf(coef[:, j], y_mc[ib, j], maxit=500, line_search=True)
            del Y
        m_mc = 100 * (1 - np.exp(y_mc) / kdet)
        m_form = 100 * (1 - np.exp(y_form) / kdet)
        dom = np.argmax(alpha ** 2, axis=2)
        wrong = hl_conv & (np.abs(hl_beta - b_form_at_mc) > 0.01)
        ih_wrong = ih_conv & (np.abs(ih_beta - b_form_at_mc) > 0.01)

        say("")
        say("V/Vc %s: %d valid rows" % (tag, nr))
        for ib, b in enumerate(BETAS):
            say("  beta = %g" % b)
            say("    margin MC     %s" % summary(m_mc[ib]))
            say("    margin FORM   %s" % summary(m_form[ib]))
            say("    FORM - MC margin (points)  %s" % summary(m_form[ib] - m_mc[ib]))
            say("    beta_MC of the FORM frontier  %s" % summary(b_mc_at_form[ib]))
            say("    beta_FORM of the MC frontier  %s" % summary(b_form_at_mc[ib]))
            say("    HL-RF at the MC frontier: not converged on %d rows, converged to a non-global point on %d"
                % ((~hl_conv[ib]).sum(), wrong[ib].sum()))
            say("    iHL-RF (line search):     not converged on %d rows, converged to a non-global point on %d"
                % ((~ih_conv[ib]).sum(), ih_wrong[ib].sum()))
            say("    dominant variable of the design point: " +
                ", ".join("%s %d" % (NAMES[i], (dom[ib] == i).sum()) for i in range(NV)))
            say("    alpha^2 median: " + ", ".join("%s %.2f" % (NAMES[i], np.median(alpha[ib, :, i] ** 2))
                                                     for i in range(NV)))
            say("    rows with a second local minimum on the sphere: %d (within 1e-3 in ln Kp: %d)"
                % ((n_local[ib] > 1).sum(), np.sum(gap_local[ib] < 1e-3)))
        sw = dom[0] != dom[-1]
        say("  dominant variable changes between beta=2 and 4 on %d rows" % sw.sum())
        say("  per row: Kd [1e5 V s/m]; margin MC / FORM at beta 2, 3, 4; beta_MC(FORM frontier) at 2, 3, 4; "
            "dominant variable at 2, 3, 4; HL-RF converged at 2, 3, 4")
        for j in range(nr):
            say("   %5.2f  %5.1f/%5.1f %5.1f/%5.1f %5.1f/%5.1f   %4.2f %4.2f %4.2f   %-3s %-3s %-3s  %s"
                % ((kdf[j] / 1e5,) + tuple(v for ib in range(nb) for v in (m_mc[ib, j], m_form[ib, j]))
                   + tuple(b_mc_at_form[:, j]) + tuple(NAMES[d] for d in dom[:, j])
                   + ("".join("y" if c else "n" for c in hl_conv[:, j]),)))
        for k, v in dict(KDF=kdf, k_det=kdet, y_mc=y_mc, y_form=y_form, m_mc=m_mc, m_form=m_form,
                         b_mc_at_form=b_mc_at_form, b_form_at_mc=b_form_at_mc, hl_conv=hl_conv, hl_beta=hl_beta,
                         ih_conv=ih_conv, ih_beta=ih_beta,
                         alpha=alpha, n_local=n_local, gap_local=gap_local).items():
            out["%s_%s" % (tag, k)] = v
        print("  (%.0f s)" % (time.time() - t0), flush=True)

    say("")
    say("elapsed %.0f s" % (time.time() - t0))
    npz = results.path(tmp, "form_check")
    np.savez(npz, betas=np.array(BETAS), names=np.array(NAMES), vehicle_spec=rl.vehicle_spec(),
             m_half_width=rl.M_HALF_WIDTH, **out)
    with open(npz[:-4] + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("written", os.path.basename(npz), "and .txt")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
