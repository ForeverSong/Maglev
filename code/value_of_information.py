"""Value of identifying guideway properties after construction (V/Vc = 0.8, double loop).

Usage (from the code folder):  python value_of_information.py <results dir> [n_identified] [n_rest] [seed]
e.g.  python value_of_information.py ../results
No classifier runs.  Input: frontier_double_loop_v080[_TAG].npz (analyse_double_loop.py), which holds, for each of
the 200 guideway samples, the conditional quantiles q_b of Kp* at Phi(-b), b = 0..4, and the guideway factors.
Output: value_of_information_v080[_TAG].npz and .txt.  About one minute.

Question: if some guideway-level variables (support stiffness, damping, ...) are identified on the built line,
how large is the beta = 3 frontier that remains, i.e. the frontier pooled over the vehicle-level variables and the
guideway-level variables that are still unknown?

Emulator.  On each row, ln q_b (b = 0..4) is regressed on a full quadratic polynomial in the standardised logarithms
of the five guideway factors (21 terms, least squares over the 200 guideway samples).  The regression residual is not
attributed to any variable; it is resampled jointly over b from the 200 guideway samples and treated as unidentified,
which makes the remaining frontier conservative.  Each conditional distribution function is reconstructed from its
five quantiles exactly as in bootstrap_double_loop.py (beta interpolated linearly against ln Kp, linear extrapolation
outside), and the pooled distribution function is their mean.

Scenarios: identified set S = {}, {ks}, {ks, zeta}, {ks, zeta, rhoA}.  The identified variables take n_identified
stratified values from their prior distribution (perfect identification); the others are drawn n_rest times from
their prior.  S = {} must reproduce the pooled frontier of the double loop (check printed).  The case with all
guideway variables known is the conditional frontier itself and is taken directly from the data.
"""
import sys, os
import numpy as np
from scipy.stats import norm, qmc

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import reliability as rl
import summarize_results as sr

NAMES = [rv.name for rv in rl.GUIDEWAY]                   # ks, EI, rhoA, zeta, V
BETAS = np.arange(5.0)
SCENARIOS = [(), ("ks",), ("ks", "zeta"), ("ks", "zeta", "rhoA")]


def features(z, mu, sd):
    """Full quadratic polynomial in the standardised log factors, (n, 21)."""
    s = (z - mu) / sd
    cols = [np.ones(len(s))] + [s[:, i] for i in range(s.shape[1])]
    for i in range(s.shape[1]):
        for j in range(i, s.shape[1]):
            cols.append(s[:, i] * s[:, j])
    return np.column_stack(cols)


def pooled_quantile(lq, target_beta, ngrid=1200):
    """Pooled quantile at Phi(-target_beta) of the conditional distributions given by their log quantiles lq (n, 5),
    lq[:, b] = ln q_b, b = 0..4; reconstruction as in bootstrap_double_loop.pooled_from, vectorised."""
    lq = np.minimum.accumulate(lq, axis=1)                    # quantiles must decrease with beta
    xs = lq[:, ::-1]                                          # increasing: ln q_4 ... ln q_0
    bs = BETAS[::-1]                                          # 4 ... 0
    grid = np.linspace(xs.min() - 0.3, xs.max(), ngrid)
    seg = (grid[None, None, :] > xs[:, 1:4, None]).sum(axis=1)          # segment 0..3, end segments extrapolate
    x0 = np.take_along_axis(xs, seg, axis=1)
    x1 = np.take_along_axis(xs, seg + 1, axis=1)
    b0, b1 = bs[seg], bs[seg + 1]
    beta = b0 + (b1 - b0) / np.maximum(x1 - x0, 1e-12) * (grid[None, :] - x0)
    F = norm.cdf(-beta).mean(axis=0)
    return float(np.exp(np.interp(norm.cdf(-target_beta), F, grid)))


def prior_u(n, d, rs):
    """n stratified standard normal points in d dimensions (Latin hypercube)."""
    return norm.ppf(qmc.LatinHypercube(d=d, seed=rs).random(n))


def main(tmp, n_id=100, n_rest=1000, seed=11):
    D = np.load(results.path(tmp, "frontier_double_loop_v080"))
    f, kdet, _, _ = sr.vehicle(tmp, "0p80")
    assert np.allclose(D["KDF"], f["KDF"])
    cond, fac, KDF = D["cond"], D["factors"], D["KDF"]
    assert list(D["betas"]) == list(BETAS)
    rows = np.where(D["valid"].astype(bool))[0]
    z = np.log(fac)
    mu, sd = z.mean(axis=0), z.std(axis=0)
    X = features(z, mu, sd)
    rs = np.random.default_rng(seed)
    i3 = 3

    out = {"KDF": KDF[rows], "kdet": kdet[rows]}
    lines = ["value of identifying guideway variables, V/Vc = 0.8, result set '%s'; %d guideway samples, %d rows; "
             "n_identified %d, n_rest %d" % (results.TAG, len(fac), len(rows), n_id, n_rest)]

    # emulator fit and leave-one-out error
    coefs, resid, loo = [], [], []
    for j in rows:
        Y = np.log(cond[:, :, j])                             # (g, 5)
        A, *_ = np.linalg.lstsq(X, Y, rcond=None)
        E = Y - X @ A
        h = np.einsum("ij,ji->i", X, np.linalg.pinv(X))       # leverages
        coefs.append(A); resid.append(E); loo.append(np.sqrt(np.mean((E[:, i3] / (1 - h)) ** 2)))
        out.setdefault("r2_beta3", []).append(1 - E[:, i3].var() / Y[:, i3].var())
    loo = np.array(loo)
    r2 = np.array(out["r2_beta3"])
    lines.append("emulator ln q_3: R2 %.3f-%.3f (median %.3f); leave-one-out rms error %.1f-%.1f %% (median %.1f %%)"
                 % (r2.min(), r2.max(), np.median(r2), 100 * loo.min(), 100 * loo.max(), 100 * np.median(loo)))

    # check: reconstruction of the pooled frontier from the data, and from the emulator with nothing identified
    rec = np.array([pooled_quantile(np.log(cond[:, :, j]), 3.0) for j in rows])
    d_rec = rec / D["pooled"][i3, rows] - 1
    lines.append("check, pooled beta=3 from the 200 conditional quantiles vs double loop: %+.2f .. %+.2f %%"
                 % (100 * d_rec.min(), 100 * d_rec.max()))

    def remaining(jx, ident, u_id):
        """beta=3 frontier on row rows[jx] for each identified value u_id (n_id, |S|), pooled over the rest."""
        A, E = coefs[jx], resid[jx]
        free = [i for i, nm in enumerate(NAMES) if nm not in ident]
        idx = [NAMES.index(nm) for nm in ident]
        F = np.empty(len(u_id))
        for q, uu in enumerate(u_id):
            u = np.empty((n_rest, len(NAMES)))
            u[:, free] = rs.standard_normal((n_rest, len(free)))
            u[:, idx] = uu
            zz = np.column_stack([np.log(rl.GUIDEWAY[i].x_factor(u[:, i])) for i in range(len(NAMES))])
            lq = features(zz, mu, sd) @ A + E[rs.integers(0, len(E), n_rest)]
            F[q] = pooled_quantile(lq, 3.0)
        return F

    k = kdet[rows]
    m_pool = 1 - D["pooled"][i3, rows] / k
    lines.append("pooled beta=3 margin (double loop), nothing identified: %s" % sr.rng_(m_pool))
    for S in SCENARIOS:
        u_id = prior_u(n_id, len(S), rs) if S else np.zeros((1, 0))
        F = np.array([remaining(jx, S, u_id) for jx in range(len(rows))])      # (rows, n_id)
        m_med = 1 - np.median(F, axis=1) / k                                   # typical identified line
        m_exp = 1 - F.mean(axis=1) / k                                         # expected admissible gain
        gain = F.mean(axis=1) / D["pooled"][i3, rows] - 1
        key = "S_" + ("none" if not S else "_".join(S))
        out[key] = F
        lines.append("identified %-18s margin, median line: %s; expected-gain margin: %s; expected gain over pooled "
                     "frontier: %s" % ("{" + ", ".join(S) + "}", sr.rng_(m_med), sr.rng_(m_exp), sr.rng_(gain)))
    q50 = np.median(cond[:, i3, rows], axis=0)
    lines.append("all guideway variables known (conditional frontier, data): margin, median guideway %s; "
                 "expected-gain margin %s" % (sr.rng_(1 - q50 / k), sr.rng_(1 - cond[:, i3, rows].mean(axis=0) / k)))
    up = KDF[rows] >= 4.8e5
    for S in SCENARIOS[1:3]:
        F = out["S_" + "_".join(S)]
        lines.append("  upper branch (Kd >= 4.8e5, %d rows), identified {%s}: margin, median line %s"
                     % (up.sum(), ", ".join(S), sr.rng_((1 - np.median(F, axis=1) / k)[up])))
    np.savez(results.path(tmp, "value_of_information_v080"), **{a: np.asarray(b) for a, b in out.items()},
             loo=loo, check_rec=d_rec)
    txt = results.path(tmp, "value_of_information_v080").replace(".npz", ".txt")
    with open(txt, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], *(int(x) for x in a[2:5]))
