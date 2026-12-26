"""Convergence of the direct Monte Carlo simulation with the number of vehicle-level samples (V/Vc = 0.8, nominal guideway).

Usage (from the code folder):   python make_fig_mc_convergence.py [results dir] [figure folder]        about 10 s, no classifier calls

Uses stored classifier results only:
  tail_check_v080_*_n8000.npz    boundary position of 1e5 directly classified samples on three Kd rows (tail_check.py)
  mechanism_map_v080_*.npz       failure counts of 2000 samples on the 56 x 140 gain grid (run_mechanism_map.py, Fig. 6)
  frontier_vehicle_v080_*.npz    surrogates of the boundary position (run_speed_frontier.py), sampled 1e6 times as a reference
  mc_v080_table2_*.npz           2000 samples stored one by one on the 16 x 12 gain grid (run_mc.py), for the mechanism shares
(a) failure probability of three gain pairs against the number of samples; band: 95 % range of a binomial estimate
(b) root-mean-square error over the gain pairs with 0.001 < Pf < 0.999 of each row, from disjoint blocks; line: binomial theory
(c) deviation of the map of Fig. 6 from the reference on the rows with a surrogate; band: 95 % range for 2000 samples
Output: <figure folder>/fig_mc_convergence.pdf and <results>/mc_convergence_<TAG>.txt
"""
import os
import sys

import matplotlib
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
from scipy.stats import binom

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import figstyle as fs  # noqa: E402
import frontier_analysis as fa  # noqa: E402
import reliability as rl  # noqa: E402
import results  # noqa: E402

BLOCKS = np.array([100, 200, 500, 1000, 2000, 5000, 10000])
TARGET = (0.1, 0.3, 0.5)                                    # approximate Pf of the gain pairs of panel (a), one per row
COL = ("#1f5fa0", "#ec8a3c", "#9c3a12")
N_REF = 1_000_000


def main(tmp, figdir):
    import matplotlib.pyplot as plt
    L = []
    d = np.load(os.path.join(tmp, "tail_check_v080_%s_n8000.npz" % results.TAG))
    X, rows = d["direct"].astype(float), d["rows"]
    m = np.load(results.path(tmp, "mechanism_map_v080"))
    KP, KD, n = m["Kp"], m["Kd"], int(m["n"])
    P = m["n_fail"] / n

    fig = plt.figure(figsize=(fs.TEXT_WIDTH, 2.05))
    gs = fig.add_gridspec(1, 3, left=0.075, right=0.995, bottom=0.31, top=0.90, wspace=0.50)
    ax, bx, cx = (fig.add_subplot(gs[0, k]) for k in range(3))

    # (a) running estimate, first samples of each row
    N = np.unique(np.round(np.logspace(np.log10(50), 5, 160)).astype(int))
    for j in range(3):
        ref = (X[:, j, None] <= KP).mean(axis=0)
        i = int(np.argmin(np.abs(ref - TARGET[j])))
        est = np.cumsum(X[:, j] <= KP[i])[N - 1] / N
        s = 1.96 * np.sqrt(ref[i] * (1 - ref[i]) / N)
        ax.fill_between(N, ref[i] - s, ref[i] + s, color=fs.lighter(COL[j], 0.72), lw=0, zorder=1)
        ax.plot(N, est, color=COL[j], lw=1.1, zorder=3)
        L.append("(a) Kd=%.2g, Kp=%.3g: reference Pf %.4f (1e5 samples), first 2000 samples %.4f, map %.4f"
                 % (rows[j], KP[i], ref[i], (X[:2000, j] <= KP[i]).mean(), P[int(np.argmin(np.abs(KD - rows[j]))), i]))
    ax.set_ylim(0, 0.75)
    ax.set_ylabel(r"$P_\mathrm{f}$")

    # (b) error against the number of samples
    for j in range(3):
        ref = (X[:, j, None] <= KP).mean(axis=0)
        t = (ref > 1e-3) & (ref < 1 - 1e-3)
        e = []
        for q in BLOCKS:
            B = X[:len(X) // q * q, j].reshape(-1, q)
            E = (B[:, :, None] <= KP[t]).mean(axis=1) - ref[t]
            e.append(np.sqrt((E ** 2).mean()))
            if q == n:
                L.append("(b) Kd=%.2g: %d gain pairs, %d blocks of %d: rms error %.4f, binomial %.4f, mean largest error of a row %.4f"
                         % (rows[j], t.sum(), len(B), q, e[-1], np.sqrt((ref[t] * (1 - ref[t])).mean() / q), np.abs(E).max(axis=1).mean()))
        fs.spheres(bx, BLOCKS, e, COL[j], s=13, zorder=4)
        th = np.sqrt((ref[t] * (1 - ref[t])).mean())
        if j == 0:
            bx.plot(BLOCKS, th / np.sqrt(BLOCKS), color="#444444", lw=0.9, zorder=2)
        i = int(np.argmin(np.abs(KD - rows[j])))
        L.append("    map row against the 1e5 samples: largest difference %.4f" % np.abs(P[i] - ref).max())
    bx.set_yscale("log")
    bx.set_ylim(2e-3, 6e-2)
    bx.set_yticks([0.003, 0.01, 0.03], ["0.003", "0.01", "0.03"])
    bx.yaxis.set_minor_formatter(NullFormatter())
    fs.inline(bx, 130, 0.0088, r"$\propto n^{-1/2}$", color="#444444", size=8)
    bx.set_ylabel("rms error")
    for a in (ax, bx):
        a.set_xscale("log")
        a.axvline(n, color="#666666", lw=0.8, ls=(0, (1, 1.4)), zorder=1.5)
        a.set_xlabel(r"Number of samples $n$")
    ax.set_xlim(50, 1e5)
    ax.set_xticks([1e2, 1e3, 1e4, 1e5])
    bx.set_xlim(70, 1.6e4)
    fs.inline(ax, 2300, 0.69, "$n=2000$", size=7, color="#444444")

    # (c) whole map against the surrogates (1e6 samples)
    fv = np.load(results.path(tmp, "frontier_vehicle_v080"))
    v = fv["valid"].astype(bool)
    Y = fa.sample(fv["coef"][:, v], rl.VEHICLE, N_REF, seed=11)
    R, Q, rw = [], [], []
    for c, k in enumerate(fv["KDF"][v]):
        i = np.where(np.abs(KD - k) < 1)[0]
        if len(i):
            y = np.sort(Y[:, c])
            ref = np.searchsorted(y, np.log(KP), side="right") / len(y)
            t = (ref > 1e-3) & (ref < 1 - 1e-3)
            R.append(ref[t]); Q.append(P[i[0], t]); rw.append(np.full(t.sum(), k))
    nr = len(R)
    R, Q = np.concatenate(R), np.concatenate(Q)
    lo, hi = binom.ppf(0.025, n, R) / n, binom.ppf(0.975, n, R) / n
    L.append("(c) map against %d surrogate samples: %d rows, %d gain pairs; rms %.4f, largest %.4f, inside the 95 %% range %.1f %%"
             % (N_REF, nr, len(R), np.sqrt(((Q - R) ** 2).mean()), np.abs(Q - R).max(), 100 * ((Q >= lo) & (Q <= hi)).mean()))
    g = np.linspace(0, 1, 201)
    s = 1.96 * np.sqrt(g * (1 - g) / n)
    cx.fill_between(g, -s, s, color="#d5dbe3", lw=0, zorder=1)
    cx.axhline(0, color="#666666", lw=0.6, zorder=2)
    cx.scatter(R, Q - R, s=2.5, color=COL[0], lw=0, zorder=3, alpha=0.7)
    cx.set_xlim(0, 1)
    cx.set_ylim(-0.04, 0.04)
    cx.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    cx.set_yticks([-0.04, -0.02, 0, 0.02, 0.04])
    cx.set_xlabel(r"$P_\mathrm{f}$, $10^{6}$ surrogate samples")
    cx.set_ylabel(r"$P_\mathrm{f}$ of the map, deviation")
    for a, l, t in ((ax, "a", "three gain pairs"), (bx, "b", "error"), (cx, "c", "whole map")):
        fs.panel(a, l, t)
        fs.shade(a)
    h = [Line2D([], [], color=c, lw=1.3, marker="o", ms=3.6, mec=fs.darker(c, 0.55), mew=0.5) for c in COL] + [Patch(fc="#d5dbe3", ec="none")]
    fig.legend(h, [r"$K_\mathrm{d}=%.1f\times10^{5}$ V s/m" % (k / 1e5) for k in rows] + ["95% range"], loc="lower center",
               bbox_to_anchor=(0.53, -0.02), ncol=4, columnspacing=1.0, handletextpad=0.45, handlelength=1.4)

    # mechanism shares: bootstrap over the 2000 samples stored one by one, and thinning of the fine grid
    q = np.load(results.path(tmp, "mc_v080_table2"))
    nu, pr = q["n_unstable"] > 0, q["parts"] > 0
    pf = nu.mean(axis=0)
    tz = (pf > 0) & (pf < 1)
    a = np.stack([y[:, tz].sum(axis=1) for y in (nu, nu & pr[..., 1] & ~pr[..., 0] & ~pr[..., 2], nu & pr[..., 2], nu & pr[..., 0])], 1).astype(float)
    rng = np.random.default_rng(1)
    B = np.array([(lambda z: z[1:] / z[0])(a[rng.integers(0, len(a), len(a))].sum(axis=0)) for _ in range(4000)])
    ci = 100 * np.percentile(B, [5, 95], axis=0)
    L.append("mechanism shares, 16 x 12 grid, %d samples: only Hopf / with 2T / with Omega=0: %s %%; 90 %% bootstrap intervals %s"
             % (len(a), np.round(100 * a[:, 1:].sum(0) / a[:, 0].sum(), 1), "; ".join("%.1f-%.1f" % tuple(ci[:, k]) for k in range(3))))
    tz = (P > 0) & (P < 1)
    for name, sel in (("full grid", np.ones_like(tz)), ("every second Kd and Kp", np.fromfunction(lambda i, j: (i % 2 == 0) & (j % 2 == 0), tz.shape))):
        t = tz & sel
        L.append("mechanism shares of the map, %s: %s %%" % (name, np.round([100 * x[t].sum() / m["n_fail"][t].sum() for x in (m["n_only"][1], m["n_mech"][2], m["n_mech"][0])], 1)))
    nom = np.load(os.path.join(tmp, "mechanism_map_nominal_v080.npz"))["nu0"] == 0
    b = [int((nom & (P >= 0.1 + z * 1.96 * np.sqrt(0.09 / n))).sum()) for z in (1, 0, -1)]
    L.append("cells stable for the nominal system with Pf >= 0.1: %d of %d (threshold shifted by the 95 %% half-width: %d-%d)" % (b[1], nom.sum(), b[0], b[2]))
    L.append("largest 95 %% half-width of a probability from %d samples: %.4f" % (n, 1.96 * 0.5 / np.sqrt(n)))
    fig.savefig(os.path.join(figdir, "fig_mc_convergence.pdf"))
    open(os.path.join(tmp, "mc_convergence_%s.txt" % results.TAG), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    matplotlib.use("Agg")
    fs.apply()
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results"),
         sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures"))