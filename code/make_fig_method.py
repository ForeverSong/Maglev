"""Figure: how the stability classifier and the reliability frontier are obtained on one row of the gain plane.

Usage:  python make_fig_method.py [results dir] [figure dir]
Inputs (results dir; result files carry the tag of results.py, e.g. _M075, deterministic maps are untagged): gamma_table_v080.npz, frontier_vehicle_v080.npz
Output: fig_method.pdf

(a) Eigenvalues Kp of the Hill problem for real Omega in (0, omega1/2] on the row Kd = 3.2e5 V s/m; a
    crossing of the real axis is a gain at which a Floquet exponent lies on the imaginary axis.
(b) Number of unstable Floquet exponents along two rows, from the signed crossings.
(c) Distribution of the boundary position Kp* on the row of (a) for the vehicle-level variables; the
    reliability frontiers are its quantiles.
"""
import sys, os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
sys.path.insert(0, os.path.join(here, "legacy"))
import figstyle as fs
import prob_stability as ps
import reliability as rl
import frontier_analysis as fa

ROW_A, ROW_B = 3.2e5, 1.75e5
INK, GREY = "#222222", "#8a8a8a"
MARK = {"static": "v", "hopf": "o", "2T": "D"}


def kind(fr):
    return "static" if fr == 0.0 else "2T" if fr == 0.5 else "hopf"


def row_data(tab, pp, Kd):
    V, frac = float(tab["V"]), tab["frac"]
    om1 = 2.0 * np.pi * V / pp.L
    ev = ps.eig_sweep(pp, V, frac * om1, tab["H"], tab["cp"], [Kd], int(tab["N"]), int(tab["cp_order"]),
                      int(tab["gamma_order"]))[0]
    tr = ps.track_branches(ev)
    return frac, tr, ps.crossings(tr, frac)


def draw(tmp):
    small = plt.rcParams["legend.fontsize"]
    tab = dict(np.load(os.path.join(tmp, "gamma_table_v080.npz")))
    pp = rl.vehicle_params(np.zeros(len(rl.VEHICLE)))
    fv = np.load(results.path(tmp, "frontier_vehicle_v080"))
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH, 2.55), gridspec_kw=dict(width_ratios=[1.2, 0.95, 1.05]))
    fig.subplots_adjust(left=0.085, right=0.915, top=0.80, bottom=0.18, wspace=0.42)

    def mark(a, x, y, k, s=26, **kw):
        fs.spheres(a, [x], [y], fs.MECH[k], s=s, marker=MARK[k], zorder=6, clip_on=False, **kw)

    # (a) eigenvalue loci in the complex Kp plane
    frac, tr, cr = row_data(tab, pp, ROW_A)
    lim_re, lim_im = (-0.4, 7.0), (-3.2, 3.2)
    ax.set_xlim(*lim_re)
    ax.set_ylim(*lim_im)
    fs.shade(ax)
    ax.axhspan(-0.06, 0.06, color=fs.FILL, lw=0, zorder=0.5)
    ax.axhline(0.0, color=fs.EDGE, lw=0.6, zorder=1)
    for b in range(tr.shape[1]):
        z = tr[:, b] / 1e7
        seg = np.split(np.arange(len(z)), np.where(np.abs(np.diff(z)) > 1.5)[0] + 1)
        for sg in seg:
            if len(sg) > 1 and np.any((z.real[sg] > lim_re[0]) & (z.real[sg] < lim_re[1]) & (np.abs(z.imag[sg]) < lim_im[1])):
                ax.plot(z.real[sg], z.imag[sg], color=fs.EDGE, lw=1.0, zorder=2)
    for b in range(tr.shape[1]):                      # direction of increasing Omega on the visible branches
        z = tr[:, b] / 1e7
        ok = (z.real > 0.02) & (z.real < 6.5) & (np.abs(z.imag) > 0.9) & (np.abs(z.imag) < 2.3)
        for run in fs.segments(ok) if ok.any() else []:
            if len(run) > 4 and np.all(np.abs(np.diff(z[run])) < 1.5):
                k = run[len(run) // 2]
                ax.annotate("", xy=(z.real[k + 1], z.imag[k + 1]), xytext=(z.real[k - 1], z.imag[k - 1]),
                            arrowprops=dict(arrowstyle="-|>", lw=0.8, color=fs.EDGE, mutation_scale=8,
                                            shrinkA=0, shrinkB=0), zorder=3)
    for kp, c, m, fr in cr:
        if lim_re[0] * 1e7 < kp < lim_re[1] * 1e7:
            mark(ax, kp / 1e7, 0.0, kind(fr))
    hopf = [c for c in cr if kind(c[3]) == "hopf"][0]
    ax.annotate(r"$\Omega^{*}=%.2f\,\omega_1$" % hopf[3], xy=(hopf[0] / 1e7, 0.0), xytext=(3.35, 1.4),
                fontsize=small, ha="left", va="center", color=fs.MECH["hopf"],
                arrowprops=dict(arrowstyle="-", lw=0.5, color=fs.TEXT_GREY, shrinkA=1, shrinkB=4), zorder=6)
    ax.annotate(r"$\Omega\rightarrow0$", xy=(0.0, 0.0), xytext=(0.55, -1.15), fontsize=small, ha="left",
                va="center", color=fs.darker(fs.MECH["static"], 0.9),
                arrowprops=dict(arrowstyle="-", lw=0.5, color=fs.TEXT_GREY, shrinkA=1, shrinkB=4), zorder=6)
    fs.inline(ax, 6.65, 2.95, "arrows:\n" r"$\Omega$ increasing", color=fs.EDGE, size=small, ha="right", va="top",
              linespacing=0.95)
    ax.set_xlabel(r"Re $K_\mathrm{p}$ ($10^{7}$ V/m)")
    ax.set_ylabel(r"Im $K_\mathrm{p}$ ($10^{7}$ V/m)", labelpad=1)
    fs.panel(ax, "a", "Hill eigenvalue loci")

    # (b) number of unstable exponents along two rows
    kp_axis = np.logspace(3, 8, 1200)
    bx.set_xscale("log")
    bx.set_xlim(1e3, 1e8)
    bx.set_ylim(-0.3, 3.3)
    fs.shade(bx)
    rows = ((ROW_A, fs.EDGE, "-"), (ROW_B, fs.TEXT_GREY, (0, (4, 1.5))))
    for Kd, colour, ls in rows:
        _, _, crb = row_data(tab, pp, Kd)
        nu, _ = ps.unstable_count(crb, kp_axis)
        st = nu == 0
        for sg in fs.segments(st):
            if Kd == ROW_A:
                bx.axvspan(kp_axis[sg[0]], kp_axis[min(sg[-1] + 1, len(kp_axis) - 1)], color=fs.FILL, lw=0,
                           zorder=0.5)
        bx.step(kp_axis, nu, where="post", color=colour, lw=1.2, ls=ls, zorder=3)
        for kp, c, m, fr in crb:
            if 1e3 < kp < 1e8:
                before = 1 + sum(cc[1] * cc[2] for cc in crb if cc[0] < kp)
                mark(bx, kp, before + 0.5 * c * m, kind(fr), s=22)
    bx.legend([plt.Line2D([], [], color=c, lw=1.2, ls=l) for _, c, l in rows],
              [r"$K_\mathrm{d}=3.2$", r"$K_\mathrm{d}=1.75$"], title=r"row ($10^{5}$ V s/m)", loc="upper left",
              borderaxespad=0.3, handlelength=1.8, title_fontsize=small, alignment="left")
    fs.inline(bx, 3.0e5, 0.18, "stable", color=fs.EDGE, size=small, ha="center", va="bottom")
    bx.set_yticks([0, 1, 2, 3])
    bx.set_xticks([1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
    bx.set_xlabel(r"$K_\mathrm{p}$ (V/m)")
    bx.set_ylabel(r"Unstable exponents $N_\mathrm{u}$", labelpad=2)
    fs.panel(bx, "b", "signed crossing count")

    # (c) distribution of the boundary position, its CDF and the quantiles
    KDF, betas = fv["KDF"], list(fv["betas"])
    j = int(np.argmin(np.abs(KDF - ROW_A)))
    Y = np.exp(fa.sample(fv["coef"][:, [j]], rl.VEHICLE, 1_000_000, seed=7)[:, 0]) / 1e7
    nom = np.exp(fv["coef"][0, j]) / 1e7
    xl = (3.7, 4.6)
    cx.set_xlim(*xl)
    fs.shade(cx)
    hist, edges = np.histogram(Y, bins=140, range=(3.3, 4.8), density=True)
    xc = 0.5 * (edges[1:] + edges[:-1])
    cx.fill_between(xc, hist, color=fs.FILL, lw=0, zorder=1)
    cx.plot(xc, hist, color=fs.EDGE, lw=0.8, zorder=2)
    peak = hist.max()
    q2 = fv["frontier"][betas.index(2.0), j] / 1e7
    q3 = fv["frontier"][betas.index(3.0), j] / 1e7
    tail = xc <= q2
    cx.fill_between(xc[tail], hist[tail], color=fs.lighter(fs.BETA_VEH[2], 0.25), lw=0, zorder=1.5)
    cx.set_ylim(0, 1.32 * peak)
    cx.set_yticks([])
    cx.plot([nom, nom], [0, 1.32 * peak], color=fs.EDGE, lw=0.9, ls=(0, (4, 2)), zorder=2)
    fs.inline(cx, nom + 0.02, 0.1 * peak, "nominal", color=fs.EDGE, size=small, va="bottom")
    cx.set_xlabel(r"Boundary position $K_\mathrm{p}^{*}$ ($10^{7}$ V/m)")
    cx.set_ylabel("Probability density", labelpad=2)
    # CDF on a log axis: the frontier is where it meets Phi(-beta)
    rx = cx.twinx()
    ys = np.sort(Y)
    cdf = np.arange(1, len(ys) + 1) / len(ys)
    keep = (ys > xl[0]) & (ys < xl[1])
    rx.plot(ys[keep], cdf[keep], color="#222222", lw=1.0, zorder=4)
    rx.set_yscale("log")
    rx.set_ylim(3e-5, 1.5)
    for b, q in ((2, q2), (3, q3)):
        pf = norm.cdf(-b)
        rx.plot([q, xl[1]], [pf, pf], color=fs.BETA_VEH[b], lw=0.8, ls=(0, (2, 1.5)), zorder=3)
        rx.plot([q, q], [3e-5, pf], color=fs.BETA_VEH[b], lw=0.8, ls=(0, (2, 1.5)), zorder=3)
        fs.spheres(rx, [q], [pf], fs.BETA_VEH[b], s=22, zorder=5)
        fs.inline(rx, xl[1] - 0.05, pf * 1.25, r"$\Phi(-%d)$" % b, color=fs.darker(fs.BETA_VEH[b], 0.85),
                  size=small, ha="right", va="bottom")
    rx.set_ylabel(r"$P_\mathrm{f}=\Pr[K_\mathrm{p}^{*}<K_\mathrm{p}]$", labelpad=2)
    rx.tick_params(axis="y", which="both", direction="in")
    fs.inline(rx, 3.93, 0.32, "CDF", color="#222222", size=small, ha="right")
    fs.panel(cx, "c", "frontier as a quantile")

    hm = [plt.Line2D([], [], ls="none", marker=MARK[k], ms=5.5, mfc=fs.MECH[k], mec=fs.darker(fs.MECH[k], 0.55),
                     mew=0.5) for k in ("static", "hopf", "2T")]
    lm = [r"crossing at $\Omega=0$", r"at $0<\Omega<\omega_1/2$ (Hopf-type)", r"at $\Omega=\omega_1/2$ (2$T$)"]
    hm += [plt.Line2D([], [], color=fs.EDGE, lw=1.2), plt.Line2D([], [], color=fs.TEXT_GREY, lw=1.2, ls=(0, (4, 1.5)))]
    lm += [r"row $K_\mathrm{d}=3.2$", r"row $K_\mathrm{d}=1.75$ ($10^5$ V s/m)"]
    fig.legend(hm[:3], lm[:3], loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=3, columnspacing=1.2,
               handletextpad=0.3)
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    fig = draw(tmp)
    fig.savefig(os.path.join(figdir, "fig_method.pdf"))
