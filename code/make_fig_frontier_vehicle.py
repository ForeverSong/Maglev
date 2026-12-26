"""Figure: reliability frontiers for the vehicle-level variables at V/Vc = 0.8, the margin they require, and
what sets them.  Three panels share the derivative gain as vertical axis, because the reliability problem is
solved row by row (one row of constant K_d at a time).

Usage:  python make_fig_frontier_vehicle.py [results dir] [figure dir]
Inputs (results dir; result files carry the tag of results.py, e.g. _M075, deterministic maps are untagged):
        frontier_vehicle_v080.npz, frontier_vehicle_v080_normalM.npz, mc_v080_table2.npz, speed_map_0p80.npz,
        conditional_tail.npz (beta = 4 frontier from the classifier itself; the surrogate is used up to beta = 3)
Output: fig_frontier_vehicle_v080.pdf
"""
import sys, os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import figstyle as fs


def draw(tmp):
    f = np.load(results.path(tmp, "frontier_vehicle_v080"))
    fn = np.load(results.path(tmp, "frontier_vehicle_v080_normalM"))
    m = fs.nominal_map(tmp, "0p80")
    mc = np.load(results.path(tmp, "mc_v080_table2"))
    KDF, valid, betas, F, kdet = f["KDF"], f["valid"].astype(bool), list(f["betas"]), f["frontier"], f["k_det"]
    ct, F = np.load(results.path(tmp, "conditional_tail")), F.copy()
    j4 = np.array([int(np.argmin(np.abs(KDF - x))) for x in ct["nom_rows_v080"]])
    assert set(j4) == set(np.where(valid)[0])
    F[betas.index(4.0), j4] = kdet[j4] * (1 - ct["nom_margin_v080"][list(ct["betas"]).index(4.0)] / 100)
    kd = KDF / 1e5
    seg = fs.segments(valid)
    pf_mc = (mc["n_unstable"] > 0).mean(axis=0)
    mar = {b: 100 * (1 - F[betas.index(float(b))] / kdet) for b in (1, 2, 3, 4)}
    mar_n = 100 * (1 - fn["frontier"][betas.index(3.0)] / kdet)

    fig = plt.figure(figsize=(fs.TEXT_WIDTH, 3.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.25, 1.0, 1.0], wspace=0.07, left=0.085, right=0.985, top=0.91,
                          bottom=0.235)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1], sharey=ax)
    cx = fig.add_subplot(gs[2], sharey=ax)
    ax.set_xlim(0, 7.25)
    ax.set_ylim(0.88, 6.12)
    bx.set_xlim(0, 29)
    cx.set_xlim(0, 1.03)
    for a in (ax, bx, cx):
        fs.shade(a)
    for lo, hi in fs.bands(KDF, valid):
        for a in (ax, bx, cx):
            fs.hband(a, lo / 1e5, hi / 1e5)

    # (a) frontiers inside the nominally stable domain, with the direct Monte Carlo cells
    fs.stable_domain(ax, m)
    for b in (1, 2, 3, 4):
        for s in seg:
            fs.row_plot(ax, F[betas.index(float(b)), s] / 1e7, kd[s], color=fs.BETA_VEH[b], lw=1.25, zorder=3)
    for s in seg:
        fs.row_plot(ax, fn["frontier"][betas.index(3.0), s] / 1e7, kd[s], color=fs.BETA_VEH[3], lw=1.0, ls=(0, (1, 1.4)),
                zorder=3)
    KP, KD = np.meshgrid(mc["Kp"] / 1e7, mc["Kd"] / 1e5)
    inside = (KD >= 1.0) & (KP <= 7.0)
    classes = [(pf_mc == 0.0, "white", "#7a7a7a"), ((pf_mc > 0) & (pf_mc < 0.5), fs.PF_CMAP(0.42), None),
               (pf_mc >= 0.5, fs.PF_CMAP(0.86), None)]
    for mask, col, ec in classes:
        sel = mask & inside
        fs.spheres(ax, KP[sel], KD[sel], col, s=11, edge=ec, zorder=4)
    ax.annotate("", xy=(4.15, 3.05), xytext=(3.45, 3.05),
                arrowprops=dict(arrowstyle="<-", lw=0.7, color=fs.BETA_VEH[4], shrinkA=0, shrinkB=0), zorder=5)
    fs.inline(ax, 3.40, 3.05, r"$\beta$ = 1 … 4", color=fs.BETA_VEH[4], size=7.5, ha="right")
    ax.set_xlabel(r"Proportional gain, $K_\mathrm{p}$ ($10^{7}$ V/m)")
    ax.set_ylabel(r"Derivative gain, $K_\mathrm{d}$ ($10^{5}$ V s/m)")
    fs.panel(ax, "a", "frontiers on the gain plane")

    # (b) margin below the deterministic boundary required for each target
    for b in (1, 2, 3, 4):
        for s in seg:
            fs.row_plot(bx, mar[b][s], kd[s], color=fs.BETA_VEH[b], lw=1.25, zorder=3)
    for s in seg:
        fs.row_plot(bx, mar_n[s], kd[s], color=fs.BETA_VEH[3], lw=1.0, ls=(0, (1, 1.4)), zorder=3)
    jw = int(np.nanargmax(np.where(valid, mar[4], np.nan)))      # row where the targets are furthest apart
    for b in (1, 2, 3, 4):
        fs.inline(bx, mar[b][jw], kd[jw] + 0.16, r"$\beta$=%d" % b if b == 1 else r"%d" % b,
                  color=fs.darker(fs.BETA_VEH[b], 0.85), size=7, ha="center", va="bottom")
    v3 = mar[3][valid]
    bx.plot([np.median(v3)], [0.88], ls="none", marker="^", ms=4.5, color=fs.BETA_VEH[3], clip_on=False, zorder=6)
    fs.inline(bx, 27.3, 5.78, r"$\beta=3$: median" "\n" r"%.1f%%" % np.median(v3), color=fs.BETA_VEH[3], size=7,
              ha="right", va="center")
    bx.set_xlabel("Margin (%)")
    bx.tick_params(labelleft=False)
    fs.panel(bx, "b", "required margin")

    # (c) what sets the boundary position: variance shares (stacked) and the tail of C
    S, A3 = f["sobol"], f["alpha3"]
    for s in seg:
        y = kd[s]
        c0 = np.zeros(len(s))
        for i, nm in ((0, "M"), (1, "C"), (None, "R")):
            v = S[i, s] if i is not None else S[2:, s].sum(axis=0)
            cx.fill_betweenx(y, c0, c0 + v, color=fs.lighter(fs.VAR[nm], 0.45), lw=0, zorder=2)
            c0 = c0 + v
        cx.plot(A3[s, 1] ** 2, y, color=fs.darker(fs.VAR["C"], 0.6), lw=1.1, ls=(0, (3.5, 1.5)), zorder=3)
    fs.inline(cx, 0.2, 3.0, r"$M$", color=fs.darker(fs.VAR["M"], 0.8), size=9, w=0, ha="center")
    fs.inline(cx, 0.62, 5.62, r"$C$", color=fs.darker(fs.VAR["C"], 0.6), size=9, w=0, ha="center")
    fs.inline(cx, 0.04, 4.78, "tail of $C$\n" r"($\beta=3$)", color=fs.darker(fs.VAR["C"], 0.6), size=7, ha="left")
    lo, hi = fs.bands(KDF, valid)[0]
    fs.inline(cx, 0.5, 0.5 * (lo + hi) / 1e5, "mechanism\nswitches ($2T$)", color=fs.TEXT_GREY, size=6.5,
              ha="center", w=2.0)
    cx.set_xlabel(r"Share of var $\ln K_\mathrm{p}^{*}$")
    cx.set_xticks([0, 0.5, 1])
    cx.tick_params(labelleft=False)
    fs.panel(cx, "c", r"what sets $K_\mathrm{p}^{*}$")

    # one legend row for the whole figure
    h = [Patch(fc=fs.FILL, ec=fs.EDGE, lw=0.9)] + [Line2D([], [], color=fs.BETA_VEH[b], lw=1.25) for b in (1, 2, 3, 4)] \
        + [Line2D([], [], color=fs.BETA_VEH[3], lw=1.0, ls=(0, (1, 1.4)))] \
        + [fs.sphere_handle(c[1], ms=4.5) for c in classes]
    h[6].set_markeredgecolor("#7a7a7a")
    lab = ["stable (nominal)"] + [r"$\beta=%d$" % b for b in (1, 2, 3, 4)] + [r"$\beta=3$, normal payload"] \
        + [r"direct MC: $P_\mathrm{f}=0$", r"$0<P_\mathrm{f}<0.5$", r"$P_\mathrm{f}\geq0.5$"]
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.53, -0.01), ncol=5, columnspacing=1.1,
               handletextpad=0.45, labelspacing=0.35, handlelength=1.5)
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_frontier_vehicle_v080.pdf"))
