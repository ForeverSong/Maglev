"""Figure: reliability frontiers with guideway-level uncertainty at V/Vc = 0.8 (double loop), the margin they
require, what sets them, and how they depend on the assumed scatter of the dominant guideway variables.

Top row (shared K_d axis): (a) frontiers on the gain plane, (b) margins, (c) variance shares.
Bottom row: (d)-(f) median margin against the assumed coefficient of variation of k_s, zeta and rho A
(importance reweighting of the 600 guideway samples of both loops, cov_sensitivity_mis.py).

Usage:  python make_fig_frontier_all.py [results dir] [figure dir]
Inputs (results dir; result files carry the tag of results.py, e.g. _M075, deterministic maps are untagged):
        speed_map_0p80.npz, frontier_vehicle_v080.npz, frontier_double_loop_v080.npz,
        frontier_double_loop_direct_v080.npz, double_loop_pack and pooled_tail_mis_v080 (both loops),
        cov_sensitivity_mis_v080, conditional_tail (beta = 5.6 for 95 % of the guideways, panel b)
Output: fig_frontier_all_v080.pdf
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
import pooled_best as pb
import combined_checks as cc

ORDER = ["vehicle", "ks", "rhoA", "zeta", "EI", "V"]
SYM = {"ks": r"$k_\mathrm{s}$", "rhoA": r"$\rho A$", "zeta": r"$\zeta$", "EI": r"$EI$", "V": r"$V$",
       "vehicle": "vehicle"}
SENS = [("ks", (0.15, 0.20, 0.25, 0.30, 0.35), 0.25, r"support stiffness $k_\mathrm{s}$", r"$k_\mathrm{s}$"),
        ("zeta", (0.20, 0.30, 0.40, 0.50, 0.60), 0.40, r"damping $\zeta$", r"$\zeta$"),
        ("rhoA", (0.03, 0.04, 0.05, 0.06, 0.08, 0.10), 0.05, r"mass per length $\rho A$", r"$\rho A$")]


def draw(tmp):
    m = fs.nominal_map(tmp, "0p80")
    fv = np.load(results.path(tmp, "frontier_vehicle_v080"))
    dl = np.load(results.path(tmp, "frontier_double_loop_v080"))
    sv = np.load(results.path(tmp, "cov_sensitivity_mis_v080"))                    # panels (d)-(f)
    dd = pb.direct(tmp, "v080")
    KDF = dl["KDF"]
    kd = KDF / 1e5
    ok = dl["valid"].astype(bool) & fv["valid"].astype(bool)
    seg = fs.segments(ok)
    betas = list(dl["betas"])
    i2, i3 = betas.index(2.0), betas.index(3.0)
    kdet = fv["k_det"]
    veh3 = fv["frontier"][list(fv["betas"]).index(3.0)]
    # band over the guideway samples: weighted 5 % and 95 % quantiles of the conditional beta = 3 frontiers of both loops
    # (combined_checks.py); its lower edge is the frontier met for 95 % of the guideways
    C = cc.load(tmp, "v080")
    jc = np.array([int(np.argmin(np.abs(KDF - x))) for x in C["KDF"]])
    assert set(jc) == set(np.where(ok)[0])
    q05, q95 = np.full(len(KDF), np.nan), np.full(len(KDF), np.nan)
    allg = np.arange(len(C["w"]))
    q05[jc], q95[jc] = cc.conf(C, allg, 3, 0.05), cc.conf(C, allg, 3, 0.95)
    c95 = q05
    # the same frontier for the per-run target beta = 5.6 (conditional_tail.py), panel (b)
    ct, m56 = np.load(results.path(tmp, "conditional_tail")), np.full(len(KDF), np.nan)
    j56 = np.array([int(np.argmin(np.abs(KDF - x))) for x in ct["rows_v080"]])
    assert set(j56) == set(jc)
    m56[j56] = ct["c95_margin_v080"][list(ct["betas"]).index(5.6)]
    # pooled frontiers of panels (a), (b): the baseline loop combined with the independent loop from the widened guideway
    # distribution by importance sampling (pooled_tail_mis.py ... baseline,tailIS) where available
    pool = dl["pooled"].copy()
    best = pb.surrogate(tmp, "v080")
    pool[i2, :], pool[i3, :] = best["p2"], best["p3"]
    pct = lambda F, k=kdet: 100 * (1 - F / k)                                     # noqa: E731
    fr_d = dd["est"]
    kd_d = dd["rows"] / 1e5

    H = 5.2   # inches: heading 0.28, top row 2.29, x labels 0.36, legend (4 rows) 0.66, heading 0.25, bottom 0.92, labels 0.44
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, H))
    y1 = 1 - 0.28 / H
    y0 = y1 - 2.29 / H
    top = fig.add_gridspec(1, 3, width_ratios=[2.25, 1.0, 1.0], wspace=0.07, left=0.06, right=0.985, top=y1,
                           bottom=y0)
    bot = fig.add_gridspec(1, 3, wspace=0.07, left=0.06, right=0.985, top=(0.44 + 0.92) / H, bottom=0.44 / H)
    y_leg = y0 - 0.34 / H
    ax = fig.add_subplot(top[0])
    bx = fig.add_subplot(top[1], sharey=ax)
    cx = fig.add_subplot(top[2], sharey=ax)
    ax.set_xlim(0, 7.25)
    ax.set_ylim(0.88, 6.12)
    bx.set_xlim(0, 74)
    cx.set_xlim(0, 1.03)
    for a in (ax, bx, cx):
        fs.shade(a)
    for lo, hi in fs.bands(KDF, ok):
        for a in (ax, bx, cx):
            fs.hband(a, lo / 1e5, hi / 1e5)

    # (a) frontiers on the gain plane
    fs.stable_domain(ax, m)
    for s in seg:
        yy, lo_ = fs.curve(kd[s], q05[s] / 1e7)
        ax.fill_betweenx(yy, lo_, fs.curve(kd[s], q95[s] / 1e7)[1], color=fs.BAND_ALL, lw=0, zorder=1.5)
        fs.row_plot(ax, veh3[s] / 1e7, kd[s], color=fs.BETA_VEH[3], lw=1.2, zorder=3)
        fs.row_plot(ax, pool[i2, s] / 1e7, kd[s], color=fs.BETA_ALL[2], lw=1.3, zorder=3)
        fs.row_plot(ax, pool[i3, s] / 1e7, kd[s], color=fs.BETA_ALL[3], lw=1.3, zorder=3)
        fs.row_plot(ax, c95[s] / 1e7, kd[s], color=fs.CONF95, lw=1.0, ls=(0, (3.5, 1.5)), zorder=3)
    for k, b in ((0, 2), (1, 3)):
        ax.errorbar(fr_d[k] / 1e7, kd_d, xerr=[(fr_d[k] - dd["lo"][k]) / 1e7, (dd["hi"][k] - fr_d[k]) / 1e7],
                    fmt="none", ecolor=fs.darker(fs.BETA_ALL[b], 0.8), elinewidth=0.6, capsize=0, zorder=4)
        fs.spheres(ax, fr_d[k] / 1e7, kd_d, fs.BETA_ALL[b], s=12, zorder=5)
    fs.inline(ax, 5.05, 5.75, "one guideway,\n5–95%", color=fs.darker(fs.BETA_ALL[2], 0.75), size=7, ha="left",
              va="center")
    ax.set_xlabel(r"Proportional gain, $K_\mathrm{p}$ ($10^{7}$ V/m)")
    ax.set_ylabel(r"Derivative gain, $K_\mathrm{d}$ ($10^{5}$ V s/m)")
    fs.panel(ax, "a", "frontiers with all nine variables")

    # (b) margins below the deterministic boundary
    curves = [(veh3, fs.BETA_VEH[3], "-", 1.2), (pool[i2], fs.BETA_ALL[2], "-", 1.3),
              (pool[i3], fs.BETA_ALL[3], "-", 1.3), (c95, fs.CONF95, (0, (3.5, 1.5)), 1.0)]
    for F, col, ls, lw in curves:
        for s in seg:
            fs.row_plot(bx, pct(F)[s], kd[s], color=col, ls=ls, lw=lw, zorder=3)
    for s in seg:
        fs.row_plot(bx, m56[s], kd[s], color=fs.CONF95, ls=(0, (1, 1.2)), lw=1.3, zorder=3)
    for k, b in ((0, 2), (1, 3)):
        fs.spheres(bx, pct(fr_d[k], dd["nominal"]), kd_d, fs.BETA_ALL[b], s=10, zorder=5)
    mv, mp = np.median(pct(veh3)[ok]), np.nanmedian(pct(pool[i3])[ok])
    bx.plot([mv, mp], [0.88, 0.88], ls="none", marker="^", ms=4.5, color=fs.BETA_VEH[3], clip_on=False, zorder=6)
    bx.plot([mp], [0.88], ls="none", marker="^", ms=4.5, color=fs.BETA_ALL[3], clip_on=False, zorder=6)
    fs.inline(bx, 70.5, 5.85, r"median, $\beta=3$", color=fs.TEXT_GREY, size=6.5, ha="right")
    fs.inline(bx, 70.5, 5.55, "vehicle %.1f%%" % mv, color=fs.BETA_VEH[3], size=6.5, ha="right")
    fs.inline(bx, 70.5, 5.25, "all %.1f%%" % mp, color=fs.BETA_ALL[3], size=6.5, ha="right")
    bx.set_xlabel("Margin (%)")
    bx.tick_params(labelleft=False)
    fs.panel(bx, "b", "required margin")

    # (c) what sets the boundary position with all variables: variance shares, stacked
    S = dl["share"]
    names = [str(x) for x in dl["share_vars"]]
    for s in seg:
        c0 = np.zeros(len(s))
        for nm in ORDER:
            v = np.clip(S[names.index(nm), s], 0, None)
            cx.fill_betweenx(kd[s], c0, c0 + v, color=fs.lighter(fs.VAR[nm], 0.35), lw=0, zorder=2)
            c0 = c0 + v
    j = int(np.argmin(np.abs(kd - 3.0)))
    acc = 0.0
    for nm in ORDER[:4]:
        v = S[names.index(nm), j]
        if v > 0.15:
            fs.inline(cx, acc + 0.5 * v, kd[j], SYM[nm], color=fs.darker(fs.VAR[nm], 0.55), size=8, w=0, ha="center")
        acc += v
    ju = int(np.argmin(np.abs(kd - 5.6)))
    acc = sum(S[names.index(nm), ju] for nm in ORDER[:3])
    fs.inline(cx, acc + 0.5 * S[names.index("zeta"), ju], kd[ju], SYM["zeta"], color=fs.darker(fs.VAR["zeta"], 0.5),
              size=8, w=0, ha="center")
    cx.set_xlabel(r"Share of var $\ln K_\mathrm{p}^{*}$")
    cx.set_xticks([0, 0.5, 1])
    cx.tick_params(labelleft=False)
    fs.panel(cx, "c", r"what sets $K_\mathrm{p}^{*}$")

    # (d)-(f) sensitivity to the assumed scatter of the dominant guideway variables, 600 samples of both loops
    axes = []
    for n, (var, covs, c0, title, sym) in enumerate(SENS):
        dx = fig.add_subplot(bot[n], sharey=axes[0] if axes else None)
        axes.append(dx)
        full = [c for c in covs if sv["ok_%s_%.2f" % (var, c)].sum() >= 34]          # surrogate accurate on (nearly) all rows
        few = [c for c in covs if c not in full]                                    # own rows only, with the baseline on them
        for k, b in ((0, 2), (1, 3)):
            col, edge = fs.BETA_ALL[b], fs.darker(fs.BETA_ALL[b], 0.6)
            q = {c: sv["med_%s_%.2f" % (var, c)][:, k] for c in covs}
            dx.plot(full, [q[c][0] for c in full], color=col, lw=1.0, zorder=3)
            for c in covs:
                dx.plot([c, c], q[c][1:3], color=fs.darker(col, 0.8), lw=0.7, zorder=3.2)
            for c in full:
                fs.spheres(dx, [c], [q[c][0]], col if abs(c - c0) > 1e-9 else "white", s=13, edge=edge, zorder=4)
            for c in few:
                dx.annotate("", xy=(c, q[c][0]), xytext=(c0, q[c][3]), zorder=4,
                            arrowprops=dict(arrowstyle="-|>", lw=0.8, ls=(0, (2.5, 1.5)), color=col, shrinkA=3, shrinkB=3, mutation_scale=6))
                dx.plot([c0], [q[c][3]], ls="none", marker="D", ms=3.6, mfc="white", mec=edge, mew=0.6, zorder=5)
                dx.plot([c], [q[c][0]], ls="none", marker="D", ms=4.2, mfc=col, mec=edge, mew=0.5, zorder=5)
        dx.axhline(np.median(pct(veh3)[ok]), color=fs.BETA_VEH[3], lw=0.9, ls=(0, (1, 1.4)), zorder=2)
        dx.set_xlim(covs[0] - 0.12 * (covs[-1] - covs[0]), covs[-1] + 0.12 * (covs[-1] - covs[0]))
        dx.set_ylim(0, 50)
        dx.set_xlabel("Assumed CoV of " + sym)
        fs.shade(dx)
        if n:
            dx.tick_params(labelleft=False)
        else:
            dx.set_ylabel("Median margin (%)")
        fs.panel(dx, "def"[n], title)
    a0 = axes[0]
    fs.inline(a0, 0.97, 0.19, r"vehicle level, $\beta=3$", color=fs.BETA_VEH[3], size=7, ha="right", va="bottom",
              transform=a0.transAxes)

    # legend row of the top panels
    h = [Patch(fc=fs.FILL, ec=fs.EDGE, lw=0.9), Line2D([], [], color=fs.BETA_VEH[3], lw=1.2),
         Line2D([], [], color=fs.BETA_ALL[2], lw=1.3), Line2D([], [], color=fs.BETA_ALL[3], lw=1.3),
         Patch(fc=fs.BAND_ALL, ec="none"), Line2D([], [], color=fs.CONF95, lw=1.0, ls=(0, (3.5, 1.5))),
         Line2D([], [], color=fs.CONF95, lw=1.3, ls=(0, (1, 1.2))),
         fs.sphere_handle(fs.BETA_ALL[3], ms=4.5), Line2D([], [], ls="none", marker="D", ms=4.2, mfc=fs.BETA_ALL[3],
                                                            mec=fs.darker(fs.BETA_ALL[3], 0.6), mew=0.5)] \
        + [fs.band_handle()] \
        + [Patch(fc=fs.lighter(fs.VAR[n], 0.35), ec="none") for n in ("vehicle", "EI", "V")]
    lab = ["stable (nominal)", r"$\beta=3$, vehicle level", r"$\beta=2$, all variables", r"$\beta=3$, all variables",
           r"$\beta=3$ for one guideway", r"$\beta=3$ for 95% of guideways", r"$\beta=5.6$ for 95% of guideways", "direct loop (90% interval)",
           "24 rows (open: baseline)", "mechanism switches", "share: vehicle level", r"share: $EI$", r"share: $V$"]
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.53, y_leg), ncol=3, columnspacing=1.0,
               handletextpad=0.45, labelspacing=0.22, handlelength=1.5, borderaxespad=0.0)
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_frontier_all_v080.pdf"))
