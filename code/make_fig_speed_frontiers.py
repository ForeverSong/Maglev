"""Figure: reliability frontiers at V/Vc = 0.3, 0.8 and 1.25, and the margins and the guideway-level share of the
variance over the whole range of derivative gains, down to the limit of a rigid guideway.

Top row: (a)-(c) frontiers on the gain plane (vehicle level beta = 2, 3; all variables beta = 3).
Bottom row, against Kd on a logarithmic axis: (d) beta = 3 margin, vehicle level and all variables; (e) share of the
variance of ln Kp* carried by the guideway-level variables.  Large markers: rows Kd = 0.3-2.0e4 V s/m of analyse_lowgain.py;
lines: rows of (a)-(c) on which both are available; small markers: directly simulated rows.

Usage:  python make_fig_speed_frontiers.py [results dir] [figure dir]
Inputs (results dir; result files carry the tag of results.py, e.g. _M075, deterministic maps are untagged):
        speed_map_0p30.npz, speed_map_0p80.npz, speed_map_1p25.npz,
        frontier_vehicle_0p30.npz, frontier_vehicle_v080.npz, frontier_vehicle_1p25.npz,
        frontier_double_loop_v080_v030.npz, frontier_double_loop_v080.npz, frontier_double_loop_v080_v125.npz,
        lowgain.npz (analyse_lowgain.py),
        and through pooled_best.py the importance-sampling combinations and the direct double loops where they exist
Output: fig_speed_frontiers.pdf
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

SPEEDS = [("0p30", "frontier_vehicle_0p30", "v030", r"$V/V_\mathrm{c}=0.3$", 2.6, (0.45, 2.55)),
          ("0p80", "frontier_vehicle_v080", "", r"$V/V_\mathrm{c}=0.8$", 7.25, (0.88, 6.12)),
          ("1p25", "frontier_vehicle_1p25", "v125", r"$V/V_\mathrm{c}=1.25$", 6.0, (0.75, 4.55))]


def pooled3(tmp, sub, d):
    """Pooled beta = 3 frontier per row: the importance-sampling combination of pooled_tail_mis.py (baseline + tailIS)
    where it exists, otherwise the plain double loop."""
    return pb.surrogate(tmp, sub or "v080")["p3"]


def rows_and_margins(tmp, tag, fname, sub):
    f = np.load(results.path(tmp, fname))
    d = np.load(results.path(tmp, "frontier_double_loop_v080", sub))
    k, v, b = f["k_det"], f["valid"].astype(bool), list(f["betas"])
    P3 = pooled3(tmp, sub, d)
    dv = d["valid"].astype(bool) & np.isfinite(d["pooled"]).all(axis=0) & v & np.isfinite(P3)
    mv = 100 * (1 - f["frontier"][b.index(3.0)][dv] / k[dv])
    mp = 100 * (1 - P3[dv] / k[dv])
    gsh = 100 * (1 - d["share"][-1])[dv]
    return f, d, v, dv, mv, mp, gsh, d["KDF"][dv]


def draw(tmp):
    H = 4.8   # inches: heading 0.22, top row 2.15, x labels 0.45, legend 0.25, heading 0.22, bottom 1.1, labels 0.41
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, H))
    y1 = 1 - 0.22 / H
    y0 = y1 - 2.15 / H
    yb1 = y0 - (0.45 + 0.25 + 0.22) / H
    top = fig.add_gridspec(1, 3, wspace=0.2, left=0.085, right=0.985, top=y1, bottom=y0)
    bot = fig.add_gridspec(1, 2, wspace=0.22, width_ratios=[1.15, 1.0], left=0.085, right=0.985, top=yb1,
                           bottom=0.41 / H)
    y_leg = y0 - 0.45 / H
    summ = []
    for n, (tag, fname, sub, title, xmax, ylim) in enumerate(SPEEDS):
        ax = fig.add_subplot(top[0, n])
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, steps=[1, 2, 5, 10]))
        m = fs.nominal_map(tmp, tag)
        f, d, v, dv, mv, mp, gsh, kd_ = rows_and_margins(tmp, tag, fname, sub)
        q = pb.direct(tmp, sub or "v080")
        summ.append((sub or "v080", kd_, mv, mp, gsh, None if q is None else (q["rows"], 100 * (1 - q["est"][1] / q["nominal"]))))
        KDF, betas, F = f["KDF"], list(f["betas"]), f["frontier"]
        ax.set_xlim(0, xmax)
        ax.set_ylim(*ylim)
        fs.shade(ax)
        for lo, hi in fs.bands(KDF, v):
            fs.hband(ax, lo / 1e5, hi / 1e5)
        fs.stable_domain(ax, m)                     # after the bands: the nominal boundary runs on through them
        for b in (2, 3):
            for s in fs.segments(v):
                fs.row_plot(ax, F[betas.index(float(b)), s] / 1e7, KDF[s] / 1e5, color=fs.BETA_VEH[b], lw=1.2, zorder=3)
        P = pooled3(tmp, sub, d)
        okd = d["valid"].astype(bool) & np.isfinite(d["pooled"]).all(axis=0) & np.isfinite(d["cond"]).all(axis=(0, 1))
        okd &= np.isfinite(P)
        okd &= np.isin(d["KDF"], KDF[v])
        for s in fs.segments(okd):
            fs.row_plot(ax, P[s] / 1e7, d["KDF"][s] / 1e5, color=fs.BETA_ALL[3], lw=1.3, zorder=3)
        if q is not None:
            e, lo, hi, kd = q["est"][1] / 1e7, q["lo"][1] / 1e7, q["hi"][1] / 1e7, q["rows"] / 1e5
            ax.errorbar(e, kd, xerr=[np.maximum(e - lo, 0), np.maximum(hi - e, 0)], fmt="none",
                        ecolor=fs.darker(fs.BETA_ALL[3], 0.8), elinewidth=0.6, capsize=0, zorder=4)
            fs.spheres(ax, e, kd, fs.BETA_ALL[3], s=9, zorder=5)
        ax.set_xlabel(r"$K_\mathrm{p}$ ($10^{7}$ V/m)")
        if n == 0:
            ax.set_ylabel(r"$K_\mathrm{d}$ ($10^{5}$ V s/m)")
        fs.panel(ax, "abc"[n], title)

    # (d) margins and (e) guideway-level share against Kd, with the rows near the rigid-guideway limit
    dx = fig.add_subplot(bot[0, 0])
    ex = fig.add_subplot(bot[0, 1])
    low = np.load(results.path(tmp, "lowgain"))
    col = [str(c) for c in low["columns"]]
    cv, ca = fs.BETA_VEH[3], fs.BETA_ALL[3]
    keys = []
    for (case, kd, mv, mp, gsh, dr), (lab, ls, mk) in zip(summ, (("0.3", (0, (1.2, 1.2)), "^"), ("0.8", "-", "o"), ("1.25", (0, (4, 1.6)), "s"))):
        gap = np.where(np.diff(kd) > 1.5 * np.min(np.diff(kd)))[0] + 1
        for q in np.split(np.arange(len(kd)), gap):
            dx.plot(kd[q], mv[q], color=cv, ls=ls, lw=1.2, zorder=3)
            dx.plot(kd[q], mp[q], color=ca, ls=ls, lw=1.2, zorder=3)
            ex.plot(kd[q], gsh[q], color=ca, ls=ls, lw=1.2, zorder=3)
        if dr is not None:
            dx.plot(*dr, ls="none", marker=mk, ms=2.0, color=ca, mew=0, zorder=2.8)
        kw = dict(lw=1.2, ls=ls, marker=mk, ms=3.6, mew=0.5, zorder=4)
        a = low[case]
        dx.plot(low["rows"], a[:, col.index("m_vehicle")], color=cv, mec=fs.darker(cv, 0.55), **kw)
        dx.plot(low["rows"], a[:, col.index("m_all")], color=ca, mec=fs.darker(ca, 0.55), **kw)
        ex.plot(low["rows"], 100 * a[:, col.index("share")], color=ca, mec=fs.darker(ca, 0.55), **kw)
        keys.append(Line2D([], [], color=fs.TEXT_GREY, label=r"$V/V_\mathrm{c}=%s$" % lab, **kw))
    for a in (dx, ex):
        a.set_xscale("log")
        a.set_xlim(2.4e3, 7.5e5)
        a.set_xlabel(r"$K_\mathrm{d}$ (V s/m)")
    dx.set_ylim(0, 92)
    ex.set_ylim(-3, 104)
    dx.set_ylabel(r"$\beta=3$ margin (%)")
    ex.set_ylabel("Guideway share (%)")
    fs.shade(dx)
    fs.shade(ex)
    fs.panel(dx, "d", r"margin of the $\beta=3$ frontier")
    fs.panel(ex, "e", r"share of var $\ln K_\mathrm{p}^{*}$")
    ex.legend(handles=keys, loc="lower right", handlelength=2.6, handletextpad=0.5, labelspacing=0.35, borderaxespad=0.6)

    from matplotlib.legend_handler import HandlerTuple
    h = [Patch(fc=fs.FILL, ec=fs.EDGE, lw=0.9), fs.band_handle(),
         (Line2D([], [], color=fs.BETA_VEH[2], lw=1.2), Line2D([], [], color=fs.BETA_VEH[3], lw=1.2)),
         Line2D([], [], color=fs.BETA_ALL[3], lw=1.3)]
    lab = ["stable (nominal)", "mechanism switches", r"$\beta=2$, $3$, vehicle level", r"$\beta=3$, all variables"]
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.53, y_leg), ncol=4, columnspacing=0.8,
               handletextpad=0.35, handlelength=1.8, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)})
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_speed_frontiers.pdf"))
