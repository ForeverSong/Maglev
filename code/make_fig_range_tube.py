"""Figure: speeds passed during acceleration, and the tube guideway at 1000 km/h.

(a) Row Kd = 4.0e5 V s/m of the reference guideway: nominal boundary and pooled beta = 3 frontier against speed, the largest constant gain
    that meets beta = 3 over all speeds, and the gain of Section 6.6.  (b) The same against Kd: single speed 0.8 Vc and all speeds.
(c) First-order shares of the variance of ln Kp* (mean over the rows; reference guideway: rows of the pooled frontiers of Table 4) for the
    reference guideway at three speeds and for the tube with three configurations; right: median pooled beta = 3 margin.  (d) First-order standard deviation of ln Kp* due to the guideway level against the
    critical frequency, relative to the cut-on frequency of the supported beam.

Usage:  python make_fig_range_tube.py [results dir] [figure dir]
Inputs (results dir): speedrange_<tag>.npz (analyse_speedrange.py), tube_<tag>.npz (analyse_tube.py; reference guideway), tubevac_<tag>.npz (the same with
RESS_TUBE=vacuum; tube with the pre-stress due to the vacuum), pooled_tail_mis_<case>_M075_baseline_tailIS.npz
Output: fig_range_tube.pdf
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

ROW, GAIN = 4.0e5, 4.3e7                     # row of panel (a) and gain of the example in Section 6.6
SD = dict(ks=0.246, EI=0.05, rhoA=0.05, zeta=0.385, V=0.01, M=0.0435, C=0.05, R=0.0906, gap=0.02)      # standard deviations of ln x (Table 3)
REF = (("v030", r"$0.3\,V_\mathrm{c}$"), ("v080", r"$0.8\,V_\mathrm{c}$"), ("v125", r"$1.25\,V_\mathrm{c}$"))
TUBE = ("ideal", "lag", "current")
PARTS = (("ks", r"$k_\mathrm{s}$"), ("zeta", r"$\zeta$"), ("rhoA", r"$\rho A$"), ("EI", r"$EI$"), ("V", r"$V$"), ("vehicle", "vehicle"))


def pooled(tmp, case):
    """Rows of the pooled frontiers with an accurate surrogate and their median beta = 3 margin (Table 4)."""
    q = np.load(os.path.join(tmp, "pooled_tail_mis_%s_M075_baseline_tailIS.npz" % case))
    return q["KDF"], float(np.median(100 * (1 - q["est"][1] / q["kdet"])))


def shares(d, key, rows=None):
    """Mean over the rows of the first-order variance shares, in the order of PARTS; rows: use only these."""
    keep = np.ones(len(d["f_rows_" + key]), bool) if rows is None else np.isclose(d["f_rows_" + key][:, None], rows, atol=1.0).any(axis=1)
    names = [str(x) for x in d["variables"]]
    v = {n: (e * SD[n]) ** 2 for n, e in zip(names, d["f_elast_" + key])}
    tot = sum(v.values())
    v["vehicle"] = sum(v[n] for n in ("M", "C", "R", "gap"))
    return np.array([(v[n] / tot)[keep].mean() for n, _ in PARTS])


def draw(tmp):
    s, t, tv = (np.load(results.path(tmp, x)) for x in ("speedrange", "tube", "tubevac"))
    H = 4.55
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, H))
    kw = dict(left=0.085, right=0.985)
    top = fig.add_gridspec(1, 2, wspace=0.22, top=1 - 0.22 / H, bottom=1 - 1.95 / H, **kw)
    bot = fig.add_gridspec(1, 2, wspace=0.27, width_ratios=[1.25, 1.0], top=1 - 2.86 / H, bottom=0.41 / H, left=0.155, right=0.985)
    ax, bx = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])
    cx, dx = fig.add_subplot(bot[0, 0]), fig.add_subplot(bot[0, 1])
    from scipy.interpolate import PchipInterpolator
    v, kd = s["speeds"], s["kd"]
    j = int(np.argmin(np.abs(kd - ROW)))
    vv = np.linspace(v[0], v[-1], 400)
    nom, f3, c3 = s["nom"][j] / 1e7, s["K"][j] / 1e7, s["k_all"][j] / 1e7
    ca, cc = fs.BETA_ALL[3], fs.CONF95

    # (a) against speed
    ax.set_xlim(0.1, 0.83)
    ax.set_ylim(0, 6.3)
    fs.shade(ax)
    N = PchipInterpolator(v, nom)(vv)
    ax.fill_between(vv, 0, N, color=fs.FILL, lw=0, zorder=0.5)
    ax.plot(vv, N, color=fs.EDGE, lw=1.0, zorder=2)
    ax.plot(vv, PchipInterpolator(v, f3)(vv), color=ca, lw=1.3, zorder=3)
    ax.plot([v[0], v[-1]], [c3, c3], color=cc, lw=1.2, ls=(0, (4, 1.6)), zorder=3)
    ax.plot([v[0], 0.8], [GAIN / 1e7] * 2, color=fs.TEXT_GREY, lw=0.7, ls=(0, (1.2, 1.2)), zorder=2.5)
    for q in fs.segments(N < GAIN / 1e7):
        ax.plot(vv[q], np.full(len(q), GAIN / 1e7), color=fs.MECH["2T"], lw=2.0, solid_capstyle="butt", zorder=2.6)
    fs.inline(ax, 0.465, GAIN / 1e7 + 0.36, "unstable with the gain for 0.8", color=fs.darker(fs.MECH["2T"], 0.8), ha="center", size=7)
    fs.spheres(ax, [0.8], [GAIN / 1e7], ca, s=18, zorder=5)
    ax.set_xlabel(r"$V/V_\mathrm{c}$")
    ax.set_ylabel(r"$K_\mathrm{p}$ ($10^{7}$ V/m)")
    fs.panel(ax, "a", r"gains along the acceleration, $K_\mathrm{d}=4\times10^{5}$ V s/m", fontsize=8)

    # (b) against Kd
    x = kd / 1e5
    bx.set_xlim(0.8, 7.2)
    bx.set_ylim(0, 7.0)
    fs.shade(bx)
    q = np.linspace(x[0], x[-1], 400)
    for y, c, ls, lw in ((s["nom"][:, -1], fs.EDGE, "-", 1.0), (s["knom"], fs.EDGE, (0, (4, 1.6)), 1.0), (s["K"][:, -1], ca, "-", 1.3), (s["k_all"], cc, (0, (4, 1.6)), 1.2)):
        bx.plot(q, PchipInterpolator(x, y / 1e7)(q), color=c, ls=ls, lw=lw, zorder=3 if c != fs.EDGE else 2)
    fs.spheres(bx, x, s["K"][:, -1] / 1e7, ca, s=8, zorder=4)
    fs.spheres(bx, x, s["k_all"] / 1e7, cc, s=8, zorder=4)
    bx.set_xlabel(r"$K_\mathrm{d}$ ($10^{5}$ V s/m)")
    fs.panel(bx, "b", r"one speed, $0.8V_\mathrm{c}$, and all speeds", fontsize=8)
    h = [Patch(fc=fs.FILL, ec=fs.EDGE, lw=0.9), Line2D([], [], color=fs.EDGE, lw=1.0, ls=(0, (4, 1.6))), Line2D([], [], color=ca, lw=1.3), Line2D([], [], color=cc, lw=1.2, ls=(0, (4, 1.6)))]
    fig.legend(h, ["stable (nominal)", "nominal, all speeds", r"$\beta=3$, each speed", r"$\beta=3$, one gain for all speeds"], loc="upper center",
               bbox_to_anchor=(0.53, 1 - 2.34 / H), ncol=4, columnspacing=0.8, handletextpad=0.35, handlelength=1.7, fontsize=7.5)

    # (c) variance shares
    bars = [(lab, shares(t, "%s_0" % c, r), m) for c, lab in REF for r, m in [pooled(tmp, c)]] + [(lab, shares(tv, "tube_%d" % i), float(np.median(tv["m_dir_%d" % i]))) for i, lab in enumerate(TUBE)]
    ypos = np.array([0, 1, 2, 3.7, 4.7, 5.7])
    left = np.zeros(len(bars))
    for p, (n, lab) in enumerate(PARTS):
        w = 100 * np.array([b[1][p] for b in bars])
        cx.barh(ypos, w, left=left, height=0.74, color=fs.VAR[n], ec="white", lw=0.6, zorder=2)
        for y, a, z in zip(ypos, left, w):
            if z > (15.5 if n == "vehicle" else 8.5):
                cx.text(a + 0.5 * z, y, lab, ha="center", va="center", fontsize=6.5, color="white" if n in ("ks", "vehicle", "V") else "black", zorder=3)
        left += w
    cx.set_xlim(0, 119)
    cx.set_ylim(6.3, -0.75)
    for y, b in zip(ypos, bars):
        cx.text(109.5, y, "%.0f%%" % b[2], ha="center", va="center", fontsize=8, color=fs.darker(ca, 0.9))
    cx.axvline(100, color="#2b2b2b", lw=0.7)
    cx.set_xticks([0, 25, 50, 75, 100])
    cx.set_yticks(ypos, [b[0] for b in bars])
    cx.tick_params(axis="y", length=0)
    cx.text(-0.215, 0.5 * (ypos[0] + ypos[2]), "reference", rotation=90, ha="center", va="center", fontsize=8, transform=cx.get_yaxis_transform())
    cx.text(-0.215, 0.5 * (ypos[3] + ypos[5]), "tube", rotation=90, ha="center", va="center", fontsize=8, transform=cx.get_yaxis_transform())
    cx.set_xlabel(r"share of var $\ln K_\mathrm{p}^{*}$ (%)", x=0.42)
    fs.panel(cx, "c", r"what sets $K_\mathrm{p}^{*}$, and the $\beta=3$ margin", fontsize=8)

    # (d) scatter against the critical frequency
    dx.set_xscale("log")
    dx.set_yscale("log")
    dx.set_xlim(0.55, 72)
    dx.set_ylim(0.018, 0.42)
    fs.shade(dx)
    dx.axvspan(0.55, 3.0, color=fs.BAND_ALL, alpha=0.45, lw=0, zorder=0)
    keys = []
    for key, mk, c, lab in (("v030_0", "^", ca, r"$0.3\,V_\mathrm{c}$"), ("v080_0", "o", ca, r"$0.8\,V_\mathrm{c}$"), ("v125_0", "s", ca, r"$1.25\,V_\mathrm{c}$"),
                            ("tube_0", "o", fs.VAR["C"], "tube, ideal"), ("tube_1", "D", fs.VAR["C"], "tube, lag"), ("tube_2", "v", fs.VAR["C"], "tube, current")):
        d = tv if key.startswith("tube") else t
        dx.plot(d["f_ratio_" + key], d["f_guideway_" + key], ls="none", marker=mk, ms=3.6, mfc=c, mec=fs.darker(c, 0.55), mew=0.5, zorder=3)
        keys.append(Line2D([], [], ls="none", marker=mk, ms=3.6, mfc=c, mec=fs.darker(c, 0.55), mew=0.5, label=lab))
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    for a, tk in ((dx.xaxis, (1, 3, 10, 30)), (dx.yaxis, (0.02, 0.05, 0.1, 0.2, 0.4))):
        a.set_major_locator(FixedLocator(tk))
        a.set_major_formatter(FixedFormatter(["%g" % z for z in tk]))
        a.set_minor_formatter(NullFormatter())
    dx.set_xlabel(r"critical / cut-on frequency")
    dx.set_ylabel(r"guideway std of $\ln K_\mathrm{p}^{*}$")
    lk = dict(handletextpad=0.1, labelspacing=0.2, borderaxespad=0.3, fontsize=7)
    dx.add_artist(dx.legend(handles=keys[:3], loc="lower left", **lk))
    dx.legend(handles=keys[3:], loc="upper right", **lk)
    fs.panel(dx, "d", "scatter due to the guideway", fontsize=8)
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_range_tube.pdf"))
