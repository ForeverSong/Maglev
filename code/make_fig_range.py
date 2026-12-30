"""Figure of Supplement S10: speeds passed during an acceleration on the reference guideway.

(a) Row Kd = 4.0e5 V s/m: nominal boundary and pooled beta = 3 frontier against speed, the largest constant gain that meets beta = 3 over all speeds, and
    the gain of the example in Supplement S6.  (b) The same against Kd: single speed 0.8 Vc and all speeds.

Usage:  python make_fig_range.py [results dir] [figure dir]
Input (results dir): speedrange_<tag>.npz (analyse_speedrange.py)
Output: fig_range.pdf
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

ROW, GAIN = 4.0e5, 4.3e7                     # row of panel (a) and gain of the example


def draw(tmp):
    from scipy.interpolate import PchipInterpolator
    s = np.load(results.path(tmp, "speedrange"))
    H = 2.42
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, H))
    g = fig.add_gridspec(1, 2, wspace=0.22, top=1 - 0.22 / H, bottom=1 - 1.95 / H, left=0.085, right=0.985)
    ax, bx = fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1])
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
    fs.panel(ax, "a", r"during acceleration, $K_\mathrm{d}=4\times10^{5}$ V s/m", fontsize=8)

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
    fig.legend(h, ["stable (nominal)", "nominal, all speeds", r"$\beta=3$, each speed", r"$\beta=3$, one gain for all speeds"], loc="lower center",
               bbox_to_anchor=(0.53, 0.0), ncol=4, columnspacing=0.8, handletextpad=0.35, handlelength=1.7, fontsize=7.5)
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_range.pdf"))
