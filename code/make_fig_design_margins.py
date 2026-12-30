"""Figure: reliability index attained along the boundary when the gains keep a fixed relative margin m to
the deterministic boundary, at V/Vc = 0.3, 0.8 and 1.25.  Vehicle level: classifier samples, as in Table S12 (extra_checks.py); all
variables: surrogates of the two double loops (design_margins.py).  Indices above CAP are drawn inside the green band.

Usage:  python make_fig_design_margins.py [results dir] [figure dir]
Input:  design_margins[_TAG].npz, extra_checks[_TAG].npz (results dir)
Output: fig_design_margins.pdf
"""
import sys, os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import figstyle as fs

SPEEDS = (("0p30", r"$V/V_\mathrm{c}=0.3$", (0.45, 2.55)), ("0p80", r"$V/V_\mathrm{c}=0.8$", (0.88, 6.12)),
          ("1p25", r"$V/V_\mathrm{c}=1.25$", (0.75, 4.55)))
SHOW_VEH = (0.10, 0.15, 0.20)                       # margins drawn (the file also holds 5 % and 20 % / all)
SHOW_ALL = (0.30, 0.40)
VEH_RAMP = ("#7fb0da", "#2a6aa8", "#0b2f63")
ALL_RAMP = ("#e58a3c", "#8a2f0c")
CAP, XMAX = 4.5, 5.0
NOFAIL = "#d3e6d6"                                  # band of beta values above CAP


def draw(tmp):
    D = np.load(os.path.join(tmp, results.name("design_margins")))
    X = np.load(os.path.join(tmp, results.name("extra_checks")))
    cap = CAP
    small = plt.rcParams["legend.fontsize"]
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH, 2.85))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.70, bottom=0.15, wspace=0.2)
    for n, (ax, (tag, title, ylim)) in enumerate(zip(axes, SPEEDS)):
        KDF = D["KDF_" + tag] / 1e5
        ax.set_xlim(0, XMAX)
        ax.set_ylim(*ylim)
        fs.shade(ax)
        ax.axvspan(cap, XMAX, facecolor=NOFAIL, edgecolor="none", lw=0, zorder=0.55)
        vv = D["valid_veh_" + tag].astype(bool)
        for lo, hi in fs.bands(D["KDF_" + tag], vv):
            fs.hband(ax, lo / 1e5, hi / 1e5)
        for b in (2, 3):
            ax.axvline(b, color=fs.TEXT_GREY, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
        for key, ramp, ms, lw, mm, show in (("beta_veh_", VEH_RAMP, "o", 1.15, D["M_VEH"], SHOW_VEH),
                                            ("beta_all_", ALL_RAMP, "s", 1.3, D["M_ALL"], SHOW_ALL)):
            B = D[key + tag]
            if key == "beta_veh_":
                c_ = {"0p30": "v030", "0p80": "v080", "1p25": "v125"}[tag]
                assert np.allclose(X["rows_" + c_], D["KDF_" + tag][vv]) and np.allclose(X["margins"], mm)
                B = np.full(B.shape, np.nan)
                B[:, vv] = X["beta_" + c_]
            for c, m in enumerate(show):
                i = int(np.argmin(np.abs(mm - m)))
                ramp_c = ramp[c]
                b = B[i].copy()
                b[b > cap] = 0.5 * (cap + XMAX) if key == "beta_veh_" else cap + 0.12      # inside the band, the two levels side by side
                good = ~np.isnan(B[i])
                for s in fs.segments(good):
                    ax.plot(b[s], KDF[s], color=ramp_c, lw=lw, zorder=3, solid_joinstyle="round")
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_xlabel(r"Reliability index $\beta$ attained")
        if n == 0:
            ax.set_ylabel(r"$K_\mathrm{d}$ ($10^{5}$ V s/m)")
        fs.panel(ax, "abc"[n], title)
    from matplotlib.patches import Patch
    hv = [Line2D([], [], color=c, lw=1.4) for c in VEH_RAMP]
    ha = [Line2D([], [], color=c, lw=1.4) for c in ALL_RAMP]
    # three legends side by side, each placed after the measured right edge of the previous one
    specs = [(hv, ["%.0f%%" % (100 * m) for m in SHOW_VEH], dict(title=r"vehicle level, margin $m$", ncol=3)),
             (ha, ["%.0f%%" % (100 * m) for m in SHOW_ALL], dict(title=r"all variables, margin $m$", ncol=2)),
             ([fs.band_handle(), Patch(fc=NOFAIL, ec="none")],
              ["mechanism switches", r"$\beta>4.5$ (not to scale)"], dict(ncol=1, labelspacing=0.25))]
    x = 0.07
    fig.canvas.draw()
    for h_, l_, kw in specs:
        leg = fig.legend(h_, l_, loc="lower left", bbox_to_anchor=(x, 0.80), columnspacing=0.6, handlelength=1.2,
                         handletextpad=0.5, title_fontsize=small, alignment="left", **kw)
        x = leg.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width + 0.012
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_design_margins.pdf"))
