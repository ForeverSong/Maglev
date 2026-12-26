"""Figure: the beta = 3 frontier before and after a commissioning test of the built line (measurement_update.py).

(a) frontiers on the gain plane at V/Vc = 0.8: without measurement, and updated with the measured deflection, frequency and
    damping (median line and 5-95 % of the lines); (b) median margin for the median line as measurements are added, at the
    three speeds; (c) the same with all three measurements against the size of the measurement errors.

Usage:  python make_fig_measurement_update.py [results dir] [figure dir]
Inputs (results dir; result files carry the tag of results.py): measurement_update_{v080,v030,v125}.npz, value_of_information_mis_*.npz
        (guideway known), speed_map_0p80.npz, and through pooled_best.py the pooled frontiers of the paper
Output: fig_measurement_update.pdf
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

NEW = "#2f7f5f"                                     # after the measurement
BEFORE, KNOWN = fs.BETA_ALL[3], fs.BETA_VEH[3]      # all variables unknown; only the vehicle level left
CASES = (("v030", "0.3", "^", "#9bcbb0"), ("v080", "0.8", "o", "#4f9f7c"), ("v125", "1.25", "s", "#1d5a42"))
STEPS = (("none", "no measurement"), ("d", "deflection"), ("f", "frequency"), ("x", "damping"), ("df", "deflection, frequency"), ("dfx", "all three"), (None, "guideway known"))
SCALE = (("dfx*0.25", 0.25), ("dfx*0.5", 0.5), ("dfx", 1.0), ("dfx*2", 2.0), ("dfx*4", 4.0))


def margins(tmp, case):
    """Median over the rows of the margin of the median line, for every scenario and for a known guideway."""
    d = np.load(results.path(tmp, "measurement_update_" + case))
    m = 100 * np.median(1 - np.median(d["F"], axis=2) / d["kdet"][:, None], axis=0)
    out = dict(zip([str(s) for s in d["scenarios"]], m))
    q = np.load(results.path(tmp, "value_of_information_mis_" + case))
    out[None] = 100 * np.median(1 - q["all_known"] / q["kdet"])
    return out


def draw(tmp):
    d = np.load(results.path(tmp, "measurement_update_v080"))
    F = d["F"][:, [str(s) for s in d["scenarios"]].index("dfx"), :]
    fv = np.load(results.path(tmp, "frontier_vehicle_v080"))
    KDF, kd = fv["KDF"], fv["KDF"] / 1e5
    j = np.array([int(np.argmin(np.abs(KDF - x))) for x in d["KDF"]])
    ok = np.zeros(len(KDF), bool)
    ok[j] = True
    full = lambda v: np.array([v[list(j).index(i)] if i in set(j) else np.nan for i in range(len(KDF))])        # noqa: E731
    med, lo, hi = full(np.median(F, axis=1)), full(np.quantile(F, 0.05, axis=1)), full(np.quantile(F, 0.95, axis=1))
    before, dd = full(pb.surrogate(tmp, "v080")["p3"][j]), pb.direct(tmp, "v080")
    jd = np.array([int(np.argmin(np.abs(KDF - x))) for x in dd["rows"]])
    before[jd] = dd["est"][1]

    H = 2.95
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, H))
    b0, h0 = 0.74 / H, (H - 0.74 - 0.24) / H
    ax = fig.add_axes([0.07, b0, 0.315, h0])
    bx = fig.add_axes([0.575, b0, 0.175, h0])
    cx = fig.add_axes([0.842, b0, 0.143, h0])

    # (a) gain plane
    ax.set_xlim(0, 6.4)
    ax.set_ylim(0.88, 6.12)
    fs.shade(ax)
    for a_, b_ in fs.bands(KDF, ok):
        fs.hband(ax, a_ / 1e5, b_ / 1e5)
    fs.stable_domain(ax, fs.nominal_map(tmp, "0p80"))       # after the bands: the nominal boundary runs on through them
    for s in fs.segments(ok):
        yy, x0 = fs.curve(kd[s], lo[s] / 1e7)
        ax.fill_betweenx(yy, x0, fs.curve(kd[s], hi[s] / 1e7)[1], color=fs.lighter(NEW, 0.62), alpha=0.85, lw=0, zorder=1.6)
        fs.row_plot(ax, med[s] / 1e7, kd[s], color=NEW, lw=1.5, zorder=3.2)
        fs.row_plot(ax, before[s] / 1e7, kd[s], color=BEFORE, lw=1.3, zorder=3)
    fs.spheres(ax, before[jd] / 1e7, kd[jd], BEFORE, s=7, zorder=3.1)
    ax.set_xlabel(r"$K_\mathrm{p}$ ($10^{7}$ V/m)")
    ax.set_ylabel(r"$K_\mathrm{d}$ ($10^{5}$ V s/m)")
    fs.panel(ax, "a", r"$\beta=3$ frontier, $V/V_\mathrm{c}=0.8$")

    # (b) which measurement
    M = {c[0]: margins(tmp, c[0]) for c in CASES}
    y = np.arange(len(STEPS))[::-1]
    bx.set_xlim(0, 45)
    bx.set_ylim(-0.6, len(STEPS) - 0.4)
    fs.shade(bx)
    for yy in y:
        bx.axhline(yy, color="#c9d1da", lw=0.5, zorder=1)
    kw = dict(ls="none", mew=0.5, zorder=4)
    for case, lab, mk, col in CASES:
        for (s, _), yy in zip(STEPS, y):
            c = BEFORE if s == "none" else KNOWN if s is None else NEW
            f_ = {"v030": 0.6, "v080": 0.25, "v125": 0.0}[case]
            bx.plot(M[case][s], yy, marker=mk, ms=4.6, mfc=fs.lighter(c, f_) if f_ else c, mec=fs.darker(c, 0.55), **kw)
    bx.set_yticks(y)
    bx.set_yticklabels([t for _, t in STEPS])
    bx.tick_params(axis="y", length=0)
    bx.set_xlabel("Median margin (%)")
    fs.panel(bx, "b", "what to measure", dx=-0.5)

    # (c) how accurately
    cx.set_xscale("log", base=2)
    cx.set_xlim(0.2, 5)
    cx.set_ylim(0, 40)
    fs.shade(cx)
    cx.axvline(1.0, color=fs.TEXT_GREY, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    for case, lab, mk, col in CASES:
        f_ = {"v030": 0.6, "v080": 0.25, "v125": 0.0}[case]
        c = fs.lighter(NEW, f_) if f_ else NEW
        cx.plot([x for _, x in SCALE], [M[case][s] for s, _ in SCALE], color=c, lw=1.2, marker=mk, ms=4.0, mfc=c, mec=fs.darker(NEW, 0.55), mew=0.5, zorder=3)
    cx.set_xticks([0.25, 1, 4])
    cx.set_xticklabels(["¼", "1", "4"])
    cx.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cx.set_xlabel("Error scale")
    cx.set_ylabel("Median margin (%)", labelpad=1.5)
    fs.panel(cx, "c", "accuracy")

    g = "#8b8b8b"
    h = [Patch(fc=fs.FILL, ec=fs.EDGE, lw=0.9), Line2D([], [], color=BEFORE, lw=1.3), Line2D([], [], color=NEW, lw=1.5), Patch(fc=fs.lighter(NEW, 0.55), ec="none"), fs.band_handle()] \
        + [Line2D([], [], ls="none", marker=mk, ms=4.6, mfc=fs.lighter(g, {"v030": 0.6, "v080": 0.25, "v125": 0.0}[c]) if c != "v125" else g, mec=fs.darker(g, 0.55), mew=0.5)
           for c, _, mk, _ in CASES]
    lab = ["stable (nominal)", "no measurement", "after measurement, median line", "5–95% of the lines", "mechanism switches"] + [r"$V/V_\mathrm{c}=%s$" % c[1] for c in CASES]
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.53, -0.015), ncol=4, columnspacing=0.8, handletextpad=0.4, labelspacing=0.3, handlelength=1.4)
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_measurement_update.pdf"))
