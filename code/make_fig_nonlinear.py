"""Figure: nonlinear response at the stability boundary, V/Vc = 0.8 (nonlinear_check.py), and gains admitted by a limited voltage at V/Vc = 0.8
(nonlinear_voltage.py; combined failure event: combined_event.py).  Supplement S13; the steel tube is in Fig. 5(f), make_fig_tube.py.

Usage:  python make_fig_nonlinear.py [results dir] [figure dir]
Inputs (results dir): nonlinear_check/onset_*.csv (time histories; if absent, the cache envelopes.npz is used),
                  nonlinear_check/basin.csv, nonlinear_voltage.npz, combined_event.npz
Output: fig_nonlinear_v080.pdf
"""
import sys, os, csv, glob
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import figstyle as fs

SPAN = 16.0
GAP_MM = 15.0
# (label of the run, legend text, colour, line style)
CURVES = [("onset_Kd3.25e+05_f0.98", r"$3.25$, $0.98K_\mathrm{p}^{*}$", "#9a9a9a", "-"),
          ("onset_Kd3.25e+05_f1.00", r"$3.25$, $1.005K_\mathrm{p}^{*}$", fs.MECH["hopf"], (0, (4, 1.5))),
          ("onset_Kd3.25e+05_f1.05", r"$3.25$, $1.05K_\mathrm{p}^{*}$", fs.MECH["hopf"], "-"),
          ("onset_Kd4.25e+05_f1.05", r"$4.25$, $1.05K_\mathrm{p}^{*}$", "#6baed6", "-"),
          ("onset_Kd5.25e+05_f1.05", r"$5.25$, $1.05K_\mathrm{p}^{*}$", fs.MECH["static"], "-"),
          ("onset_Kd1.75e+05_f1.05", r"$1.75$, $1.05K_\mathrm{p}^{*}$", fs.MECH["2T"], "-")]
ROW_STYLE = {175000.0: (fs.MECH["2T"], "s", r"$1.75$ ($2T$ band)"), 250000.0: (fs.MECH["hopf"], "o", r"$2.5$ (rising branch)"),
             325000.0: ("#08306b", "D", r"$3.25$ (rising branch)"), 425000.0: ("#6baed6", "^", r"$4.25$ (tip)"),
             525000.0: (fs.MECH["static"], "v", r"$5.25$ (upper branch)")}


def envelopes(tmp):
    d = os.path.join(tmp, "nonlinear_check")
    cache = os.path.join(d, "envelopes.npz")
    files = [os.path.join(d, c[0] + ".csv") for c in CURVES]
    if all(os.path.exists(f) for f in files):
        out = {}
        for c, f in zip(CURVES, files):
            x, e = [], []
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    x.append(float(r["distance_m"]))
                    e.append(abs(float(r["gap_perturbation_m"])))
            x, e = np.asarray(x), np.asarray(e)
            k = (x // SPAN).astype(int)
            env = np.zeros(k.max() + 1)
            np.maximum.at(env, k, e)
            out[c[0]] = env
        np.savez(cache, **out)
        return out
    return dict(np.load(cache))


def draw(tmp):
    env = envelopes(tmp)
    with open(os.path.join(tmp, "nonlinear_check", "basin.csv"), newline="") as fh:
        basin = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    small = plt.rcParams["legend.fontsize"]
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, 5.15))
    top = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], left=0.095, right=0.985, top=0.95, bottom=0.605, wspace=0.27)
    low = fig.add_gridspec(1, 1, left=0.095, right=0.985, top=0.375, bottom=0.078)
    ax, bx, cx = fig.add_subplot(top[0]), fig.add_subplot(top[1]), fig.add_subplot(low[0])

    # (a) envelope of the gap perturbation along the guideway
    ax.set_yscale("log")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(1e-4, 40)
    fs.shade(ax)
    ax.axhspan(GAP_MM, 40, facecolor=fs.BAND, edgecolor=fs.BAND_HATCH, hatch="////", lw=0, zorder=0.5)
    ax.axhline(GAP_MM, color="#444444", lw=0.7, zorder=1)
    fs.inline(ax, 12.1, 23, "contact (nominal gap 15 mm)", color="#444444", size=small, ha="right",
              va="center", w=2.6)
    for lab, text, col, ls in CURVES:
        e = env[lab] * 1e3
        x = (np.arange(len(e)) + 0.5) * SPAN / 1e3
        contact = e[-1] > 0.9 * GAP_MM
        if not contact:
            e, x = e[:-8], x[:-8]          # the last spans approach the end of the finite guideway
        ax.plot(x, np.maximum(e, 1e-5), color=col, ls=ls, lw=1.15, label=text, zorder=3)
        if contact:
            fs.spheres(ax, [x[-1]], [GAP_MM], col, s=24, zorder=5)
    ax.set_xlabel("Distance travelled (km)")
    ax.set_ylabel(r"Largest $|\Delta-\Delta_\mathrm{ref}|$ per span (mm)", labelpad=1)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.13, -0.2), ncol=3, borderaxespad=0.0, columnspacing=0.8,
              labelspacing=0.25, handlelength=1.7, handletextpad=0.4,
              title=r"run: $K_\mathrm{d}$ ($10^{5}$ V s/m), $K_\mathrm{p}$", title_fontsize=small, alignment="left")
    fs.panel(ax, "a", "growth of a 0.01 mm perturbation")

    # (b) largest initial offset without contact, below the boundary
    bx.set_xlim(0.15, 1.0)
    bx.set_ylim(0, 3.6)
    bx.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    fs.shade(bx)
    short = {175000.0: r"1.75 ($2T$)", 250000.0: "2.5", 325000.0: "3.25", 425000.0: "4.25 (tip)",
             525000.0: "5.25 (upper)"}
    for kd, (col, mk, text) in ROW_STYLE.items():
        rs = sorted([r for r in basin if r["Kd"] == kd], key=lambda r: r["factor"])
        f = np.array([r["factor"] for r in rs])
        z = np.array([r["z_crit_mm"] for r in rs])
        fin = np.isfinite(z)
        bx.plot(f[fin], z[fin], color=col, lw=1.1, zorder=3)
        fs.spheres(bx, f[fin], z[fin], col, s=20, marker=mk, zorder=5)
        for fi in f[~fin]:
            bx.annotate("", xy=(fi, 3.45), xytext=(fi, 3.05), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9,
                                                                            mutation_scale=7), zorder=4)
            # off scale (no contact up to the upper end of the bisection): open marker at the top of the axis
            bx.scatter([fi], [3.0], s=20, marker=mk, facecolors="white", edgecolors=col, linewidths=0.9, zorder=5)
        z0 = 3.0 if not np.isfinite(z[0]) else z[0]
        fs.inline(bx, f[0] - 0.025, z0, short[kd], color=fs.darker(col, 0.85), size=small, ha="right")
    fs.inline(bx, 0.525, 3.28, "off scale: no\ncontact up to 5 mm", color=fs.darker(fs.MECH["2T"], 0.85), size=small,
              va="center", linespacing=0.95)
    fs.inline(bx, 0.17, 0.16, "labels: row $K_\\mathrm{d}$\n($10^{5}$ V s/m)", color=fs.TEXT_GREY, size=small,
              va="bottom", linespacing=0.95)
    bx.set_xlabel(r"Proportional gain ratio $K_\mathrm{p}/K_\mathrm{p}^{*}$")
    bx.set_ylabel("Largest offset without contact (mm)", labelpad=2)
    fs.panel(bx, "b", "region of attraction")
    plane(cx, tmp, small)
    return fig


def plane(cx, tmp, small):
    """(c) gain plane at V/Vc = 0.8: pooled beta = 3 frontier and largest Kp that tolerates an offset of 1 mm with a limited voltage."""
    D = np.load(os.path.join(tmp, "nonlinear_voltage.npz"))
    kd, _, f3 = D["big"]
    U, z1 = D["umax"], D["gain_0"][:, :, 0] / 1e7
    cx.set_xlim(0, 6.6)
    cx.set_ylim(0.9, 6.75)
    fs.shade(cx)
    fs.stable_domain(cx, fs.nominal_map(tmp, "0p80"))
    fs.row_plot(cx, f3 / 1e7, kd / 1e5, color=fs.BETA_ALL[3], lw=1.5, zorder=3)
    for n, (u, col, text) in enumerate(zip(U, PLANE_COL, ("1 kV", "3 kV", "10 kV", None, "no limit"))):
        if text is None:                                                   # 30 kV: hardly different from no limit
            continue
        fs.row_plot(cx, z1[:, n], kd / 1e5, color=col, lw=1.15, zorder=4)
        fs.spheres(cx, z1[:, n], kd / 1e5, col, s=9, zorder=5)
        fs.inline(cx, (z1[-1, n], z1[-1, n], 4.12, 0, 4.66)[n], 6.35, text, color=col, size=small, ha="center" if n < 4 else "left", va="center")
    E = np.load(os.path.join(tmp, "combined_event.npz"))                   # beta = 3 frontier of the combined event, 3 and 10 kV
    ke = E["rows_v080"] / 1e5
    for n, u in enumerate(E["umax_v080"]):
        col = PLANE_COL[int(np.argmin(np.abs(U - u)))]
        ye = np.array([E["v080_event_%d_%d" % (j, n)][1] for j in range(len(ke))]) / 1e7
        for m in (ke < 2.0, (ke > 2.0) & (ke < 4.0), ke > 4.0):              # rows computed in three groups
            cx.plot(ye[m], ke[m], color=col, lw=0.9, ls=(0, (3, 1.5)), zorder=6)
        cx.scatter(ye, ke, s=13, marker="D", facecolors="white", edgecolors=col, linewidths=0.9, zorder=7)
    fs.inline(cx, f3[-1] / 1e7 - 0.14, 6.35, r"$\beta=3$", color=fs.BETA_ALL[3], size=small, ha="center", va="center")
    cx.scatter([3.3], [1.62], s=13, marker="D", facecolors="white", edgecolors=PLANE_COL[2], linewidths=0.9, zorder=7)
    fs.inline(cx, 3.5, 1.4, "combined event,\n" + r"$\beta=3$, 3 and 10 kV", color=fs.darker(PLANE_COL[2], 0.85), size=small, ha="left", va="center", linespacing=0.95)
    fs.inline(cx, 4.35, 2.55, "nominal\nboundary", color=fs.EDGE, size=small, ha="left", va="center", linespacing=0.95)
    cx.set_xlabel(r"Proportional gain $K_\mathrm{p}$ ($10^{7}$ V/m)")
    cx.set_ylabel(r"Derivative gain $K_\mathrm{d}$ ($10^{5}$ V s/m)", labelpad=3)
    cx.set_yticks([1, 2, 3, 4, 5, 6])
    fs.panel(cx, "c", "gains that tolerate 1 mm")


PLANE_COL = ("#9ecae1", "#5a9bd4", "#2f6fb0", "#123f7a", "#111111")


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_nonlinear_v080.pdf"))
