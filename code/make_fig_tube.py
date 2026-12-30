"""Figure: evacuated steel tube at 1000 km/h (Section 6.1), wall of 22 mm with the loss factor of steel, vehicle with suspension and amplifier lag.

(a) Gain plane: nominal boundary, pooled beta = 3 frontier and annual frontier for 1e-3; dashed, viscous damping.
(b) Margins of the vehicle level (beta = 3 and annual target), the pooled beta = 3 frontier and the annual frontier.
(c) Shares of the variance of ln Kp* (grey: interactions of the guideway variables).
(a)-(c) and the frontier of the stability in (f): the 41 rows of tube_dense.py; variants, test and combined event: ten of them.
(d) Median beta = 3 margins, vehicle level and pooled, for the base case and its variants; bars: range over the rows.
(e) Commissioning test: admissible gain (beta = 3) of the simulated lines on the row of the example, relative to that before the test.
(f) beta = 3 frontiers of the stability, of the settling of an offset to 5 % within 1 s, and of the combined event with a limited voltage, relative to the nominal boundary.

Usage:  python make_fig_tube.py [results dir] [figure dir]
Inputs (results dir): tube_loss_<tag>.npz (tube_loss.py), tube_shell_<tag>.npz (analyse_tube_shell.py), tube_steel_<tag>.npz (tube_steel.py),
tube_dense_<tag>.npz and tube_dense_nominal.npz (tube_dense_report.py), tube_design_<tag>.npz (tube_design.py), tube_event_<tag>.npz (tube_event.py),
tube_settle_<tag>.npz (tube_settle.py)
Output: fig_tube.pdf
"""
import sys, os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import figstyle as fs

PARTS = (("EI", r"$E$"), ("rhoA", r"$\rho$"), ("zeta", r"$\eta_\mathrm{w}$"), ("ks", r"$k_\mathrm{s}$"), ("V", r"$V$"), ("vehicle", "vehicle"))
YEAR = "#3f6b3a"                                                         # annual frontier
DASH = (0, (3.5, 1.5))
VOLT = ("#5a9bd4", "#123f7a")                                            # 1 and 3 kV
DECAY = "#7b3f98"                                                        # requirement on the settling
LABELS = (("vehicle", 0.42, None), ("EI", 0.56, None), ("interactions", 0.85, 62), ("rhoA", 1.0, None), ("EI", 1.6, None), ("rhoA", 2.6, None), ("zeta", 2.6, None))   # names in (c), their Kd and height


def row_shares(share, first, names):
    """Shares per row (part, row) in the order of PARTS and the rest (interactions of the guideway variables)."""
    v = {n: share * np.clip(x, 0.0, None) for n, x in zip(names, first)}
    tot = np.maximum(sum(v.values()), share)
    v = {n: x * share / tot for n, x in v.items()}
    v["vehicle"] = 1.0 - share
    a = np.array([v[n] for n, _ in PARTS])
    return a, 1.0 - a.sum(axis=0)


def variants(tl, tv, ts):
    """Name, vehicle-level and pooled beta = 3 margins per row."""
    i = list(tl["betas"]).index(3.0)
    out = [("base case", tl["veh_loss"][i], tl["m_all_loss"]), ("viscous damping", tl["veh_tail"][i], tl["m_all_tail"]),
           ("ideal voltage", tv["m_veh_22_0"], tv["m_all_22_0"]), ("current command", tv["m_veh_22_2"], tv["m_all_22_2"])]
    for kc in ("50", "200", "1000"):
        if "kc%s_m_all" % kc in ts.files:
            out.append((r"$K_\mathrm{c}=%s\,\Omega$" % kc, ts["kc%s_veh" % kc], ts["kc%s_m_all" % kc]))
    return out


def draw(tmp):
    tl, tv, ts, td, te, tn, tq = (np.load(results.path(tmp, x)) for x in ("tube_loss", "tube_shell", "tube_steel", "tube_design", "tube_event", "tube_dense", "tube_settle"))
    H = 6.55
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, H))
    top = fig.add_gridspec(1, 2, wspace=0.24, top=1 - 0.22 / H, bottom=1 - 2.0 / H, left=0.09, right=0.985)
    bot = fig.add_gridspec(1, 2, wspace=0.46, width_ratios=[1.12, 1.0], top=1 - 2.92 / H, bottom=1 - 4.34 / H, left=0.09, right=0.985)
    low = fig.add_gridspec(1, 2, wspace=0.24, top=1 - 5.03 / H, bottom=0.41 / H, left=0.09, right=0.985)
    ax, bx, cx, dx, ex, gx = (fig.add_subplot(g) for g in (top[0, 0], top[0, 1], bot[0, 0], bot[0, 1], low[0, 0], low[0, 1]))
    k3 = list(td["year_targets"]).index(1e-3)
    x, i3 = tl["rows"] / 1e4, list(tl["betas"]).index(3.0)
    cv, ca = fs.BETA_VEH[3], fs.BETA_ALL[3]
    tk = (0.3, 0.5, 1, 2, 3)
    xd, nd, k5 = tn["rows"] / 1e4, tn["nom"], list(tn["year_targets"]).index(1e-3)                              # the 41 rows of the base case

    def kd_axis(a):
        a.set_xscale("log")
        a.set_xlim(0.27, 3.35)
        a.xaxis.set_major_locator(FixedLocator(tk))
        a.xaxis.set_major_formatter(FixedFormatter(["%g" % z for z in tk]))
        a.xaxis.set_minor_locator(NullLocator())
        a.set_xlabel(r"$K_\mathrm{d}$ ($10^{4}$ V s/m)")

    # (a) gain plane
    kd_axis(ax)
    ax.set_yscale("log")
    ax.set_ylim(0.9e4, 5.5e6)
    fs.shade(ax)
    div = 1.19e4                                                         # divergence boundary R sqrt(M g/C)
    fine = np.load(os.path.join(tmp, "tube_dense_nominal.npz"))              # nominal boundary on a fine grid of Kd
    xf, nf = fine["fine"] / 1e4, fine["nom_fine"]
    ax.fill_between(xf, div, nf, color=fs.FILL, lw=0, zorder=0.5)
    ax.plot(xd, np.full(len(xd), div), color=fs.EDGE, lw=0.8, zorder=2)
    ax.plot(xf, nf, color=fs.EDGE, lw=1.1, zorder=2)
    ax.plot(x, tl["nom_tail"], color=fs.EDGE, lw=0.8, ls=DASH, zorder=2)
    ax.plot(x, tl["nom_tail"] * (1 - tl["m_all_tail"] / 100), color=ca, lw=0.8, ls=DASH, zorder=2.5)
    ax.plot(xd, nd * (1 - tn["pooled"] / 100), color=ca, lw=1.3, zorder=3)
    ax.plot(xd, nd * (1 - tn["year_margins"][k5] / 100), color=YEAR, lw=1.2, zorder=3)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(r"$K_\mathrm{p}$ (V/m)", labelpad=2)
    fs.inline(ax, 0.62, 2.3e4, "stable (nominal)", color=fs.EDGE, size=7, ha="left")
    ax.legend([Line2D([], [], color=fs.TEXT_GREY, lw=1.1), Line2D([], [], color=fs.TEXT_GREY, lw=0.8, ls=DASH)], ["loss factor of steel", "viscous damping"],
              loc="upper left", fontsize=7, handlelength=1.9, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.4)
    fs.panel(ax, "a", "gain plane", fontsize=8)

    # (b) margins
    kd_axis(bx)
    bx.set_ylim(0, 55)
    fs.shade(bx)
    curves = ((tn["veh"][i3], cv, "-"), (tn["veh_year"][k5], cv, DASH), (tn["pooled"], ca, "-"), (tn["year_margins"][k5], YEAR, "-"))
    for y, c, ls in curves:
        bx.plot(xd, y, color=c, lw=1.3, ls=ls, zorder=3)
    bx.set_ylabel("margin (%)", labelpad=2)
    fs.panel(bx, "b", "margin below the boundary", fontsize=8)
    fig.legend([Line2D([], [], color=fs.EDGE, lw=1.1)] + [Line2D([], [], color=c, lw=1.3, ls=ls) for _, c, ls in curves],
               ["nominal", r"vehicle, $\beta=3$", r"vehicle, $10^{-3}$/year", r"random line, $\beta=3$", r"random line, $10^{-3}$/year"], loc="upper center",
               bbox_to_anchor=(0.53, 1 - 2.38 / H), ncol=5, columnspacing=0.6, handletextpad=0.3, handlelength=2.0, fontsize=7)

    # (c) shares
    a, rest = row_shares(tn["share"], tn["first"], [str(q) for q in tn["variables"]])
    kd_axis(cx)
    cx.set_xlim(xd[0], xd[-1])
    cx.set_ylim(0, 100)
    base, mid = np.zeros(len(xd)), {}
    parts = [(n, w, fs.VAR[n]) for (n, _), w in zip(PARTS, a)]
    parts.insert(len(parts) - 1, ("interactions", rest, "#d9d9d9"))
    for n, w, c in parts:
        cx.fill_between(xd, base, base + 100 * w, color=c, lw=0, zorder=2)
        cx.plot(xd, base + 100 * w, color="white", lw=0.6, zorder=2.5)
        mid[n] = (base + 50 * w, 100 * w)
        base = base + 100 * w
    lab = dict(PARTS, interactions="interactions")
    for n, at, y in LABELS:                                                # where the part is wide enough
        j = int(np.argmin(np.abs(xd - at)))
        cx.text(xd[j], mid[n][0][j] if y is None else y, lab[n], ha="center", va="center", fontsize=7, color="white" if n == "vehicle" else "black", zorder=3)
    cx.set_ylabel(r"share of var $\ln K_\mathrm{p}^{*}$ (%)", labelpad=2)
    fs.panel(cx, "c", r"what sets $K_\mathrm{p}^{*}$", fontsize=8)

    # (d) variants
    v = variants(tl, tv, ts)
    dx.set_xlim(0, 100)
    dx.set_ylim(len(v) - 0.45, -0.55)
    fs.shade(dx)
    for j, (n, veh, m) in enumerate(v):
        for y, c, o in ((veh, cv, -0.17), (m, ca, 0.17)):
            dx.plot([y.min(), y.max()], [j + o] * 2, color=fs.lighter(c, 0.35), lw=2.4, solid_capstyle="round", zorder=2)
            fs.spheres(dx, [np.median(y)], [j + o], c, s=17, zorder=4)
    dx.set_yticks(np.arange(len(v)), [q[0] for q in v], fontsize=7)
    dx.tick_params(axis="y", length=0)
    dx.set_xlabel(r"$\beta=3$ margin (%)")
    fs.panel(dx, "d", "base case and variants", fontsize=8)

    # (e) commissioning test on the row of the example
    g = 100 * (td["F0"] / td["prior0"] - 1)
    ex.set_xlim(-12, 42)
    fs.shade(ex)
    n, b = np.histogram(g, np.arange(-12, 43, 3))
    for h, a, z in zip(n, b[:-1], b[1:]):
        ex.bar(0.5 * (a + z), 100 * h / len(g), width=2.7, color=fs.lighter(ca, 0.25) if a >= 0 else "#b9b9b9", ec=ca if a >= 0 else "#777777", lw=0.6, zorder=2)
    top_e = 100 * n.max() / len(g) * 1.18
    ex.set_ylim(0, top_e)
    ex.axvline(0, color=fs.EDGE, lw=0.9, zorder=3)
    ex.axvline(g.mean(), color=ca, lw=1.1, ls=DASH, zorder=3)
    fs.inline(ex, g.mean() + 1.2, 0.92 * top_e, "mean +%.0f%%" % g.mean(), color=fs.darker(ca, 0.8), size=7, ha="left", va="center")
    fs.inline(ex, -11.3, 0.80 * top_e, "%.0f%%:\nlower\ngain" % (100 * (g < 0).mean()), color="#555555", size=7, ha="left", va="center", linespacing=0.95)
    ex.set_xlabel(r"change of $K_\mathrm{p}$ after the test (%)")
    ex.set_ylabel("lines (%)", labelpad=2)
    fs.panel(ex, "e", r"test of the built line, $K_\mathrm{d}=1.4$", fontsize=8)

    # (f) settling and limited voltage
    kd_axis(gx)
    gx.set_ylim(0, 1.18)
    fs.shade(gx)
    gx.fill_between([0.27, 3.35], 0, 1, color=fs.FILL, lw=0, zorder=0.5)
    gx.axhline(1.0, color=fs.EDGE, lw=1.0, zorder=2)
    s = te["f3"] / te["nom"]
    gx.plot(xd, 1 - tn["pooled"] / 100, color=ca, lw=1.3, zorder=3)
    fs.spheres(gx, x, s, ca, s=10, zorder=3.5)
    kt = list(tq["t_req"]).index(1.0)
    gx.plot(tq["rows0"] / 1e4, tq["0_%d_up" % kt] / tq["nom0"], color=DECAY, lw=1.3, zorder=3.2)
    for n in (1, 0):                                                     # with 10 kV the two frontiers coincide
        r = te["combined"][n] / te["stability"]
        m = r < 0.985                                                    # where the limit takes over, with the neighbouring row
        a = max(np.flatnonzero(m)[0] - 1, 0)
        gx.plot(x[a:], (r * s)[a:], color=VOLT[n], lw=1.0, ls=DASH, zorder=4)
        gx.scatter(x[m], (r * s)[m], s=13, marker="D", facecolors="white", edgecolors=VOLT[n], linewidths=0.9, zorder=5)
        fs.inline(gx, 3.0, (r * s)[-1] - 0.085, "%g kV" % (te["umax"][n] / 1e3), color=fs.darker(VOLT[n], 0.8), size=7, ha="right", va="center")
    fs.inline(gx, 3.25, 0.9, "stability, and 10 kV", color=fs.darker(ca, 0.9), size=7, ha="right", va="center")
    fs.inline(gx, 0.29, 0.50, "settling\nwithin 1 s", color=fs.darker(DECAY, 0.9), size=7, ha="left", va="center", linespacing=0.95)
    fs.inline(gx, 0.285, 1.08, "nominal boundary", color=fs.EDGE, size=7, ha="left", va="center")
    gx.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    gx.set_ylabel(r"$K_\mathrm{p}/K_\mathrm{p}^{*}$", labelpad=2)
    fs.panel(gx, "f", "settling and limited voltage", fontsize=8)
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_tube.pdf"))
