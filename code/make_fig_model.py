"""Figure 1: uncertain system, reliable gains, and the margin that reliability costs, for the steel tube at 1000 km/h.

(a) Rendered scene (render_scene.py): the pod hangs below the track of a tube on columns.  Blue, vehicle level (varies from run to run); orange,
    guideway level (fixed for a line, not known exactly).
(b) Probability that a random line has an unstable run within a year (10^4 runs) on the ten rows of Kd, against Kp over the nominal boundary
    (tube_design.py): blue, below the target of 10^-3; from yellow to dark red, increasing probability.
(c) The same probability on the row of the example, with the vehicle alone and with vehicle and guideway uncertain, and the margins for 10^-3.

Usage:  python make_fig_model.py [results dir] [figure dir] [--png]
Inputs (results dir): fig1_scene.npz (python render_scene.py ../results 2874 16 2; drawn here if missing), tube_design_<tag>.npz (tube_design.py)
Output: fig_model.pdf
"""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import figstyle as fs
import render_scene as rs
import results

VEH, GW, INK = fs.VAR["M"], "#d2590a", "#222222"
SAFE = "#15497f"
HOT = ["#fff3c4", "#fdd27a", "#f79a3e", "#e25a22", "#b3231c", "#6d0f1a", "#430a14"]
WHITE = "white"


def scene(tmp):
    p = os.path.join(tmp, "fig1_scene.npz")
    if not os.path.exists(p):
        rs.main(tmp, 2874, 8, 2)
    return np.load(p)["rgb"]


def glyph(ax, x, y, w, h, color, skew):
    """Small density curve as the mark of a random level."""
    t = np.linspace(0, 1, 80)
    f = np.exp(-0.5 * (np.log(0.15 + 2.6 * t) / 0.42) ** 2) / (0.15 + 2.6 * t) if skew else np.exp(-0.5 * ((t - 0.5) * 6) ** 2)
    ax.fill_between(x + w * t, y, y + h * f / f.max(), color=color, alpha=0.30, lw=0, zorder=5)
    ax.plot(x + w * t, y + h * f / f.max(), color=color, lw=0.9, zorder=5.1)


def panel_scene(ax, tmp):
    rgb = scene(tmp)
    ax.imshow(rgb, extent=(0, 1, 0, 1), aspect="auto", interpolation="lanczos", zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    small, cam = plt.rcParams["legend.fontsize"], rs.Camera()

    def leader(p, q, color):
        """Thin line from the text at p to the point q of the scene, ending in a dot."""
        q = cam.project(q)
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=0.7, zorder=5, solid_capstyle="round")
        ax.plot(*q, marker="o", ms=2.6, mfc=color, mec="white", mew=0.5, zorder=5.2)
    # design variables: the gains of the gap control
    fs.inline(ax, 0.462, 0.925, r"Design: gains $K_\mathrm{p},\ K_\mathrm{d}$ of the air-gap control", color=INK, size=small, ha="center")
    leader((0.462, 0.865), (rs.XP + 0.0, -0.27, rs.ZR - 0.5 * rs.GAP), INK)
    # vehicle level
    x0, y0 = 0.392, 0.20
    glyph(ax, x0, y0 + 0.045, 0.036, 0.095, VEH, False)
    fs.inline(ax, x0 + 0.044, y0 + 0.08, "Vehicle", color=fs.darker(VEH, 0.85), size=small)
    fs.inline(ax, x0, y0 - 0.055, "varies from run to run\n" + r"$M,\ C,\ R,\ \Delta_\mathrm{ss}$", color=fs.darker(VEH, 0.85), size=small, linespacing=1.2)
    leader((0.475, y0 + 0.155), (rs.XP - 0.2, -0.40, rs.ZC - 0.36), VEH)
    # guideway level
    x1 = 0.752
    glyph(ax, x1, y0 + 0.045, 0.036, 0.095, GW, True)
    fs.inline(ax, x1 + 0.044, y0 + 0.08, "Guideway", color=fs.darker(GW, 0.8), size=small)
    fs.inline(ax, x1, y0 - 0.055, "fixed, not known exactly\n" + r"$E,\ \rho,\ \eta_\mathrm{w},\ k_\mathrm{s}$", color=fs.darker(GW, 0.8), size=small, linespacing=1.2)
    leader((x1 + 0.10, y0 + 0.155), (0.5 * rs.L + 1.6, -0.93, rs.ZC - 0.35), GW)
    # speed
    p, q = cam.project((rs.XP - 6.6, 0.0, rs.ZC)), cam.project((rs.XP - 4.3, 0.0, rs.ZC))
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.3, color=INK, zorder=4, shrinkA=0, shrinkB=0))
    fs.inline(ax, 0.5 * (p[0] + q[0]), p[1] + 0.07, r"$V$", color=INK, size=small, ha="center")
    return ax


def year_colours():
    """Colour map on log10 of the annual probability: blue up to 10^-3, then from yellow to dark red up to 1."""
    lo, mid, hi = -4.0, -3.0, 0.0
    a = (mid - lo) / (hi - lo)
    stops = [(0.0, SAFE), (a - 1e-4, SAFE)] + [(a + (1 - a) * k / (len(HOT) - 1), c) for k, c in enumerate(HOT)]
    return LinearSegmentedColormap.from_list("reliable", stops, N=2048), lo, hi


def panel_map(bx, d, kd0, small):
    """Annual probability of a random line in the plane of Kp over the nominal boundary and Kd.  Between two rows the gain that belongs to a probability is
    interpolated in ln Kd, so that the front stays sharp."""
    q, y, lk = d["q"], np.log10(np.clip(d["year"], 1e-6, 1.0)), np.log(d["rows"] / 1e4)
    x0, x1 = 0.40, 1.12
    u, yy, xx = np.linspace(-6, 0, 900), np.linspace(lk[0], lk[-1], 900), np.linspace(x0, x1, 1400)
    g = np.array([np.interp(u, y[:, j] + 1e-9 * np.arange(len(q)), q) for j in range(len(lk))])                 # gain of every probability, per row
    g = np.array([np.interp(yy, lk, g[:, k]) for k in range(len(u))]).T
    z = np.array([np.interp(xx, r + 1e-9 * np.arange(len(u)), u) for r in g])
    cmap, lo, hi = year_colours()
    bx.imshow(z, extent=(x0, x1, lk[0], lk[-1]), origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi, interpolation="bilinear", zorder=1)
    k3 = int(np.argmin(np.abs(u + 3)))
    bx.plot(g[:, k3], yy, color=WHITE, lw=1.5, zorder=3)
    bx.plot([1, 1], [lk[0], lk[-1]], color=WHITE, lw=1.3, ls=(0, (3.2, 1.6)), zorder=3)
    c = np.log(kd0 / 1e4)
    bx.plot([x0, x1], [c, c], color=WHITE, lw=0.7, ls=(0, (1.2, 1.6)), zorder=3)
    bx.set_xlim(x0, x1)
    bx.set_ylim(lk[0], lk[-1])
    tk = (0.3, 0.5, 1, 2, 3)
    bx.set_yticks(np.log(tk), ["%g" % r for r in tk])
    bx.set_xticks([0.4, 0.6, 0.8, 1.0])
    bx.set_xlabel(r"$K_\mathrm{p}$ / nominal boundary")
    bx.set_ylabel(r"$K_\mathrm{d}$ ($10^{4}$ V s/m)", labelpad=3)
    bx.text(x0 + 0.015, c + 0.04, "(c)", color=WHITE, fontsize=small - 0.5, va="bottom", zorder=6)
    bx.text(x0 + 0.015, np.log(0.50), "reliable:\nbelow $10^{-3}$", color=WHITE, fontsize=small - 0.5, va="center", linespacing=1.15, zorder=6)
    return cmap, lo, hi


def draw(tmp):
    small = plt.rcParams["legend.fontsize"]
    d, dense = (np.load(results.path(tmp, x)) for x in ("tube_design", "tube_dense"))
    W, H = fs.TEXT_WIDTH, 4.10
    fig = plt.figure(figsize=(W, H))
    ha = W / rs.ASPECT / H
    ax = fig.add_axes([0.0, 1.0 - ha - 0.045, 1.0, ha])
    panel_scene(ax, tmp)
    bx = fig.add_axes([0.088, 0.187, 0.475, 0.335])
    cx = fig.add_axes([0.680, 0.187, 0.310, 0.335])

    # ------------------------------------------------------------------------------------------ (b)
    cmap, lo, hi = panel_map(bx, dense, float(d["rows"][int(d["j0"])]), small)
    kx = fig.add_axes([0.088 + 0.475 * 0.30, 0.057, 0.475 * 0.68, 0.022])
    kx.imshow(np.linspace(-4, 0, 800)[None], extent=(-4, 0, 0, 1), aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
    kx.set_yticks([])
    kx.set_xticks([])
    for u, s in zip([-3, -2, -1, 0], [r"$10^{-3}$", "0.01", "0.1", "1"]):
        kx.text(u, -0.25, s, fontsize=small - 1, ha="center" if u else "right", va="top")
    fig.text(0.088 + 0.475 * 0.28, 0.068, "probability", fontsize=small - 1, ha="right", va="center")

    # ------------------------------------------------------------------------------------------ (c)
    j, q, target, low = int(d["j0"]), d["q"], 1e-3, 5e-5
    b, m = d["veh_betas"], d["veh_margins"][:, j]
    bb = np.linspace(b[0], b[-1], 200)
    xv, yv = 1 - np.interp(bb, b, m) / 100, -np.expm1(1e4 * np.log1p(-norm.sf(bb)))
    xv, yv = np.append(1.12, xv), np.append(1.0, yv)
    cx.set_yscale("log")
    cx.set_ylim(low, 2.4)
    cx.set_xlim(0.60, 1.05)
    fs.shade(cx)
    cx.axhspan(low, target, color=SAFE, alpha=0.13, lw=0, zorder=0.4)
    cx.axhline(target, color=SAFE, lw=0.9, zorder=2)
    cx.plot([1, 1], [low, 2.4], color=INK, lw=1.0, ls=(0, (3.2, 1.6)), zorder=2)
    ya = d["year"][:, j]
    cx.plot(q, np.maximum(ya, 1e-9), color=GW, lw=1.6, zorder=3)
    cx.plot(xv, yv, color=VEH, lw=1.6, zorder=3)
    k3 = list(d["year_targets"]).index(target)
    fv, fa = 1 - d["veh_year"][k3, j] / 100, 1 - d["year_margins"][k3, j] / 100
    yt = float(np.interp(fv, q, ya))
    cx.add_patch(FancyArrowPatch((fv, 1.45 * target), (fv, 0.72 * yt), arrowstyle="-|>", mutation_scale=7, lw=1.0, color=INK, zorder=4, shrinkA=0, shrinkB=0))
    for x, y, c in ((fv, target, VEH), (fa, target, GW), (fv, yt, GW)):
        fs.spheres(cx, [x], [y], c, s=26, zorder=5)
    fs.inline(cx, fv - 0.012, 1.7 * yt, "%.0f%%" % (100 * yt), color=fs.darker(GW, 0.8), size=small, ha="right")
    fs.inline(cx, fa, 0.40 * target, r"$-%.0f\%%$" % (100 * (1 - fa)), color=fs.darker(GW, 0.8), size=small, ha="center")
    fs.inline(cx, fv + 0.012, 0.40 * target, r"$-%.0f\%%$" % (100 * (1 - fv)), color=fs.darker(VEH, 0.85), size=small, ha="center")
    fs.inline(cx, 0.868, 0.035, "vehicle\nonly", color=fs.darker(VEH, 0.85), size=small, linespacing=1.05)
    fs.inline(cx, 0.612, 0.030, "vehicle\nand tube", color=fs.darker(GW, 0.8), size=small, linespacing=1.05)
    fs.inline(cx, 0.985, 1.5e-4, "nominal\nboundary", color=INK, size=small - 1, ha="right", linespacing=1.05, w=2.6)
    cx.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    cx.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1], [r"$10^{-4}$", r"$10^{-3}$", "0.01", "0.1", "1"])
    cx.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cx.set_xlabel(r"$K_\mathrm{p}$ / nominal boundary")
    cx.set_ylabel("probability in a year", labelpad=1)
    fs.panel(ax, "a", "an uncertain vehicle in an uncertain tube", dx=0.0, dy=1.01)
    fs.panel(bx, "b", "unstable run on a line within a year", dx=-0.16)
    fs.panel(cx, "c", "the margin required", dx=-0.10)
    return fig


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tmp = args[0] if args else os.path.join(here, "..", "results")
    figdir = args[1] if len(args) > 1 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    fig = draw(tmp)
    fig.savefig(os.path.join(figdir, "fig_model.pdf"))
    if "--png" in sys.argv:
        fig.savefig(os.path.join(figdir, "fig_model_preview.png"), dpi=300)
