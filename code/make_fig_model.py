"""Figure 1: uncertain system, reliable gains, and the margin that reliability costs.

(a) Rendered scene (render_scene.py): the pod hangs below the track of a tube on springs and columns, the model of van Leijden
    et al. (2026).  Blue, vehicle level (varies from run to run); orange, guideway level (fixed for a line, not known exactly).
(b) Pooled failure probability over the gain plane at V = 0.8 Vc (pooled_map.py): blue, reliability index above three;
    from yellow to dark red, increasing failure probability; dashed, stability boundary of the nominal system.
(c) Density of the boundary position relative to the nominal one on the row marked in (b), and the beta = 3 margins.

Usage:  python make_fig_model.py [results dir] [figure dir] [--png]
Inputs (results dir): fig1_scene.npz (python render_scene.py ../results 2874 16 2; drawn here if missing), pooled_map_v080 (pooled_map.py)
Output: fig_model.pdf
"""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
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
    fs.inline(ax, x1, y0 - 0.055, "fixed, not known exactly\n" + r"$k_\mathrm{s},\ EI,\ \rho A,\ \zeta$", color=fs.darker(GW, 0.8), size=small, linespacing=1.2)
    leader((x1 - 0.004, y0 + 0.08), (0.5 * rs.L + 0.25, -0.05, 1.50), GW)
    # speed
    p, q = cam.project((rs.XP - 6.6, 0.0, rs.ZC)), cam.project((rs.XP - 4.3, 0.0, rs.ZC))
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=1.3, color=INK, zorder=4, shrinkA=0, shrinkB=0))
    fs.inline(ax, 0.5 * (p[0] + q[0]), p[1] + 0.07, r"$V$", color=INK, size=small, ha="center")
    return ax


def pf_colours():
    """Colour map on the normal scale u = inverse Phi(Pf): blue up to u = -3, then from yellow to dark red up to u = 2.5."""
    lo, mid, hi = -4.5, -3.0, 2.5
    a = (mid - lo) / (hi - lo)
    stops = [(0.0, SAFE), (a - 1e-4, SAFE)] + [(a + (1 - a) * k / (len(HOT) - 1), c) for k, c in enumerate(HOT)]
    return LinearSegmentedColormap.from_list("reliable", stops, N=2048), lo, hi


def panel_map(ax, d):
    KDF, Kp, pf = d["KDF"] / 1e5, d["Kp"] / 1e7, d["pf"]
    u = np.clip(norm.ppf(np.clip(pf, 1e-7, 1 - 1e-7)), -4.5, 2.5)
    u = np.maximum.accumulate(u, axis=1)                                      # sampling noise of the directly simulated rows
    yy, xx = np.linspace(KDF[0], KDF[-1], 700), np.linspace(Kp[0], 7.6, 900)
    Z = RegularGridInterpolator((KDF, Kp), u)(np.stack(np.meshgrid(yy, xx, indexing="ij"), axis=-1))
    cmap, lo, hi = pf_colours()
    ax.imshow(Z, extent=(0, 7.6, KDF[0], KDF[-1]), origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi, interpolation="bilinear", zorder=0)
    return KDF


def draw(tmp):
    small = plt.rcParams["legend.fontsize"]
    d = np.load(results.path(tmp, "pooled_map_v080"))
    W, H = fs.TEXT_WIDTH, 3.95
    fig = plt.figure(figsize=(W, H))
    ha = W / rs.ASPECT / H
    ax = fig.add_axes([0.0, 1.0 - ha - 0.045, 1.0, ha])
    panel_scene(ax, tmp)
    bx = fig.add_axes([0.075, 0.095, 0.50, 0.40])
    cx = fig.add_axes([0.645, 0.095, 0.345, 0.40])

    # ------------------------------------------------------------------------------------------ (b)
    bx.set_xlim(0, 7.6)
    bx.set_ylim(1.0, 6.0)
    panel_map(bx, d)
    m = fs.nominal_map(tmp, "0p80")
    x, y, phi = fs.boundary_field(m)
    bx.contour(x / 1e7, y / 1e5, phi, levels=[0.0], colors=[WHITE], linewidths=1.4, linestyles=[(0, (3.2, 1.6))], zorder=3)
    KDF, f3 = frontier_beta3(tmp)
    fs.row_plot(bx, f3 / 1e7, KDF / 1e5, color=WHITE, lw=1.7, zorder=4, solid_capstyle="round")
    row = d["row_kd"] / 1e5
    bx.set_xlabel(r"Proportional gain $K_\mathrm{p}$ ($10^{7}$ V/m)")
    bx.set_ylabel(r"Derivative gain $K_\mathrm{d}$ ($10^{5}$ V s/m)")
    bx.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    bx.tick_params(color="white", which="both")
    bx.text(0.25, 4.35, "reliable:\nfewer than 1 run\nin 740 unstable", color=WHITE, fontsize=small, va="center", linespacing=1.15, zorder=6)
    bx.text(2.80, 5.05, r"$\beta=3$", color=WHITE, fontsize=small, ha="right", va="center", zorder=6)
    bx.text(7.42, 2.88, "nominal boundary:\nabout 1 run in 2 unstable", color=WHITE, fontsize=small, ha="right", va="center",
            linespacing=1.15, zorder=6)
    bx.plot([0, 7.6], [row, row], color=WHITE, lw=0.6, ls=(0, (1, 2)), alpha=0.8, zorder=2.5)
    bx.text(7.45, row - 0.05, "row of (c)", color=WHITE, fontsize=small - 1, ha="right", va="top", zorder=6)
    # key of the colours, on the normal scale of the map
    cmap, lo, hi = pf_colours()
    kx = bx.inset_axes([0.515, 0.145, 0.445, 0.045])
    kx.imshow(np.linspace(-3.4, 1.4, 600)[None], extent=(-3.4, 1.4, 0, 1), aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
    kx.set_yticks([])
    pt = [1.35e-3, 0.02, 0.1, 0.5, 0.9]
    kx.set_xticks(norm.ppf(pt), ["1/740", "2%", "10%", "50%", "90%"], fontsize=small - 1, color=WHITE)
    kx.tick_params(length=1.8, pad=1.2, top=False, direction="out", color=WHITE)
    for sp in kx.spines.values():
        sp.set_color(WHITE)
        sp.set_linewidth(0.5)
    kx.text(0.5, 1.45, "probability of instability", transform=kx.transAxes, color=WHITE, fontsize=small - 1, ha="center", va="bottom")

    # ------------------------------------------------------------------------------------------ (c)
    cx.set_xlim(0.37, 1.55)
    top = 1.12 * d["veh"].max()
    cx.set_ylim(-0.36 * top, top)
    fs.shade(cx)
    for key, c, z in (("all", GW, 2), ("veh", VEH, 3)):
        cx.fill_between(d["x"], 0, d[key], color=c, alpha=0.32, lw=0, zorder=z)
        cx.plot(d["x"], d[key], color=c, lw=1.3, zorder=z + 0.1)
    cx.axhline(0, color="#2b2b2b", lw=0.6, zorder=4)
    cx.plot([1, 1], [-0.36 * top, top], color=INK, lw=1.0, ls=(0, (3.2, 1.6)), zorder=4)
    for key, c, y0 in (("q_veh", VEH, -0.10), ("q_all", GW, -0.25)):
        q = float(d[key])
        cx.add_patch(Rectangle((q, (y0 - 0.045) * top), 1 - q, 0.09 * top, fc=c, ec="none", zorder=3))
        cx.plot([q, q], [(y0 - 0.045) * top, 0], color=c, lw=0.8, zorder=3)
        cx.text(q - 0.02, y0 * top, r"$-%.0f\%%$" % (100 * (1 - q)), color=c, fontsize=small, ha="right", va="center", zorder=5)
    cx.set_yticks([])
    fs.inline(cx, 1.12, 0.62 * top, "vehicle\nonly", color=fs.darker(VEH, 0.85), size=small, linespacing=1.05)
    fs.inline(cx, 0.80, 0.40 * top, "vehicle and\nguideway", color=fs.darker(GW, 0.8), size=small, ha="right", linespacing=1.05)
    fs.inline(cx, 1.03, -0.18 * top, "margin for\n" + r"$\beta=3$", color=INK, size=small, linespacing=1.1)
    cx.set_xlabel(r"Boundary position / nominal")
    cx.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    fs.panel(ax, "a", "an uncertain vehicle on an uncertain guideway", dx=0.0, dy=1.01)
    fs.panel(bx, "b", "gains that remain reliable", dx=-0.15)
    fs.panel(cx, "c", "the margin required", dx=0.0)
    return fig


def frontier_beta3(tmp):
    """beta = 3 frontier with all variables on all rows: combined double loops where they exist (pooled_best.py)."""
    import pooled_best as pb
    s, dd = pb.surrogate(tmp, "v080"), pb.direct(tmp, "v080")
    KDF, f = s["KDF"], s["p3"].copy()
    for kd, v in zip(dd["rows"], dd["est"][1]):
        j = np.argmin(np.abs(KDF - kd))
        if not np.isfinite(f[j]):
            f[j] = v
    return KDF, f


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
