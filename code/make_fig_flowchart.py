"""Figure: the two-level reliability framework, as nested loops of numbered cards with small sketches.

Usage:  python make_fig_flowchart.py [figure dir]
Output: fig_flowchart.pdf

Cards: (1) guideway-level sample and compliance table (outer loop); (2) vehicle-level sample and the
Hill/Floquet classifier and (3) surrogate and conditional frontier (inner loop, fixed table); (4) results over
all guideway samples; (5) independent checks. The sketches are schematic, not data.
"""
import sys, os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import figstyle as fs

GW, VEH, OUT, CHK = fs.VAR["ks"], fs.VAR["M"], "#3a3a3a", "#6b6b6b"


def arrow(ax, p, q, color, ls="-", rad=0.0, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=%g" % rad,
                                 transform=ax.transAxes, zorder=5))


def body(ax, x, y, lines, size, color="#222222", dy=0.062):
    for n, s in enumerate(lines):
        ax.text(x, y - n * dy, s, ha="left", va="top", fontsize=size, color=color, transform=ax.transAxes,
                zorder=4)


def thumb(ax, rect):
    t = ax.inset_axes(rect)
    t.set_xticks([])
    t.set_yticks([])
    for sp in t.spines.values():
        sp.set_visible(False)
    t.patch.set_alpha(0.0)
    return t


def sketch_guideway(t):
    x = np.linspace(0, 4, 400)
    t.plot(x, 0.18 * np.sin(np.pi * x) ** 2 * np.exp(-0.5 * (x - 2.2) ** 2), color=GW, lw=1.0)
    t.plot([0, 4], [0, 0], color="#555555", lw=0.6, zorder=0)
    for xs in range(5):
        t.plot([xs - 0.12, xs, xs + 0.12, xs - 0.12], [-0.17, 0, -0.17, -0.17], color="#555555", lw=0.6)
    t.add_patch(FancyBboxPatch((1.95, 0.32), 0.55, 0.14, boxstyle="round,pad=0,rounding_size=0.04", fc=VEH,
                               ec=fs.darker(VEH, 0.6), lw=0.5))
    t.annotate("", xy=(3.2, 0.39), xytext=(2.6, 0.39), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=VEH,
                                                                      mutation_scale=6))
    t.text(3.3, 0.39, r"$V$", fontsize=7, va="center", color=VEH)
    t.set_xlim(-0.2, 4.2)
    t.set_ylim(-0.25, 0.55)


def sketch_loci(t):
    s = np.linspace(0, 1, 200)
    z1 = (0.4 + 3.0 * s) + 1j * (1.6 - 3.2 * s ** 1.2)
    z2 = 0.05 + 1j * (-0.2 - 1.4 * s)
    t.axhline(0, color="#555555", lw=0.6, zorder=0)
    t.plot(z1.real, z1.imag, color=fs.EDGE, lw=1.0)
    t.plot(z2.real, z2.imag, color=fs.EDGE, lw=1.0)
    k = np.argmin(np.abs(z1.imag))
    fs.spheres(t, [z1.real[k]], [0.0], fs.MECH["hopf"], s=18, zorder=5)
    fs.spheres(t, [0.05], [0.0], fs.MECH["static"], s=16, marker="v", zorder=5)
    t.text(3.6, 0.15, r"Re $K_\mathrm{p}$", fontsize=6.5, ha="right", va="bottom", color=fs.TEXT_GREY)
    t.set_xlim(-0.3, 3.7)
    t.set_ylim(-1.7, 1.8)


def sketch_quantile(t, beta=1.0):
    x = np.linspace(-3.6, 3.6, 300)
    t.plot(x, norm.cdf(x), color="#222222", lw=1.0)
    pf = norm.cdf(-beta)
    t.plot([-3.6, -beta], [pf, pf], color=fs.BETA_VEH[3], lw=0.7, ls=(0, (2, 1.5)))
    t.plot([-beta, -beta], [0, pf], color=fs.BETA_VEH[3], lw=0.7, ls=(0, (2, 1.5)))
    fs.spheres(t, [-beta], [pf], fs.BETA_VEH[3], s=16, zorder=5)
    t.text(-3.5, pf + 0.06, r"$\Phi(-\beta)$", fontsize=6.5, color=fs.BETA_VEH[3], va="bottom")
    t.text(-beta + 0.15, -0.04, r"$K_\mathrm{p}^{(\beta)}$", fontsize=6.5, color=fs.BETA_VEH[3], va="top")
    t.text(3.4, 0.5, r"$F_{K_\mathrm{p}^{*}}$", fontsize=6.5, ha="right", color="#222222")
    t.plot([-3.6, 3.6], [0, 0], color="#555555", lw=0.6, zorder=0)
    t.set_xlim(-3.7, 3.7)
    t.set_ylim(-0.32, 1.1)


def sketch_frontiers(t):
    y = np.linspace(0.0, 1.0, 200)
    nom = 0.25 + 0.9 * y + 0.45 * np.exp(-((y - 0.62) / 0.12) ** 2)
    t.fill_betweenx(y, 0, nom, color=fs.FILL, lw=0)
    t.plot(nom, y, color=fs.EDGE, lw=0.8)
    t.plot(0.9 * nom, y, color=fs.BETA_VEH[3], lw=1.0)
    t.fill_betweenx(y, 0.55 * nom, 0.8 * nom, color=fs.BAND_ALL, lw=0)
    t.plot(0.68 * nom, y, color=fs.BETA_ALL[3], lw=1.0)
    t.plot(0.58 * nom, y, color=fs.CONF95, lw=0.9, ls=(0, (3, 1.5)))
    t.set_xlim(0, 1.75)
    t.set_ylim(-0.02, 1.02)
    for sp in ("left", "bottom"):
        t.spines[sp].set_visible(True)
        t.spines[sp].set_linewidth(0.6)
        t.spines[sp].set_color("#555555")


def sketch_shares(t):
    v = [0.12, 0.42, 0.24, 0.14, 0.08]
    cols = [fs.VAR["vehicle"], fs.VAR["ks"], fs.VAR["rhoA"], fs.VAR["zeta"], fs.VAR["EI"]]
    left = 0.0
    for vi, c in zip(v, cols):
        t.barh([0], [vi], left=left, height=0.55, color=c, lw=0)
        left += vi
    t.set_xlim(0, 1)
    t.set_ylim(-0.6, 0.6)


def draw():
    small = plt.rcParams["legend.fontsize"]
    tick = plt.rcParams["xtick.labelsize"]
    fig = plt.figure(figsize=(fs.TEXT_WIDTH, 3.2))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # nested loops as frames
    ax.add_patch(FancyBboxPatch((0.0, 0.385), 1.0, 0.61, boxstyle="round,pad=0,rounding_size=0.015",
                                fc=fs.lighter(GW, 0.965), ec=GW, lw=0.8, ls=(0, (4, 2)), transform=ax.transAxes,
                                zorder=0))
    ax.text(0.012, 0.968, "outer loop: one guideway sample at a time", color=GW, fontsize=small, ha="left",
            va="center", weight="bold", transform=ax.transAxes)
    ax.add_patch(FancyBboxPatch((0.333, 0.405), 0.655, 0.535, boxstyle="round,pad=0,rounding_size=0.015",
                                fc=fs.lighter(VEH, 0.96), ec=VEH, lw=0.8, ls=(0, (4, 2)), transform=ax.transAxes,
                                zorder=0.2))
    ax.text(0.345, 0.912, "inner loop: vehicle-level samples, table fixed", color=VEH, fontsize=small,
            ha="left", va="center", weight="bold", transform=ax.transAxes)

    ht, yt, w = 0.46, 0.425, 0.305
    xs = (0.012, 0.348, 0.672)
    # 1 guideway sample and compliance table
    x0, y0, w0, h0 = fs.card(ax, xs[0], yt, w, ht, "Guideway and speed", color=GW, number=1, strip=0.15,
                             title_size=8)
    body(ax, x0 + 0.012, y0 + h0 - 0.02,
         [r"$\boldsymbol{\theta}_\mathrm{g}=(k_\mathrm{s},EI,\rho A,\zeta,V)$",
          r"compliance $\gamma_l(\Omega+k\omega_1;\boldsymbol{\theta}_\mathrm{g})$",
          "table: 12–60 s per sample"], small)
    sketch_guideway(thumb(ax, [x0 + 0.02, y0 + 0.012, w0 - 0.04, 0.17]))
    # 2 classifier
    x0, y0, w0, h0 = fs.card(ax, xs[1], yt, w, ht, "Hill/Floquet classifier", color=VEH, number=2, strip=0.15,
                             title_size=8)
    body(ax, x0 + 0.012, y0 + h0 - 0.02,
         [r"$\boldsymbol{\theta}_\mathrm{v}=(M,C,R,\Delta_\mathrm{ss})$",
          r"$\mathbf{G}(\Omega,K_\mathrm{d})\,\mathbf{z}=K_\mathrm{p}\,\mathbf{z}$, $\Omega\in(0,\omega_1/2]$",
          r"signed crossings: $N_\mathrm{u}$, $K_\mathrm{p}^{*}(K_\mathrm{d})$"], small)
    sketch_loci(thumb(ax, [x0 + 0.03, y0 + 0.012, w0 - 0.06, 0.17]))
    # 3 surrogate and quantile
    x0, y0, w0, h0 = fs.card(ax, xs[2], yt, w, ht, "Surrogate and quantile", color=VEH, number=3, strip=0.15,
                             title_size=8)
    body(ax, x0 + 0.012, y0 + h0 - 0.02,
         [r"$\ln K_\mathrm{p}^{*}$ quadratic, per row",
          "48 + 12 classifier runs",
          r"$K_\mathrm{p}^{(\beta)}(K_\mathrm{d}\mid\boldsymbol{\theta}_\mathrm{g})$ at $F=\Phi(-\beta)$"], small)
    sketch_quantile(thumb(ax, [x0 + 0.03, y0 + 0.012, w0 - 0.06, 0.17]))

    ya = yt + 0.30
    arrow(ax, (xs[0] + w + 0.003, ya), (xs[1] - 0.003, ya), GW)
    arrow(ax, (xs[1] + w + 0.003, ya), (xs[2] - 0.003, ya), VEH)

    # 4 results over all guideway samples, 5 checks
    yb, hb = 0.01, 0.335
    x0, y0, w0, h0 = fs.card(ax, 0.335, yb, 0.653, hb, "Over all guideway samples", color=OUT, number=4,
                             strip=0.2, title_size=8)
    body(ax, x0 + 0.012, y0 + h0 - 0.02,
         [r"pooled frontier $K_\mathrm{p}^{(\beta)}(K_\mathrm{d})$",
          r"confidence frontier $K_\mathrm{p}^{(\beta,\eta)}(K_\mathrm{d})$",
          "variance shares: vehicle, guideway",
          r"failure pathways: mechanism, $\alpha_i$"], small, dy=0.058)
    sketch_frontiers(thumb(ax, [x0 + 0.38, y0 + 0.025, 0.12, h0 - 0.05]))
    sketch_shares(thumb(ax, [x0 + 0.525, y0 + 0.09, 0.11, 0.08]))
    ax.text(x0 + 0.58, y0 + 0.19, "shares", fontsize=tick, ha="center", va="bottom", color=fs.TEXT_GREY,
            transform=ax.transAxes)
    x0, y0, w0, h0 = fs.card(ax, 0.012, yb, 0.305, hb, "Checks", color=CHK, number=5, strip=0.2, title_size=8)
    body(ax, x0 + 0.012, y0 + h0 - 0.02,
         ["FE Floquet multipliers and", "time-domain FE (Sec. 3)",
          r"tail: direct MC, $10^{5}$ samples", "other rows: direct loops"], small, dy=0.058)

    arrow(ax, (xs[2] + 0.5 * w, yt - 0.003), (xs[2] + 0.5 * w, yb + hb + 0.003), OUT)
    ax.text(xs[2] + 0.5 * w - 0.012, 0.365, r"after 200 + 400 guideway samples", fontsize=tick, ha="right",
            va="center", color=GW, transform=ax.transAxes)
    return fig


if __name__ == "__main__":
    figdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    fig = draw()
    fig.savefig(os.path.join(figdir, "fig_flowchart.pdf"))
