"""Figure: stable domain of the nominal system at V/Vc = 0.3, 0.8 and 1.25, with the published boundary and
the finite-element Floquet checks.

Usage:  python make_fig_speeds.py [results dir] [figure dir]
Inputs (results dir): speed_map_0p30.npz, speed_map_0p80.npz, speed_map_1p25.npz, Karel_hr.csv (from
                  redigitise_karel.py; falls back to Karel.csv), fe_speed_0p30.csv,
                  fe_speed_1p25.csv, fe_floquet_boundary.csv, fe_floquet_boundary_upper.csv
Output: fig_speeds_validation.pdf
"""
import sys, os, csv
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import figstyle as fs


def fe_points(tmp, tag):
    """FE Floquet points as (Kp, Kd, rho, classifier stable)."""
    if tag == "0p80":
        pts = []
        for name in ("fe_floquet_boundary.csv", "fe_floquet_boundary_upper.csv"):
            for r in csv.DictReader(open(os.path.join(tmp, name))):
                if float(r["M_factor"]) != 1.0:
                    continue
                for key in r:
                    if key.startswith("rho_"):
                        f = float(key[4:])
                        cls = np.nan if f == 1.0 else float(f < 1.0)   # hill_Kp is the classifier boundary
                        pts.append((f * float(r["hill_Kp"]), float(r["Kd"]), float(r[key]), cls))
        return np.array(pts)
    rows = list(csv.DictReader(open(os.path.join(tmp, "fe_speed_%s.csv" % tag))))
    return np.array([(float(r["Kp"]), float(r["Kd"]), float(r["fe_radius"]), float(int(r["hill_n_unstable"]) == 0))
                     for r in rows])


def draw(tmp):
    kfile = "Karel_hr.csv" if os.path.exists(os.path.join(tmp, "Karel_hr.csv")) else "Karel.csv"
    karel = list(csv.DictReader(open(os.path.join(tmp, kfile), encoding="utf-8-sig")))
    panels = [("0p30", "a", r"$V/V_\mathrm{c}=0.3$", 2.5, 2.5), ("0p80", "b", r"$V/V_\mathrm{c}=0.8$", 8.0, 6.0),
              ("1p25", "c", r"$V/V_\mathrm{c}=1.25$", 6.0, 4.5)]
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH, 2.6))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.81, bottom=0.17, wspace=0.27)
    small = plt.rcParams["legend.fontsize"]
    for ax, (tag, letter, title, xmax, ymax) in zip(axes, panels):
        m = fs.nominal_map(tmp, tag)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
        fs.shade(ax)
        fs.stable_domain(ax, m)
        kx = np.array([float(r["Kp_V_per_m"]) for r in karel if r["panel"] == letter])
        ky = np.array([float(r["Kd_Vs_per_m"]) for r in karel if r["panel"] == letter])
        keep = ~((kx < 0.06 * xmax * 1e7) & (ky > 0.25 * ymax * 1e5))      # digitisation artefacts next to the axis
        ax.plot(kx[keep] / 1e7, ky[keep] / 1e5, ls="none", marker="o", ms=1.4, mfc=fs.PUBLISHED, mec="none",
                zorder=3)
        pts = fe_points(tmp, tag)
        st = pts[:, 2] < 1.0
        fs.spheres(ax, pts[st, 0] / 1e7, pts[st, 1] / 1e5, fs.FE, s=11, marker="s", zorder=5)
        ax.scatter(pts[~st, 0] / 1e7, pts[~st, 1] / 1e5, s=11, marker="s", facecolors="white",
                   edgecolors=fs.darker(fs.FE, 0.8), linewidths=0.6, zorder=5)
        ok = np.isfinite(pts[:, 3])
        agree = int(np.sum(st[ok] == (pts[ok, 3] == 1.0)))
        print(tag, "FE Floquet points", len(pts), "compared", ok.sum(), "agree", agree)
        nx, ny, nva = (0.965, 0.555, "center") if tag == "1p25" else (0.96, 0.05, "bottom")
        fs.inline(ax, nx * xmax, ny * ymax, "FE agrees at\n%d of %d points" % (agree, ok.sum()),
                  color=fs.darker(fs.FE, 0.85), size=small, ha="right", va=nva, linespacing=0.95)
        if tag == "0p80":                                 # names used in the text
            for px, py, s, ha in ((3.95, 5.45, "upper\nbranch", "right"), (6.75, 4.2, "tip", "left"), (2.35, 3.55, "rising\nbranch", "right"),
                                  (2.05, 1.62, r"$2T$ band", "left")):
                fs.inline(ax, px, py, s, color=fs.darker(fs.EDGE, 0.75), size=small, ha=ha, linespacing=0.9, style="italic")
        ax.set_xlabel(r"$K_\mathrm{p}$ ($10^{7}$ V/m)")
        fs.panel(ax, letter, title)
    axes[0].set_ylabel(r"$K_\mathrm{d}$ ($10^{5}$ V s/m)")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(fc=fs.FILL, ec=fs.EDGE, lw=0.9),
         Line2D([], [], ls="none", marker="o", ms=2.6, mfc=fs.PUBLISHED, mec="none"),
         Line2D([], [], ls="none", marker="s", ms=3.8, mfc=fs.FE, mec=fs.darker(fs.FE, 0.55), mew=0.5),
         Line2D([], [], ls="none", marker="s", ms=3.8, mfc="white", mec=fs.darker(fs.FE, 0.8), mew=0.6)]
    lab = ["stable (classifier)", "published boundary", r"FE Floquet, $\rho<1$", r"FE Floquet, $\rho>1$"]
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.53, 0.915), ncol=4, handletextpad=0.35,
               columnspacing=0.8, handlelength=1.4)
    return fig


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    draw(tmp).savefig(os.path.join(figdir, "fig_speeds_validation.pdf"))
