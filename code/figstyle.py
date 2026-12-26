"""Common style of the manuscript figures.

Every make_fig_*.py script calls ``apply()`` before drawing, so that a figure made on any machine has
the same fonts, sizes and colours.  The text font is Times New Roman where it is installed (Windows,
macOS); otherwise the metric-compatible Liberation Serif or another Times clone is used.

House style:
  * figures are drawn at the text width of the manuscript (TEXT_WIDTH = 4.79 in = 345 pt, \\linewidth of
    the elsarticle preprint at 10pt), so that 7 pt in the file is 7 pt on the page;
  * boxed axes with inward ticks on all four sides and a faint vertical gradient behind the data;
  * a panel label "(a)" with an italic letter, followed by a short panel title in the same line;
  * curves named in place (inline labels with a white halo) rather than in a legend box where possible;
  * reference points drawn as shaded spheres;
  * schematic blocks as rounded cards with a coloured title strip and a numbered disc.

Colour language of the paper: cool hues for the vehicle level, warm hues for the guideway level,
blue-grey for the deterministic stable domain, greys for reference data.
"""
import numpy as np
import matplotlib as mpl
from matplotlib import font_manager, patheffects, transforms
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import FancyBboxPatch, Circle

FONT_CANDIDATES = ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"]
TEXT_WIDTH = 4.79           # inches: \linewidth of the manuscript (elsarticle preprint 10pt, 345 pt)
FULL_WIDTH = 7.2            # inches: width of the figures drawn before the house style (scaled to TEXT_WIDTH)
SIZES = (9, 8, 7)           # base (labels, titles), legend and annotation, tick labels, in pt at TEXT_WIDTH

# deterministic stable domain
FILL, EDGE = "#dfe9f4", "#4f6d8f"
BAND = "#eeeeee"            # rows on which the mechanism switches (hatched band with a line along both edges)
BAND_HATCH = "#c8c8c8"
BAND_EDGE, BAND_EDGE_LW = "#8c8c8c", 0.9
# reliability frontiers, vehicle-level variables only: beta = 1, 2, 3, 4
BETA_VEH = {1: "#9ecae1", 2: "#4a90c8", 3: "#1f5fa0", 4: "#0b2f63"}
# reliability frontiers with all variables: beta = 2, 3; band of the conditional frontier
BETA_ALL = {2: "#ec8a3c", 3: "#9c3a12"}
BAND_ALL = "#fbdcc2"
CONF95 = "#6a3d9a"          # frontier that meets beta for 95 % of the guideways
# variables: vehicle level cool, guideway level warm
VAR = {"M": "#1f5fa0", "C": "#2a9d8f", "R": "#9aa5b1", "gap": "#c3cad2", "vehicle": "#1f5fa0",
       "ks": "#9c3a12", "rhoA": "#ec8a3c", "zeta": "#e8b84a", "EI": "#a08670", "V": "#6b6b6b"}
# reference data
PUBLISHED, FE = "#7b3294", "#3d3d3d"
# instability mechanisms
MECH = {"static": "#8073ac", "hopf": "#2171b5", "2T": "#e6550d", "mixed": "#8a8a8a"}
# failure probability (sequential, light to dark)
PF_CMAP = LinearSegmentedColormap.from_list("pf", ["#fff7d6", "#fdd38a", "#f59a4a", "#d9542b", "#9c1d1d", "#4d0f12"])
# faint background of the data axes (bottom colour; the top is white)
SHADE = "#edf2f8"
TEXT_GREY = "#5a5a5a"


def pick_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in FONT_CANDIDATES:
        if f in names:
            return f
    return "serif"


def apply(sizes=SIZES):
    """Set the rcParams of the manuscript figures and return the name of the font in use."""
    font = pick_font()
    base, small, tick = sizes
    mpl.rcParams.update({
        "font.family": font, "font.size": base,
        "axes.labelsize": base, "axes.titlesize": base, "axes.titlelocation": "left", "axes.titleweight": "normal",
        "legend.fontsize": small, "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
        "xtick.labelsize": tick, "ytick.labelsize": tick,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
        "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 0.7, "axes.edgecolor": "#2b2b2b",
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "axes.labelpad": 2.5,
        "lines.linewidth": 1.3, "patch.linewidth": 0.6,
        "mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.it": font + ":italic",
        "mathtext.bf": font + ":bold", "mathtext.cal": font + ":italic", "mathtext.sf": font + ":bold:italic",
        "mathtext.tt": font, "mathtext.fallback": "stix",
        # \boldsymbol / \mathbfit: default is DejaVu Sans bold oblique; keep it in the text font
        "mathtext.bfit": font + ":bold:italic",
        "axes.unicode_minus": True, "hatch.linewidth": 0.5, "hatch.color": BAND_HATCH,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return font


# ------------------------------------------------------------------------------------------------ labels
def panel_label(ax, letter, dx=-0.14, dy=1.03, **kw):
    """Panel label '(a)' with an italic letter and upright parentheses, outside the top-left corner."""
    kw.setdefault("fontsize", mpl.rcParams["font.size"] + 1)
    return ax.text(dx, dy, r"($%s$)" % letter, transform=ax.transAxes, ha="left", va="bottom", **kw)


def panel(ax, letter, title="", dx=0.0, dy=1.025, fontsize=None, **kw):
    """IJP-style panel heading: bold '(a)' with a bold-italic letter, then a short title in regular weight.

    dx, dy in axes fractions of the left end of the heading (default: flush with the left spine)."""
    fs_ = fontsize or mpl.rcParams["font.size"]
    lab = r"$\mathbf{(}\mathsf{%s}\mathbf{)}$" % letter
    # placed on the baseline, so that headings with and without sub- and superscripts line up
    tr = transforms.offset_copy(kw.pop("transform", ax.transAxes), fig=ax.figure, y=0.27 * fs_, units="points")
    t = ax.text(dx, dy, lab + ("  " + title if title else ""), ha="left", va="baseline", fontsize=fs_, transform=tr, **kw)
    return t


def halo(w=2.2, color="white"):
    return [patheffects.withStroke(linewidth=w, foreground=color)]


def inline(ax, x, y, s, color="black", size=None, ha="left", va="center", w=2.2, **kw):
    """Text placed on or next to a curve, with a white halo so that it stays legible over lines."""
    kw.setdefault("zorder", 6)
    return ax.text(x, y, s, color=color, fontsize=size or mpl.rcParams["legend.fontsize"], ha=ha, va=va,
                   path_effects=halo(w), **kw)


def darker(color, f=0.65):
    r, g, b = to_rgb(color)
    return (r * f, g * f, b * f)


def lighter(color, f=0.55):
    r, g, b = to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


# ------------------------------------------------------------------------------------------------ axes
def shade(ax, bottom=SHADE, top="white", zorder=-20):
    """Faint vertical gradient behind the data of an axes (drawn in axes coordinates, limits unchanged)."""
    xl, yl = ax.get_xlim(), ax.get_ylim()
    cmap = LinearSegmentedColormap.from_list("shade", [bottom, top])
    ax.imshow(np.linspace(0, 1, 128)[:, None], extent=(0, 1, 0, 1), transform=ax.transAxes, cmap=cmap,
              aspect="auto", origin="lower", interpolation="bicubic", zorder=zorder)
    ax.set_xlim(xl)
    ax.set_ylim(yl)


def spheres(ax, x, y, color, s=16, edge=None, zorder=4, label=None, alpha=1.0, **kw):
    """Shaded spheres: a filled disc with a darker rim and a small highlight towards the upper left."""
    edge = darker(color, 0.55) if edge is None else edge
    h = ax.scatter(x, y, s=s, c=[color], edgecolors=[edge], linewidths=0.5, zorder=zorder, label=label,
                   alpha=alpha, **kw)
    off = transforms.offset_copy(ax.transData, fig=ax.figure, x=-0.22 * np.sqrt(s), y=0.22 * np.sqrt(s),
                                 units="points")
    ax.scatter(x, y, s=0.22 * s, c="white", edgecolors="none", alpha=0.75 * alpha, zorder=zorder + 0.1,
               transform=off)
    return h


def sphere_handle(color, ms=5.0):
    """Legend handle that looks like the spheres of spheres()."""
    from matplotlib.lines import Line2D
    return Line2D([], [], ls="none", marker="o", ms=ms, mfc=color, mec=darker(color, 0.55), mew=0.5)


def hband(ax, lo, hi):
    """Horizontal band (rows on which the mechanism switches): light grey, hatched, with a line along its upper and lower
    edges."""
    ax.axhspan(lo, hi, facecolor=BAND, edgecolor=BAND_HATCH, hatch="////", lw=0, zorder=0.6)
    for y in (lo, hi):
        ax.axhline(y, color=BAND_EDGE, lw=BAND_EDGE_LW, zorder=0.7)


class BandPatch(mpl.patches.Patch):
    """Legend key of hband(); drawn by _BandHandler."""


class _BandHandler(HandlerPatch):
    def create_artists(self, legend, handle, x0, y0, w, h, fontsize, trans):
        x, y = -x0, -y0
        box = mpl.patches.Rectangle((x, y), w, h, facecolor=BAND, edgecolor=BAND_HATCH, hatch="////", lw=0, transform=trans)
        edges = [mpl.lines.Line2D([x, x + w], [v, v], color=BAND_EDGE, lw=BAND_EDGE_LW, solid_capstyle="butt", transform=trans)
                 for v in (y, y + h)]
        return [box] + edges


Legend.update_default_handler_map({BandPatch: _BandHandler()})


def band_handle():
    """Legend handle that looks like the bands of hband()."""
    return BandPatch()


# ------------------------------------------------------------------------------------------------ schematics
def card(ax, x, y, w, h, title=None, color="#1f5fa0", number=None, face=None, strip=0.16, radius=0.012,
         title_size=None, lw=0.9, zorder=1):
    """Rounded card with a coloured title strip (axes coordinates of a blank axes). Returns the inner box."""
    face = lighter(color, 0.93) if face is None else face
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % radius, fc=face,
                                ec=color, lw=lw, zorder=zorder, transform=ax.transAxes))
    top = y + h
    if title:
        sh = strip * h
        ax.add_patch(FancyBboxPatch((x, top - sh), w, sh, boxstyle="round,pad=0,rounding_size=%g" % radius, fc=color,
                                    ec=color, lw=lw, zorder=zorder + 0.1, transform=ax.transAxes))
        ax.add_patch(mpl.patches.Rectangle((x, top - sh), w, 0.5 * sh, fc=color, ec="none", zorder=zorder + 0.15,
                                           transform=ax.transAxes))
        tx = x + 0.012
        if number is not None:
            r = 0.38 * sh                                   # radius in axes height; the disc stays round
            pos, (fw, fh) = ax.get_position(), ax.figure.get_size_inches()
            asp = (pos.height * fh) / (pos.width * fw)
            cx = x + 0.012 + r * asp
            ax.add_patch(mpl.patches.Ellipse((cx, top - 0.5 * sh), 2 * r * asp, 2 * r, fc="white", ec="none",
                                             zorder=zorder + 0.2, transform=ax.transAxes))
            ax.text(cx, top - 0.5 * sh, str(number), color=color, fontsize=(title_size or 8) - 1,
                    weight="bold", ha="center", va="center", zorder=zorder + 0.3, transform=ax.transAxes)
            tx = x + 0.012 + 2 * r * asp + 0.008
        ax.text(tx, top - 0.5 * sh, title, color="white", fontsize=title_size or 8, weight="bold", ha="left",
                va="center", zorder=zorder + 0.3, transform=ax.transAxes)
        top -= sh
    return (x, y, w, top - y)


# ------------------------------------------------------------------------------------------------ data helpers
def segments(mask):
    """Index arrays of the contiguous runs where mask is true."""
    idx = np.arange(len(mask))
    return [s for s in np.split(idx, np.where(np.diff(mask.astype(int)) != 0)[0] + 1) if mask[s[0]]]


def bands(x, valid):
    """Intervals of x covered by invalid rows, padded by half a row spacing."""
    h = 0.5 * (x[1] - x[0])
    return [(x[s[0]] - h, x[s[-1]] + h) for s in segments(~valid)]


VEH_FILE = {"0p30": "frontier_vehicle_0p30", "0p80": "frontier_vehicle_v080", "1p25": "frontier_vehicle_1p25"}


def nominal_map(tmp, tag):
    """Speed map of the nominal system together with the boundary position k_det that the classifier gives on
    each K_d row of the reliability analysis (exact in K_p, unlike the grid of the map)."""
    import os
    import results
    m = dict(np.load(os.path.join(tmp, "speed_map_%s.npz" % tag)))
    f = np.load(results.path(tmp, VEH_FILE[tag]))
    m["row_kd"], m["row_k"] = f["KDF"], f["k_det"]
    return m


def boundary_field(m, nx=960, ny=960, soft=0.7):
    """Smooth level-set field of the nominally stable domain (positive inside, zero on the boundary).

    The map counts unstable exponents on a grid, so that its contour is a staircase of one cell.  Where a row of
    the reliability analysis has a single stable interval, the boundary is the classifier value k_det, joined between
    the rows by a monotone cubic; elsewhere (2T zones, loops, rows below the first one) it is the half level of the
    map smoothed over 0.7 cells, which stays within half a cell of the grid result."""
    from scipy.ndimage import gaussian_filter
    from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
    kp, kd = m["Kp"], m["Kd"]
    dkp, dkd = kp[1] - kp[0], kd[1] - kd[0]
    st = (m["n_unstable"] == 0).astype(float)
    x, y = np.linspace(0.0, kp[-1], nx), np.linspace(kd[0], kd[-1], ny)
    g = RegularGridInterpolator((kd, kp), gaussian_filter(st, soft, mode="nearest"))
    Y, X = np.meshgrid(y, np.maximum(x, kp[0]), indexing="ij")
    phi = 2.0 * g(np.stack([Y.ravel(), X.ravel()], axis=1)).reshape(ny, nx) - 1.0
    if "row_kd" in m:
        rk, rb = m["row_kd"], m["row_k"]
        simple = np.zeros(len(rk), bool)
        for i, (q, b) in enumerate(zip(rk, rb)):
            near = np.where(np.abs(kd - q) <= 1.01 * dkd)[0]
            ends = []
            for j in near:
                on = np.where(st[j] > 0)[0]
                if len(on) == 0 or on[0] != 0 or len(on) != on[-1] + 1:      # no stable cell, or more than one interval
                    ends = []
                    break
                ends.append(np.inf if on[-1] == len(kp) - 1 else kp[on[-1]])
            if ends:
                simple[i] = min(ends) - 1.5 * dkp <= b <= max(ends) + 2.5 * dkp
        scale, h = 0.9 * dkp, rk[1] - rk[0]

        def right_edge(j):
            """Middle of the cell in which the last stable interval of map row j ends."""
            c = np.where(st[j] > 0)[0]
            return kp[c[-1]] + 0.5 * dkp if len(c) and c[-1] < len(kp) - 1 else None
        for s in (segments(simple) if simple.any() else []):
            if len(s) < 3:
                continue
            # below the segment the outer boundary may run on above a resonance zone: follow the last stable interval
            low, P0 = {}, PchipInterpolator(rk[s], rb[s])
            for j in np.where(kd < rk[s[0]])[0][::-1]:
                e = right_edge(j)
                if s[0] == 0 or e is None or abs(e - rb[s[0]] - P0(rk[s[0]], 1) * (kd[j] - rk[s[0]])) > 1.5 * dkp:
                    break
                low[kd[j]] = e
            start = min(low) if low else rk[s[0]]
            on = (y >= start) & (y <= rk[s[-1]])
            nodes = {**low, **dict(zip(rk[s], rb[s]))}
            P = PchipInterpolator(rk[s], rb[s])
            for j in np.where((kd > rk[s[0]]) & (kd < rk[s[-1]]))[0]:   # a tip between two rows: add the row of the map
                c = np.where(st[j] > 0)[0]
                if len(c) and c[0] == 0 and c[-1] == len(c) - 1 and c[-1] < len(kp) - 1:
                    mid = kp[c[-1]] + 0.5 * dkp
                    if abs(P(kd[j]) - mid) > 0.75 * dkp and np.min(np.abs(rk - kd[j])) > 0.2 * (rk[1] - rk[0]):
                        nodes[kd[j]] = mid
            q = np.array(sorted(nodes))
            row = np.clip((PchipInterpolator(q, [nodes[v] for v in q])(y[on])[:, None] - x[None]) / scale, -1.0, 1.0)
            w = np.ones(on.sum())                                    # blend with the map over one row spacing at the ends
            if low:                                                  # zone below the outer boundary: from the map alone
                out = kp[None] > PchipInterpolator(q, [nodes[v] for v in q])(np.clip(kd, start, rk[s[-1]]))[:, None] - 1.01 * dkp
                zone = RegularGridInterpolator((kd, kp), gaussian_filter(np.where(out, 1.0, st), soft, mode="nearest"))
                Yz, Xz = np.meshgrid(y[on], np.maximum(x, kp[0]), indexing="ij")
                z = 2.0 * zone(np.stack([Yz.ravel(), Xz.ravel()], axis=1)).reshape(Yz.shape) - 1.0
                row = np.where((y[on] <= rk[s[0]] + h)[:, None], np.minimum(row, z), row)
            elif s[0] > 0 or rk[s[0]] > kd[0] + dkd:
                w = np.minimum(w, (y[on] - rk[s[0]]) / h)
            if s[-1] < len(rk) - 1:
                w = np.minimum(w, (rk[s[-1]] - y[on]) / h)
            phi[on] = w[:, None] * row + (1.0 - w[:, None]) * phi[on]
    return x, y, phi


def stable_domain(ax, m, scale=(1e7, 1e5), zorder=0.5, edge=True, fill=True, lw=0.9, color=None):
    """Fill the nominally stable domain and draw its boundary (see boundary_field)."""
    x, y, phi = boundary_field(m)
    if fill:
        ax.contourf(x / scale[0], y / scale[1], phi, levels=[0.0, 9.0], colors=[FILL], zorder=zorder)
    if edge:
        ax.contour(x / scale[0], y / scale[1], phi, levels=[0.0], colors=[color or EDGE], linewidths=lw,
                   zorder=zorder + 0.1)


def curve(y, x, n=10):
    """Monotone cubic through the rows (y increasing) for drawing; passes through every computed point."""
    from scipy.interpolate import PchipInterpolator
    y, x = np.asarray(y, float), np.asarray(x, float)
    if len(y) < 3 or not np.all(np.isfinite(x)):
        return y, x
    q = np.linspace(0, len(y) - 1, n * (len(y) - 1) + 1)
    yy = np.interp(q, np.arange(len(y)), y)
    return yy, PchipInterpolator(y, x)(yy)


def row_plot(ax, x, y, **kw):
    """Plot x against the row coordinate y as a smooth curve."""
    yy, xx = curve(y, x)
    kw.setdefault("solid_joinstyle", "round")
    return ax.plot(xx, yy, **kw)
