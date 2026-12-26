"""Figure: failure probability and failure mechanism over the gain plane at V/Vc = 0.8
(direct Monte Carlo with the classifier, vehicle-level variables of the random-variable table).

(a) failure probability on a normal-probability scale, with the vehicle-level frontiers of the surrogate laid over it;
(b) the mechanism of the failed samples: the hue mixes the mechanisms in proportion to their share, the depth of the
    colour follows the failure probability; with an enlargement of the 2T band.

The simulation gives counts on a 56 x 140 grid.  They are interpolated for drawing (probability_field): along each row
in the reliability index, between the rows from quantile to quantile, because the failure probability is the distribution
function of the boundary position.  The levels are smoothed over the neighbouring rows by at most half
a grid cell, the resolution of the simulation; check() prints the difference from the grid values.

Usage:  python make_fig_mechanism_map.py [results dir] [figure dir]
Inputs (results dir; result files carry the tag of results.py, e.g. _M075, deterministic maps are untagged):
        mechanism_map_v080.npz (run_mechanism_map.py), speed_map_0p80.npz, frontier_vehicle_v080.npz
Output: fig_mechanism_map_v080.pdf
"""
import sys, os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import results
import figstyle as fs

CERTAIN = "#e4e1de"
# failure probability: white (rare) over amber to deep red (almost certain)
RAMP = LinearSegmentedColormap.from_list("pfn", ["#ffffff", "#fff0cf", "#fdd08a", "#f79d52", "#e0602f", "#b3281f", "#7a1220"])
MECH_COLORS = {"static": fs.MECH["static"], "hopf": "#2f7fc1", "2T": "#ec6a1e"}
ZOOM = (0.62, 2.38, 1.36, 2.12)          # Kp (1e7 V/m) and Kd (1e5 V s/m) limits of the enlargement
B0 = 3.29                                # reliability index of 5e-4, one failure among the 2000 samples


def quantile_surface(Kp, Kd, cnt, n, y, x, fixed):
    """Interpolated count fraction of an event that is monotone in Kp (rows without any count stay zero).

    On each row the index -Phi^-1(p) is interpolated linearly in Kp and inverted for a set of levels; each level curve is
    joined over the rows by a monotone cubic.  Rows marked in `fixed` are not smoothed."""
    lev = np.linspace(B0 + 0.2, -(B0 + 0.2), 90)
    top = np.maximum(cnt[:, -1], 1)                                # plateau (samples that fail by this event at all)
    p = np.clip(cnt / top[:, None], 0.25 / n, 1 - 0.25 / n)
    b = -norm.ppf(np.maximum.accumulate(p, axis=1))
    q = np.empty((len(Kd), len(lev)))
    for j in range(len(Kd)):
        c = np.where((cnt[j] > 0) & (cnt[j] < top[j]))[0]
        lo, hi = max(c[0] - 1, 0), min(c[-1] + 1, len(Kp) - 1)
        bb = b[j, lo:hi + 1] - 1e-9 * np.arange(hi - lo + 1)
        xx = Kp[lo:hi + 1]
        slope0, slope1 = (xx[1] - xx[0]) / (bb[0] - bb[1]), (xx[-1] - xx[-2]) / (bb[-2] - bb[-1])
        q[j] = np.interp(-lev, -bb, xx)
        q[j] = np.where(lev > bb[0], xx[0] - np.minimum(lev - bb[0], 0.5) * slope0, q[j])
        q[j] = np.where(lev < bb[-1], xx[-1] + np.minimum(bb[-1] - lev, 0.5) * slope1, q[j])
    half = 0.5 * (Kp[1] - Kp[0])
    w = np.array([-3, 12, 17, 12, -3]) / 35.0                      # local parabola: keeps the slope and the curvature
    for s in fs.segments(~fixed):                                  # level curves within the resolution of the grid
        sm = q[s]
        for _ in range(3):
            r = np.pad(sm, ((2, 2), (0, 0)), mode="reflect", reflect_type="odd")
            sm = sum(w[k] * r[k:k + len(s)] for k in range(5))
        q[s] += np.clip(sm - q[s], -half, half)
    Q = np.maximum.accumulate(PchipInterpolator(Kd, q, axis=0)(y), axis=1)
    T = PchipInterpolator(Kd, top / n)(y)
    out = np.empty((len(y), len(x)))
    for i in range(len(y)):
        bi = np.interp(x, Q[i] + 1e-9 * np.arange(len(lev)), lev, left=9.0, right=-9.0)
        out[i] = T[i] * norm.cdf(-bi)
    return out


def bump_surface(Kp, Kd, cnt, n, y, x):
    """Interpolated count fraction of an event that is not monotone in Kp (cubic over the rows, linear along them)."""
    f = np.clip(PchipInterpolator(Kd, cnt / n, axis=0)(y), 0, 1)
    k = PchipInterpolator(Kp, f, axis=1)(np.clip(x, Kp[0], Kp[-1]))
    return np.clip(k, 0, 1)


def probability_field(d, nx=1500, ny=1300):
    Kp, Kd, n = d["Kp"] / 1e7, d["Kd"] / 1e5, int(d["n"])
    use = np.where([((r > 0) & (r < n)).any() for r in d["n_fail"]])[0]
    y, x = np.linspace(Kd[use[0]], Kd[use[-1]], ny), np.linspace(0, Kp[-1], nx)
    static, hopf, two = d["n_mech"][0][use], d["n_mech"][1][use], d["n_mech"][2][use]
    band = (Kd[use] > 1.45) & (Kd[use] < 2.05)                       # rows with a 2T zone: mechanism by mechanism
    total = quantile_surface(Kp, Kd[use], np.where(band[:, None], hopf, d["n_fail"][use]), n, y, x, band)
    fT = bump_surface(Kp, Kd[use], np.where(band[:, None], two, 0), n, y, x)
    fS = bump_surface(Kp, Kd[use], static, n, y, x)
    pf = np.clip(total + fT, 0, 1)
    # between two band rows the sum of the parts is certain failure where it is so on both rows
    dk = Kp[1] - Kp[0]
    full = np.array([Kp[np.where(r < n)[0][-1]] for r in d["n_fail"][use]]) + 0.5 * dk
    ib = np.where(band)[0]
    on = (y >= Kd[use][ib[0]]) & (y <= Kd[use][min(ib[-1] + 1, len(use) - 1)])
    edge = np.interp(y[on], Kd[use], full)[:, None]
    pf[on] = np.maximum(pf[on], np.clip((x[None] - edge) / dk + 1.0, 0, 1) ** 4)
    wT = np.divide(fT, pf, out=np.zeros_like(pf), where=pf > 0)
    wS = np.clip(np.divide(fS, pf, out=np.zeros_like(pf), where=pf > 0), 0, 1)
    return x, y, pf, wT, wS


def draw(tmp):
    d = dict(np.load(results.path(tmp, "mechanism_map_v080")))
    m = fs.nominal_map(tmp, "0p80")
    fv = np.load(results.path(tmp, "frontier_vehicle_v080"))
    n = int(d["n"])
    trans = (d["n_fail"] > 0) & (d["n_fail"] < n)
    shares = d["n_mech"][:, trans].sum(axis=1) / d["n_fail"][trans].sum()
    kd_f, ok, b = fv["KDF"] / 1e5, fv["valid"].astype(bool), list(fv["betas"])
    x, y, pf, wT, wS = probability_field(d)
    beta = np.clip(-norm.ppf(np.clip(pf, 1e-6, 1 - 1e-6)), -4.5, 4.5)
    ext = (x[0], x[-1], y[0], y[-1])

    fig = plt.figure(figsize=(fs.TEXT_WIDTH, 3.3))
    gs = fig.add_gridspec(1, 2, wspace=0.06, left=0.05, right=0.985, top=0.92, bottom=0.235)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1], sharey=ax)

    # soft masks: opacity rises from 0 to 1 over the outermost levels, so that the edge of the band is not pixelated
    t = np.clip((B0 - beta) / (2 * B0), 0, 1)                          # 0 at Pf = 5e-4, 1 at 1 - 5e-4
    inside = np.clip((B0 + beta) / 0.12, 0, 1)[..., None]              # 1 inside the transition zone, 0 where all fail
    grey = np.array(to_rgb(CERTAIN))

    # (a) failure probability
    rgb = RAMP(t)[..., :3] * inside + grey * (1 - inside)
    ax.imshow(rgb, extent=ext, origin="lower", aspect="auto", interpolation="bilinear", zorder=0.9)
    for s in fs.segments(ok):
        for bt, ls in ((2, (0, (4, 1.6))), (3, "-")):
            fs.row_plot(ax, fv["frontier"][b.index(float(bt)), s] / 1e7, kd_f[s], color=fs.BETA_VEH[3], lw=1.0, ls=ls, zorder=3)
    cax = ax.inset_axes([0.075, 0.87, 0.40, 0.04])
    ramp = np.linspace(0, 1, 256)[None]
    cax.imshow(ramp, extent=(0, 1, 0, 1), aspect="auto", cmap=RAMP, interpolation="bilinear")
    tk = [1e-3, 1e-1, 0.5, 0.9, 0.999]
    cax.set_xticks([(B0 + norm.ppf(p)) / (2 * B0) for p in tk])
    cax.set_xticklabels([r"$10^{-3}$", "0.1", "0.5", "0.9", "0.999"])
    cax.set_yticks([])
    cax.tick_params(labelsize=6.5, length=2, pad=1.5, top=False)
    for sp in cax.spines.values():
        sp.set_linewidth(0.5)
    cax.set_xlabel(r"$P_\mathrm{f}$ (2000 samples)", fontsize=7, labelpad=1.5)
    fs.panel(ax, "a", "failure probability")

    # (b) mechanism: hue by the shares, depth by the failure probability
    H, T, S = (np.array(to_rgb(MECH_COLORS[k])) for k in ("hopf", "2T", "static"))
    wH = np.clip(1 - wT - wS, 0, 1)
    hue = wH[..., None] * H + wT[..., None] * T + wS[..., None] * S
    depth = (np.clip((B0 - beta) / 0.25, 0, 1) * (0.30 + 0.70 * t))[..., None]
    mech = (hue * depth + (1 - depth)) * inside + grey * (1 - inside)
    ins = bx.inset_axes([0.105, 0.50, 0.45, 0.45])
    for a in (bx, ins):
        a.imshow(mech, extent=ext, origin="lower", aspect="auto", interpolation="bilinear", zorder=0.9)
    for a in (ax, bx, ins):
        fs.stable_domain(a, m, fill=False, lw=0.8, color="#33475f", zorder=2)
    for a in (ax, bx):
        a.set_xlim(0, 7.0)
        a.set_ylim(0.7, 6.0)
        a.set_xlabel(r"Proportional gain, $K_\mathrm{p}$ ($10^{7}$ V/m)")
        fs.inline(a, 6.8, 1.0, r"$P_\mathrm{f}=1$", color="#4d4d4d", size=7, ha="right", w=0)
    ax.set_ylabel(r"Derivative gain, $K_\mathrm{d}$ ($10^{5}$ V s/m)")
    bx.tick_params(labelleft=False)
    fs.panel(bx, "b", "failure mechanism")
    dark = fs.darker(MECH_COLORS["static"], 0.8)
    bx.annotate("$\\Omega=0$ crossings", xy=(5.42, 4.22), xytext=(4.75, 3.02), color=dark, fontsize=7, ha="left",
                va="center", zorder=5, arrowprops=dict(arrowstyle="-|>", lw=0.6, mutation_scale=6, color=dark,
                                                       shrinkA=1, shrinkB=1))

    ins.set_xlim(ZOOM[0], ZOOM[1])
    ins.set_ylim(ZOOM[2], ZOOM[3])
    ins.tick_params(labelsize=6, length=2, pad=1.2)
    ins.set_xticks([1, 1.5, 2])
    ins.set_yticks([1.5, 2.0])
    for sp in ins.spines.values():
        sp.set_linewidth(0.6)
    bx.add_patch(Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0], ZOOM[3] - ZOOM[2], fill=False, lw=0.6, ec="#333333",
                           zorder=4))
    bx.indicate_inset_zoom(ins, edgecolor="#333333", alpha=0.9, lw=0.6)

    h = [Patch(fc=MECH_COLORS[k], ec="none") for k in ("hopf", "2T", "static")]
    lab = [r"Hopf-type (%.1f%%)" % (100 * shares[1]), r"$2T$ resonance (%.1f%%)" % (100 * shares[2]),
           r"$\Omega=0$ (%.1f%%)" % (100 * shares[0])]
    h += [Patch(fc=CERTAIN, ec="none"), Line2D([], [], color="#33475f", lw=0.8),
          Line2D([], [], color=fs.BETA_VEH[3], lw=1.0, ls=(0, (4, 1.6))), Line2D([], [], color=fs.BETA_VEH[3], lw=1.0)]
    lab += [r"$P_\mathrm{f}=1$", "nominal boundary", r"$\beta=2$, surrogate", r"$\beta=3$, surrogate"]
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.53, -0.01), ncol=4, columnspacing=1.0,
               handletextpad=0.45, labelspacing=0.35, handlelength=1.5)
    return fig


def check(tmp):
    """Largest difference between the interpolated field and the grid values it is built from."""
    d = dict(np.load(results.path(tmp, "mechanism_map_v080")))
    x, y, pf, wT, wS = probability_field(d)
    from scipy.interpolate import RegularGridInterpolator
    Kp, Kd, p = d["Kp"] / 1e7, d["Kd"] / 1e5, d["n_fail"] / float(d["n"])
    j = np.where((Kd >= y[0]) & (Kd <= y[-1]))[0]
    Y, X = np.meshgrid(Kd[j], Kp, indexing="ij")
    e = RegularGridInterpolator((y, x), pf)(np.stack([Y.ravel(), X.ravel()], 1)).reshape(Y.shape) - p[j]
    k = np.unravel_index(np.argmax(np.abs(e)), e.shape)
    print("interpolated minus simulated Pf at the grid points: max |diff| %.3f at Kd=%.2f, Kp=%.3f; rms %.4f"
          % (np.abs(e).max(), Kd[j][k[0]], Kp[k[1]], np.sqrt(np.mean(e[(p[j] > 0) & (p[j] < 1)] ** 2))))


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    matplotlib.use("Agg")
    fs.apply()
    check(tmp)
    draw(tmp).savefig(os.path.join(figdir, "fig_mechanism_map_v080.pdf"))
