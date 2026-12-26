"""Validation of the Hill stability boundary against FE Floquet multipliers.

Usage:  python validate_fe_floquet.py <results dir> [part]

Part 1 (``sens``)   ring-length sensitivity of the FE check with and without the
                    absorbing sponge, at Kd = 3.25e5 and the nominal Hill boundary.
Part 2 (``bound``)  FE boundary for three vehicle masses on three Kd rows: the
                    spectral radius is evaluated at five Kp around the Hill
                    boundary and the crossing rho = 1 is interpolated.
Part 3 (``upper``)  the same for the upper (returning) branch of the boundary, nominal mass.
Output: fe_floquet_sensitivity.csv, fe_floquet_boundary.csv, fe_floquet_boundary_upper.csv in the results dir.
"""
import sys, os, time, csv
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import prob_stability as ps
import fe_floquet as ff
from karel_hill import KarelParameters

SPONGE = dict(sponge=40.0, sponge_start=0.5)
ROWS = [2.75e5, 3.25e5, 4.25e5]
MASS_FACTORS = [0.90, 1.00, 1.10]
REL = [0.94, 0.97, 1.00, 1.03, 1.06]


def hill_boundary(tab, pp, Kd):
    frac, V = tab["frac"], float(tab["V"])
    om1 = 2.0 * np.pi * V / pp.L
    ev = ps.eig_sweep(pp, V, frac * om1, tab["H"], tab["cp"], [Kd], int(tab["N"]), int(tab["cp_order"]), int(tab["gamma_order"]))
    cr = ps.crossings(ps.track_branches(ev[0]), frac)
    kdiv = pp.R * np.sqrt(pp.M * pp.g / pp.C)
    return min(c[0] for c in cr if c[1] > 0 and c[0] > 1.5 * kdiv)


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def part_sens(tmp, tab):
    p0 = KarelParameters()
    Kd = 3.25e5
    Kp = hill_boundary(tab, p0, Kd)
    rows, t0 = [], time.time()
    for ns, kw in [(16, {}), (32, {}), (64, {}), (16, SPONGE), (32, SPONGE), (48, SPONGE), (64, SPONGE),
                   (32, dict(sponge=80.0, sponge_start=0.5)), (32, dict(sponge=40.0, sponge_start=0.35))]:
        m, S, _ = ff.make_model(n_spans=ns, **kw)
        rho = ff.spectral_radius(m, S, Kp, Kd, 160)
        rows.append(dict(n_spans=ns, sponge=kw.get("sponge", 0.0), sponge_start=kw.get("sponge_start", 0.0), Kp=Kp, Kd=Kd, fe_radius=rho))
        print("spans=%2d sponge=%4.0f start=%.2f rho=%.5f (%.0f s)" % (ns, rows[-1]["sponge"], rows[-1]["sponge_start"], rho, time.time() - t0), flush=True)
    write(os.path.join(tmp, "fe_floquet_sensitivity.csv"), rows)


def part_bound(tmp, tab, n_spans=32, rows_kd=None, mass_factors=None, outname="fe_floquet_boundary.csv"):
    p0 = KarelParameters()
    rows, t0 = [], time.time()
    for mf in (mass_factors or MASS_FACTORS):
        pp = KarelParameters(M=p0.M * mf)
        m, S, _ = ff.make_model(M=p0.M * mf, n_spans=n_spans, **SPONGE)
        for Kd in (rows_kd or ROWS):
            kh = hill_boundary(tab, pp, Kd)
            rho = np.array([ff.spectral_radius(m, S, r * kh, Kd, 160) for r in REL])
            lr = np.log(rho)
            kfe = np.nan
            for a in range(len(REL) - 1):
                if lr[a] <= 0.0 < lr[a + 1]:
                    t = -lr[a] / (lr[a + 1] - lr[a])
                    kfe = kh * (REL[a] + t * (REL[a + 1] - REL[a]))
            rows.append(dict(M_factor=mf, Kd=Kd, hill_Kp=kh, fe_Kp=kfe, rel_diff=(kfe - kh) / kh, n_spans=n_spans,
                             **{"rho_%.2f" % r: x for r, x in zip(REL, rho)}))
            print("M x%.2f Kd=%.3g: Hill %.3fe6, FE %.3fe6, diff %+.2f%%  rho=%s (%.0f s)"
                  % (mf, Kd, kh / 1e6, kfe / 1e6, 100 * (kfe - kh) / kh, np.array2string(rho, precision=4), time.time() - t0), flush=True)
    write(os.path.join(tmp, outname), rows)
    d = np.array([r["rel_diff"] for r in rows])
    print("FE vs Hill boundary: median |diff| = %.2f%%, max = %.2f%% over %d points" % (100 * np.nanmedian(np.abs(d)), 100 * np.nanmax(np.abs(d)), len(d)))


if __name__ == "__main__":
    tmp = sys.argv[1]
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    tab = np.load(os.path.join(tmp, "gamma_table_v080.npz"))
    if part in ("sens", "all"):
        part_sens(tmp, tab)
    if part in ("bound", "all"):
        part_bound(tmp, tab)
    if part in ("upper", "all"):
        # upper branch of the boundary, nominal mass
        part_bound(tmp, tab, rows_kd=[4.75e5, 5.25e5, 5.75e5], mass_factors=[1.0], outname="fe_floquet_boundary_upper.csv")
