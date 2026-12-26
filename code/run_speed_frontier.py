"""Vehicle-level reliability frontiers on the nominal guideway (surrogate + quantiles), at one speed.

Usage:  python run_speed_frontier.py <results dir> <tag> [normalM]     tag: 0p30, 0p80 or 1p25

Compliance table: <results>/gamma_table_v080.npz for 0p80, <results>/tables/speed_<tag>.npz otherwise.
Design and validation: 240 Latin-hypercube points (|u| <= 4) for the fit of the quadratic surrogate of
ln Kp*(Kd) in the four vehicle-level variables, 60 points (|u| <= 3) for the check; rows whose held-out
error exceeds 1 % (or with points that are unstable for all gains) are flagged as not valid.  The frontiers
are quantiles of 4e6 surrogate samples; first-order Sobol indices and the tail importance vectors at
beta = 2 and 3 (normalised conditional mean of u in the failure tail) are stored as well.

Output: results.name("frontier_vehicle_<v080|0p30|1p25>"), e.g. frontier_vehicle_v080_M075.npz.
With the third argument "normalM" the vehicle mass is taken as normal with the same coefficient of
variation (comparison of distribution models); the surrogate is fitted on its own design, which covers
the wider normal range, and the output is results.name("frontier_vehicle_v080_normalM").
"""
import sys, os, time
from dataclasses import replace
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import reliability as rl
import surrogate as sg
import frontier_analysis as fa
import results
from karel_hill import KarelParameters

ROWS = {"0p30": np.round(np.arange(0.6e5, 2.5001e5, 0.05e5), 1),
        "0p80": np.round(np.arange(1.0e5, 6.0001e5, 1.0e4), 1),
        "1p25": np.round(np.arange(0.9e5, 4.5001e5, 0.1e5), 1)}
OUT = {"0p30": "frontier_vehicle_0p30", "0p80": "frontier_vehicle_v080", "1p25": "frontier_vehicle_1p25"}
BETAS = [0.0, 1.0, 2.0, 3.0, 4.0]


def main(tmp, tag, variant=""):
    results.check_model()
    rvs = rl.VEHICLE
    if variant == "normalM":
        rvs = (rl.RV("M", "vehicle", "normal", cov=rl.VEHICLE[0].cov_effective),) + tuple(rl.VEHICLE[1:])
    elif variant:
        raise SystemExit("unknown variant %r" % variant)
    print("vehicle level: %s" % rl.vehicle_spec(rvs), flush=True)
    tpath = os.path.join(tmp, "gamma_table_v080.npz") if tag == "0p80" else os.path.join(tmp, "tables", "speed_%s.npz" % tag)
    tab = dict(np.load(tpath))
    KDF = ROWS[tag]
    t0 = time.time()
    Ud = sg.design(240, rvs=rvs, seed=1)
    Kd_, Fd = sg.evaluate(tab, Ud, KDF, rvs=rvs)
    Uv = sg.design(60, rvs=rvs, seed=2, umax=3.0)
    Kv, Fv = sg.evaluate(tab, Uv, KDF, rvs=rvs)
    coef = fa.fit(Ud, Kd_, rvs)
    err = np.abs(np.exp(fa.predict_log(coef, Uv, rvs)) - Kv) / Kv
    maxerr = np.nanmax(err, axis=0)
    nan_rows = (np.isnan(Kd_).mean(axis=0) > 0.0) | (np.isnan(Kv).mean(axis=0) > 0.0)
    valid = (maxerr < 0.01) & ~nan_rows
    Y, U = fa.sample(coef, rvs, 4_000_000, seed=7, return_u=True)
    F = fa.frontier(Y, BETAS)
    S = fa.sobol_first(coef, rvs, n=100000)
    A2, A3 = fa.tail_alpha(Y, U, 2.0), fa.tail_alpha(Y, U, 3.0)
    kdet, frdet = rl.boundary(tab, KarelParameters(), KDF)
    base = OUT[tag] + ("_normalM" if variant else "")
    np.savez(results.path(tmp, base), KDF=KDF, valid=valid, maxerr=maxerr, betas=BETAS, frontier=F, sobol=S,
             alpha2=A2, alpha3=A3, coef=coef, k_det=kdet, fr_det=frdet, Kd_design=Kd_, Fd=Fd, U_design=Ud,
             m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(rvs))
    m3 = (kdet - F[3]) / kdet
    print("[%s%s] %.0f s; rows valid %d of %d; invalid: %s" % (tag, variant, time.time() - t0, valid.sum(), len(KDF),
          [float(k) for k in KDF[~valid]]))
    print("[%s%s] beta=3 margin below the deterministic boundary on valid rows: %.1f%% to %.1f%% (median %.1f%%)"
          % (tag, variant, 100 * np.nanmin(m3[valid]), 100 * np.nanmax(m3[valid]), 100 * np.nanmedian(m3[valid])))
    print("[%s%s] Sobol S_M on valid rows: %.2f to %.2f (median %.2f)" % (tag, variant, S[0, valid].min(),
          S[0, valid].max(), np.median(S[0, valid])))
    print("written %s" % results.name(base))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
