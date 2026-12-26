"""Classifier at V/Vc = 0.3 and 1.25: stability maps, comparison with the published
curves and FE Floquet checks.

Usage:  python check_speeds.py <results dir>

For each speed:
  * N_u on a fine gain grid (for plotting) -> speed_map_<tag>.npz
  * FE Floquet spectral radius at points straddling the classifier boundary on
    a few Kd rows (+-4 % in Kp), and on a coarse grid of extra points
    -> fe_speed_<tag>.csv
"""
import sys, os, time, csv
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import prob_stability as ps
import reliability as rl
import fe_floquet as ff
from karel_hill import KarelParameters

SPEEDS = {
    "0p30": dict(ratio=0.30, kp_max=2.5e7, kd_max=2.5e5, rows=[0.9e5, 1.4e5, 1.9e5], steps=320),
    "1p25": dict(ratio=1.25, kp_max=6.0e7, kd_max=4.5e5, rows=[2.0e5, 3.0e5, 3.75e5, 4.25e5], steps=160),
}
SPONGE = dict(sponge=40.0, sponge_start=0.5)


def run(tmp, tag, cfg):
    tab = dict(np.load(os.path.join(tmp, "tables", "speed_%s.npz" % tag)))
    p0 = KarelParameters()
    kp = np.linspace(cfg["kp_max"] / 120, cfg["kp_max"], 120)
    kd = np.linspace(cfg["kd_max"] / 90, cfg["kd_max"], 90)
    t0 = time.time()
    nu, parts, _ = ps.stability_map(p0, float(tab["V"]), tab["frac"], tab["H"], tab["cp"], kp, kd,
                                    N=int(tab["N"]), cp_order=int(tab["cp_order"]), gamma_order=int(tab["gamma_order"]))
    kstar, frstar = rl.boundary(tab, p0, kd)
    np.savez(os.path.join(tmp, "speed_map_%s.npz" % tag), Kp=kp, Kd=kd, n_unstable=nu, parts=parts, kp_star=kstar, fr_star=frstar)
    print("[%s] map %dx%d in %.0f s; stable cells %d" % (tag, len(kd), len(kp), time.time() - t0, int((nu == 0).sum())), flush=True)
    m, S, _ = ff.make_model(speed_ratio=cfg["ratio"], **SPONGE)
    rows = []
    for Kd in cfg["rows"]:
        ks_, fr_ = rl.boundary(tab, p0, [Kd])
        if not np.isfinite(ks_[0]):
            continue
        for f in (0.96, 1.04):
            Kp = f * ks_[0]
            n1, _, _ = ps.stability_map(p0, float(tab["V"]), tab["frac"], tab["H"], tab["cp"], [Kp], [Kd],
                                        N=int(tab["N"]), cp_order=int(tab["cp_order"]), gamma_order=int(tab["gamma_order"]))
            rho = ff.spectral_radius(m, S, Kp, Kd, cfg["steps"])
            rows.append(dict(speed=tag, kind="boundary", Kd=Kd, Kp=Kp, rel=f, hill_Kp_star=ks_[0], hill_fr=fr_[0],
                             hill_n_unstable=int(n1[0, 0]), fe_radius=rho))
            print("[%s] Kd=%.3g Kp=%.4g (%.2f x boundary): N_u=%d rho=%.5f (%.0f s)" % (tag, Kd, Kp, f, n1[0, 0], rho, time.time() - t0), flush=True)
    # coarse grid of extra points across the plane
    for Kd in np.linspace(0.2, 0.9, 4) * cfg["kd_max"]:
        for Kp in np.linspace(0.15, 0.85, 4) * cfg["kp_max"]:
            n1, _, _ = ps.stability_map(p0, float(tab["V"]), tab["frac"], tab["H"], tab["cp"], [Kp], [Kd],
                                        N=int(tab["N"]), cp_order=int(tab["cp_order"]), gamma_order=int(tab["gamma_order"]))
            rho = ff.spectral_radius(m, S, Kp, Kd, cfg["steps"])
            rows.append(dict(speed=tag, kind="grid", Kd=Kd, Kp=Kp, rel=np.nan, hill_Kp_star=np.nan, hill_fr=np.nan,
                             hill_n_unstable=int(n1[0, 0]), fe_radius=rho))
    with open(os.path.join(tmp, "fe_speed_%s.csv" % tag), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agree = sum((r["fe_radius"] > 1.0) == (r["hill_n_unstable"] > 0) for r in rows)
    print("[%s] FE vs classifier agreement: %d of %d points (%.0f s)" % (tag, agree, len(rows), time.time() - t0), flush=True)


if __name__ == "__main__":
    tmp = sys.argv[1]
    tags = sys.argv[2:] or list(SPEEDS)
    for tag in tags:
        run(tmp, tag, SPEEDS[tag])
