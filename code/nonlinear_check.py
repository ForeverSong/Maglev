"""Nonlinear checks at the stability boundary (V/Vc = 0.8).

Uses the finite-guideway transient model with the exact pre-contact nonlinear electromagnetic equations and
unlimited voltage (legacy/finite_mission_transient.py).
The perturbation is an initial vertical offset z0 of the vehicle, with the current set so that the magnetic force
equals the weight (I = a*Delta); the nominal gap is 15 mm.  For each Kd row the nominal boundary Kp* is taken from
the classifier (reliability.boundary on results/gamma_table_v080.npz).

Two parts:
  onset  - Kp = f*Kp* with f = 0.98, 1.02, 1.05 and a small offset (10 um) over a long distance: does the
           oscillation outside the boundary level off at a small amplitude (supercritical onset) or grow to
           contact (subcritical onset, or a limit cycle larger than the gap)?
  basin  - Kp = f*Kp* with f = 0.5, 0.8, 0.95: the largest initial offset that does not lead to contact
           (bisection in ln z0 between 10 um and 5 mm), i.e. the size of the region of attraction along z.

Usage (from the code folder):
    python nonlinear_check.py <folder of finite_mission_transient.py> <results dir> [onset distance m] [basin distance m] [n_processes]
e.g. on Windows:
    python nonlinear_check.py legacy ../results 12000 1000 8
Output: <results>/nonlinear_check/onset_*.csv (time histories), onset.csv, basin.csv, summary.json.
"""
import sys, os, json, csv, math
import numpy as np
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

ROWS = [1.75e5, 2.5e5, 3.25e5, 4.25e5, 5.25e5]
ONSET_F = [0.98, 1.02, 1.05]
BASIN_F = [0.5, 0.8, 0.95]
SPAN = 16.0
Z_LO, Z_HI, N_BISECT = 1e-5, 5e-3, 9


def simulate(fe_dir, path, kp, kd, z0, dist):
    sys.path.insert(0, fe_dir)
    import finite_mission_transient as fmt
    from pathlib import Path
    return fmt.simulate(fmt.Mission(kp=kp, kd=kd, initial_z_m=z0, distance_m=dist), Path(path))


def envelope(path):
    """Largest |gap perturbation| in each support span."""
    x, e = [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            x.append(float(r["distance_m"]))
            e.append(abs(float(r["gap_perturbation_m"])))
    x, e = np.asarray(x), np.asarray(e)
    k = (x // SPAN).astype(int)
    env = np.zeros(k.max() + 1)
    np.maximum.at(env, k, e)
    return env


def onset_job(args):
    fe_dir, outdir, kd, kstar, f, z0, dist = args
    label = "onset_Kd%.3g_f%.2f" % (kd, f)
    path = os.path.join(outdir, label + ".csv")
    m = simulate(fe_dir, path, f * kstar, kd, z0, dist)
    env = envelope(path)
    n = len(env)
    q = [env[max(int(n * a) - 3, 0):max(int(n * a) + 3, 1)].max() for a in (0.1, 0.25, 0.5, 0.75)] + [env[-6:].max()]
    contact = m["status"] != "mission_completed_no_contact"
    if contact:
        outcome = "grows to contact"
    elif q[-1] < 0.5 * q[0]:
        outcome = "decays"
    elif abs(q[-1] / q[-2] - 1.0) < 0.1 and abs(q[-2] / q[-3] - 1.0) < 0.1:
        outcome = "levels off"
    else:
        outcome = "still growing" if q[-1] > q[-2] else "still decaying"
    return dict(label=label, Kd=kd, Kp=f * kstar, factor=f, z0_mm=1e3 * z0, status=m["status"],
                distance_m=m["computed_distance_m"], min_gap_mm=1e3 * m["min_gap_m"],
                envelope_mm=[1e3 * v for v in q], max_voltage_V=m["max_abs_voltage_V"], outcome=outcome)


def basin_job(args):
    fe_dir, outdir, kd, kstar, f, dist = args
    tmpfile = os.path.join(outdir, "_basin_%d_%d.csv" % (int(kd), int(1000 * f)))
    lo, hi = math.log(Z_LO), math.log(Z_HI)
    ok = lambda z: simulate(fe_dir, tmpfile, f * kstar, kd, z, dist)["status"] == "mission_completed_no_contact"
    if not ok(Z_LO):
        zc = 0.0
    elif ok(Z_HI):
        zc = float("inf")
    else:
        for _ in range(N_BISECT):
            mid = 0.5 * (lo + hi)
            if ok(math.exp(mid)):
                lo = mid
            else:
                hi = mid
        zc = math.exp(lo)
    for suffix in ("", "_warmup"):
        p = tmpfile.replace(".csv", suffix + ".csv")
        if os.path.exists(p):
            os.remove(p)
    if os.path.exists(tmpfile.replace(".csv", ".json")):
        os.remove(tmpfile.replace(".csv", ".json"))
    return dict(Kd=kd, Kp=f * kstar, factor=f, z_crit_mm=1e3 * zc, z_crit_upper_mm=1e3 * math.exp(hi))


def main(fe_dir, tmp, dist_onset=12000.0, dist_basin=1000.0, nproc=2):
    import reliability as rl
    fe_dir = os.path.abspath(fe_dir)
    tab = dict(np.load(os.path.join(tmp, "gamma_table_v080.npz")))
    kstar, fr = rl.boundary(tab, rl.vehicle_params(np.zeros(len(rl.VEHICLE))), ROWS)
    outdir = os.path.join(tmp, "nonlinear_check")
    os.makedirs(outdir, exist_ok=True)
    onset = [(fe_dir, outdir, kd, ks, f, 1e-5, dist_onset) for kd, ks in zip(ROWS, kstar) for f in ONSET_F]
    basin = [(fe_dir, outdir, kd, ks, f, dist_basin) for kd, ks in zip(ROWS, kstar) for f in BASIN_F]
    with Pool(nproc) as pool:
        r_onset = pool.map(onset_job, onset)
        r_basin = pool.map(basin_job, basin)
    for r in r_onset:
        j = ROWS.index(r["Kd"])
        r["Kp_star"], r["Omega_frac"] = float(kstar[j]), float(fr[j])
    with open(os.path.join(outdir, "onset.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kd", "Kp_star", "Omega_frac", "factor", "z0_mm", "status", "distance_m", "min_gap_mm",
                    "env_10pct_mm", "env_25pct_mm", "env_50pct_mm", "env_75pct_mm", "env_end_mm", "max_voltage_V", "outcome"])
        for r in r_onset:
            w.writerow([r["Kd"], r["Kp_star"], r["Omega_frac"], r["factor"], r["z0_mm"], r["status"], r["distance_m"],
                        r["min_gap_mm"]] + r["envelope_mm"] + [r["max_voltage_V"], r["outcome"]])
    with open(os.path.join(outdir, "basin.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r_basin[0]))
        w.writeheader()
        w.writerows(r_basin)
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(dict(onset=r_onset, basin=r_basin), f, indent=1)
    print("ONSET (z0 = 10 um, %.0f m)" % dist_onset)
    for r in r_onset:
        print("Kd %.3g  Kp/Kp* %.2f  %-18s  distance %6.0f m  envelope at 10/25/50/75/100%% of the run: %s mm  max |U| %.0f V"
              % (r["Kd"], r["factor"], r["outcome"], r["distance_m"], "/".join("%.4f" % v for v in r["envelope_mm"]),
                 r["max_voltage_V"]))
    print("BASIN (largest initial offset without contact over %.0f m)" % dist_basin)
    for r in r_basin:
        print("Kd %.3g  Kp/Kp* %.2f  z_crit %.3f mm (next tried %.3f mm)" % (r["Kd"], r["factor"], r["z_crit_mm"], r["z_crit_upper_mm"]))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], float(a[3]) if len(a) > 3 else 12000.0, float(a[4]) if len(a) > 4 else 1000.0,
         int(a[5]) if len(a) > 5 else 2)
