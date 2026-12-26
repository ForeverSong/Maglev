"""Classifier against the time-domain FE simulation on the 16 x 12 gain grid (V/Vc = 0.8, nominal parameters; Section 3, Supplement S2).

Usage (from the code folder):
    python check_time_domain.py <results dir>                                      stored simulation results, a few seconds
    python check_time_domain.py <results dir> run <n> [folder of finite_mission_transient.py] [n_processes]
                                                                               repeats n gain pairs with the CPU model and compares them

Input:  gpu_fig4_192_compact.npz   time-domain FE simulation of the linearised system on a finite guideway, 4000 m (250 spans), computed with a
                                   GPU version of finite_mission_transient.py; status_code 1: contact between magnet and guideway, 0: none
        gamma_table_v080.npz       compliance table of the nominal guideway
Output: check_time_domain.txt (without "run")
"""
import os
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))


def repeat(a):
    folder, kp, kd = a
    sys.path.insert(0, folder)
    import finite_mission_transient as fmt
    with tempfile.TemporaryDirectory() as d, open(os.devnull, "w") as null:
        out, sys.stdout = sys.stdout, null
        try:
            m = fmt.simulate(fmt.Mission(kp=kp, kd=kd, nonlinear=False), Path(d) / "x.csv")
        finally:
            sys.stdout = out
    return m["status"], m["computed_distance_m"], max(abs(m["min_gap_m"] - 0.015), abs(m["max_gap_m"] - 0.015))


def main(tmp, *a):
    d = np.load(os.path.join(tmp, "gpu_fig4_192_compact.npz"))
    kp, kd, contact = d["kp"], d["kd"], d["status_code"] == 1
    if a and a[0] == "run":
        folder = a[2] if len(a) > 2 else os.path.join(here, "legacy")
        idx = np.unique(np.linspace(0, len(kp) - 1, int(a[1])).astype(int))
        with Pool(int(a[3]) if len(a) > 3 else 4) as pool:
            res = pool.map(repeat, [(folder, kp[i], kd[i]) for i in idx], chunksize=1)
        for i, (s, x, g) in zip(idx, res):
            print("Kp=%.3g Kd=%.4g: stored contact %d at %.1f m | repeated %s at %.1f m" % (kp[i], kd[i], contact[i], d["computed_distance_m"][i], s, x))
        return
    import prob_stability as ps
    from karel_hill import KarelParameters
    tab = dict(np.load(os.path.join(tmp, "gamma_table_v080.npz")))
    KP, KD = np.unique(kp), np.unique(kd)
    nu, _, _ = ps.stability_map(KarelParameters(), float(tab["V"]), tab["frac"], tab["H"], tab["cp"], KP, KD, N=int(tab["N"]),
                                cp_order=int(tab["cp_order"]), gamma_order=int(tab["gamma_order"]))
    n = nu[np.searchsorted(KD, kd), np.searchsorted(KP, kp)]
    bad = np.where((n > 0) != contact)[0]
    L = ["%d gain pairs, %d with contact, %d unstable by the classifier; the two agree at %d" % (len(kp), contact.sum(), (n > 0).sum(), len(kp) - len(bad))]
    L += ["  disagreement at Kp=%.3g, Kd=%.3g: %d unstable exponents, simulation without contact, largest gap perturbation %.1f mm"
          % (kp[i], kd[i], n[i], 1e3 * d["max_abs_gap_perturbation_m"][i]) for i in bad]
    open(os.path.join(tmp, "check_time_domain.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])