"""Build the compliance tables needed for the speed study and the guideway sensitivities.

Usage:  python run_tables.py <results dir> [n_processes]

Tables (all written to <results>/tables/):
  speed_0p30, speed_1p25            nominal guideway at V/Vc = 0.3 and 1.25
  v080_<var>_<m|p>                  V/Vc = 0.8 nominal speed (absolute V fixed) with one
                                    guideway parameter or the speed perturbed by -/+ the
                                    step below, for central-difference sensitivities
  v080_fast                         nominal, reduced settings (60 Omega points, nfreq 12001)
"""
import sys, os, time
import numpy as np
from dataclasses import replace
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

STEPS = dict(EI=0.05, rhoA=0.05, ks=0.05, zeta=0.20, V=0.01)   # relative perturbations


def job(args):
    name, kw, rel_speed, n_interior, nfreq, outdir = args
    import build_gamma_table as bg
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    p = replace(p0, **kw)
    V = rel_speed * p0.Vc            # absolute speed fixed by the nominal guideway
    t0 = time.time()
    tab = bg.build(p, V, n_interior=n_interior, nfreq=nfreq)
    np.savez(os.path.join(outdir, name + ".npz"), **tab)
    return "%-16s %5.0f s  V/Vc(own)=%.4f" % (name, time.time() - t0, tab["speed_ratio"])


def main(tmp, nproc=2):
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    outdir = os.path.join(tmp, "tables")
    os.makedirs(outdir, exist_ok=True)
    jobs = [("speed_0p30", {}, 0.30, 120, 24001, outdir), ("speed_1p25", {}, 1.25, 120, 24001, outdir),
            ("v080_fast", {}, 0.80, 60, 12001, outdir)]
    for var, h in STEPS.items():
        for sgn, tag in ((-1, "m"), (1, "p")):
            if var == "V":
                jobs.append(("v080_V_" + tag, {}, 0.80 * (1 + sgn * h), 120, 24001, outdir))
            else:
                jobs.append(("v080_%s_%s" % (var, tag), {var: getattr(p0, var) * (1 + sgn * h)}, 0.80, 120, 24001, outdir))
    jobs = [j for j in jobs if not os.path.exists(os.path.join(outdir, j[0] + ".npz"))]
    with Pool(nproc) as pool:
        for line in pool.imap_unordered(job, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
