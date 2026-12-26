"""Double-loop reliability analysis with guideway-level uncertainty (V/Vc = 0.8 nominal).

Usage (from the code folder):
    python run_double_loop.py <results dir> [n_guideway] [n_processes] [seed] [tag] [cov spec]
e.g. on Windows:
    python run_double_loop.py ../results 200 8
With a tag and a cov spec the guideway-level coefficients of variation of the random-variable table are replaced, e.g.
    python run_double_loop.py ../results 200 8 2026 ks035 ks=0.35
    python run_double_loop.py ../results 200 8 2026 zeta060 zeta=0.60
and the results go to <results>/double_loop_<tag>/ (summarise with: python analyse_double_loop.py <results> <tag>).
A seventh argument sets the nominal speed ratio (0.3, 0.8 or 1.25; default 0.8), e.g.
    python run_double_loop.py ../results 200 8 2026 v030 "" 0.3
    python run_double_loop.py ../results 200 8 2026 v125 "" 1.25

Outer loop: n_guideway independent samples of (ks, EI, rhoA, zeta, V) from
reliability.GUIDEWAY (plain Monte Carlo).  For each sample a reduced
compliance table is built (60 Omega samples, nfreq 12001) and a quadratic
surrogate of ln Kp*(Kd) in the four vehicle-level variables is fitted on 48
Latin-hypercube points (|u| <= 4) and checked on 12 held-out points.  The
conditional frontiers (quantiles of Kp* at Phi(-beta)) are computed from 1e6
surrogate samples per guideway sample, and 20 000 of these samples are kept for
pooling.  Results are written to <results>/double_loop[_tag]/g_XXXX.npz (one file per
outer sample, so that an interrupted run can be resumed) and summarised by
analyse_double_loop.py.

Cost per outer sample: about 15-30 s on one core.

Every file records the vehicle mass model (m_half_width, vehicle_spec); the run refuses to add samples to a
folder that holds results of another mass model.  The results for the corrected mass model (+-7.53 %) use
tags beginning with M075, e.g.  python run_double_loop.py ../results 200 8 2026 M075
"""
import sys, os, time
import numpy as np
from dataclasses import replace
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

KDF = np.round(np.arange(1.0e5, 6.0001e5, 1.0e4), 1)
ROWS = {0.3: np.round(np.arange(0.6e5, 2.5001e5, 0.05e5), 1), 0.8: KDF, 1.25: np.round(np.arange(0.9e5, 4.5001e5, 0.1e5), 1)}
BETAS = [0.0, 1.0, 2.0, 3.0, 4.0]
N_FIT, N_CHECK, N_SAMPLES, N_KEEP = 48, 12, 1_000_000, 20_000


def one(args):
    g, ug, outdir, gw, spec, speed = args
    kdf = ROWS[speed]
    path = os.path.join(outdir, "g_%04d.npz" % g)
    if os.path.exists(path):
        return g, "exists"
    import build_gamma_table as bg
    import reliability as rl
    import surrogate as sg
    import frontier_analysis as fa
    from karel_hill import KarelParameters
    t0 = time.time()
    p0 = KarelParameters()
    fac = {rv.name: float(rv.x_factor(u)) for rv, u in zip(gw, ug)}
    pg = replace(p0, **{k: getattr(p0, k) * f for k, f in fac.items() if k != "V"})
    V = speed * p0.Vc * fac["V"]
    tab = bg.build(pg, V, n_interior=60, nfreq=12001)
    Ufit = sg.design(N_FIT, umax=4.0, seed=1000 + g)
    Uchk = sg.design(N_CHECK, umax=3.0, seed=5000 + g)
    Kf, Ff = _evaluate(tab, Ufit, pg, kdf)
    Kc, Fc = _evaluate(tab, Uchk, pg, kdf)
    coef = fa.fit(Ufit, Kf, rl.VEHICLE)
    err = np.nanmax(np.abs(np.exp(fa.predict_log(coef, Uchk, rl.VEHICLE)) - Kc) / Kc, axis=0)
    mech = np.where(Ff == 0.0, 0, np.where(Ff == 0.5, 2, 1))
    switch = np.array([len(set(mech[np.isfinite(Ff[:, j]), j])) > 1 for j in range(len(kdf))])
    Y = fa.sample(coef, rl.VEHICLE, N_SAMPLES, seed=9000 + g)
    F = fa.frontier(Y, BETAS)
    np.savez(path, g=g, ug=ug, factors=np.array([fac[rv.name] for rv in gw]), cov_spec=spec, speed=speed, KDF=kdf, betas=BETAS,
             frontier=F, coef=coef, err=err, switch=switch, keep=Y[:N_KEEP].astype(np.float32),
             K_fit=Kf, F_fit=Ff, U_fit=Ufit, m_half_width=rl.M_HALF_WIDTH, vehicle_spec=rl.vehicle_spec(),
             seconds=time.time() - t0)
    return g, "%.0f s" % (time.time() - t0)


def _evaluate(tab, U, pg, kdf):
    import reliability as rl
    K = np.zeros((len(U), len(kdf)))
    F = np.zeros_like(K)
    for s, u in enumerate(U):
        K[s], F[s] = rl.boundary(tab, rl.vehicle_params(u, p0=pg), kdf)
    return K, F


def guideway_rvs(spec=""):
    """Guideway-level variables of the random-variable table, with coefficients of variation replaced as in 'ks=0.35,zeta=0.6'."""
    import reliability as rl
    over = dict(item.split("=") for item in spec.split(",") if item)
    unknown = set(over) - {rv.name for rv in rl.GUIDEWAY}
    if unknown:
        raise SystemExit("unknown variable in cov spec: %s" % sorted(unknown))
    return tuple(replace(rv, cov=float(over[rv.name])) if rv.name in over else rv for rv in rl.GUIDEWAY)


def main(tmp, ng=200, nproc=2, seed=2026, tag="", spec="", speed=0.8):
    import reliability as rl
    outdir = os.path.join(tmp, "double_loop" + ("_" + tag if tag else ""))
    os.makedirs(outdir, exist_ok=True)
    rl.check_result_dir(outdir)
    print("vehicle level: %s" % rl.vehicle_spec(), flush=True)
    gw = guideway_rvs(spec)
    if speed not in ROWS:
        raise SystemExit("speed ratio must be one of %s" % sorted(ROWS))
    rng = np.random.default_rng(seed)
    Ug = rng.standard_normal((ng, 5))
    t0 = time.time()
    with Pool(nproc) as pool:
        for k, (g, msg) in enumerate(pool.imap_unordered(one, [(g, Ug[g], outdir, gw, spec, speed) for g in range(ng)])):
            print("%4d/%d  sample %4d: %s  (elapsed %.0f s)" % (k + 1, ng, g, msg, time.time() - t0), flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]) if len(a) > 2 else 200, int(a[3]) if len(a) > 3 else 2, int(a[4]) if len(a) > 4 else 2026,
         a[5] if len(a) > 5 else "", a[6] if len(a) > 6 else "", float(a[7]) if len(a) > 7 else 0.8)
