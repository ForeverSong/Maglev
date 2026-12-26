"""Effect of the former tracking-jump test of prob_stability.crossings (jump_tol 0.6) on the results of the paper.

Usage (from the code folder):
    python check_jump_test.py <results dir> nominal [n_proc]      nominal guideway: 120 rows per speed, and 256 vehicles on the rows of the paper
    python check_jump_test.py <results dir> controls [n_proc] <backup dir>   unaffected guideway samples, repeated with the corrected classifier
    python check_jump_test.py <results dir> move <backup dir>     moves the result files of the affected guideway samples (those with a
                                                              design point without boundary) so that run_double_loop.py repeats them
    python check_jump_test.py <results dir> fe [n_proc] <backup dir>   finite-element Floquet check of crossings that the test had rejected or that
                                                              lie at small gains: nominal guideway at the three speeds, and the
                                                              guideway samples in the backup with the largest weights
    python check_jump_test.py <results dir> soft [n_proc]         spectral radius of the FE model over the gains SOFT_KP for the guideway
                                                              samples at V/Vc = 1.25 that still have design points without a boundary
Output: check_jump_test_<mode>[_TAG].txt.  One to two minutes each.
"""
import glob
import os
import shutil
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

TABLES = {0.3: os.path.join("tables", "speed_0p30.npz"), 0.8: "gamma_table_v080.npz", 1.25: os.path.join("tables", "speed_1p25.npz")}
# tag of the double loop -> (speed ratio, seed, number of samples, cov spec)
WIDE = "ks=0.45,zeta=0.70,rhoA=0.10"
LOOPS = {"M075": (0.8, 2026, 200, ""), "M075_tailIS": (0.8, 3031, 400, WIDE), "M075_v030": (0.3, 2026, 200, ""),
         "M075_v030_tailIS": (0.3, 3031, 400, WIDE), "M075_v125": (1.25, 2026, 200, ""), "M075_v125_tailIS": (1.25, 3031, 400, WIDE)}


SOFT_KP = (1.5e4, 3e4, 6e4, 1.2e5, 2.5e5, 5e5, 1e6, 3e6)


def soft(a):
    f, u, kd = a
    import fe_floquet as ff
    import reliability as rl
    from dataclasses import replace
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    fac = dict(zip([rv.name for rv in rl.GUIDEWAY], f))
    pp = rl.vehicle_params(u, p0=replace(p0, **{k: getattr(p0, k) * x for k, x in fac.items() if k != "V"}))
    m, S, _ = ff.make_model(M=pp.M, R=pp.R, C=pp.C, gap=pp.gap, EI=pp.EI, rhoA=pp.rhoA, ks=pp.ks, zeta=pp.zeta, speed_ratio=1.25 * fac["V"],
                            speed_reference_vc=p0.Vc, elements_per_span=4, sponge=40.0, sponge_start=0.5)
    return [ff.spectral_radius(m, S, k, kd, 160) for k in SOFT_KP]


def low():
    from run_lowgain import low_priority
    low_priority()


def nominal(a):
    tmp, v, U, rows = a
    import prob_stability as ps
    import reliability as rl
    tab = dict(np.load(os.path.join(tmp, TABLES[v])))
    F, V, diff, n = tab["frac"], float(tab["V"]), {}, 0
    for u in U:
        pp = rl.vehicle_params(u)
        ev = ps.eig_sweep(pp, V, F * 2 * np.pi * V / pp.L, tab["H"], tab["cp"], rows, int(tab["N"]), int(tab["cp_order"]), int(tab["gamma_order"]))
        for kd, e in zip(rows, ev):
            tr = ps.track_branches(e)
            a_, b_ = ([c for c in ps.crossings(tr, F, jump_tol=t) if c[0] > 0] for t in (0.6, 1.0))
            n += 1
            if a_ != b_:
                diff[kd] = diff.get(kd, 0) + 1
    return v, len(U), n, diff


def control(a):
    tag, g, ug, out = a
    import run_double_loop as dl
    v, _, _, spec = LOOPS[tag]
    d = os.path.join(out, tag)
    os.makedirs(d, exist_ok=True)
    dl.one((g, ug, d, dl.guideway_rvs(spec), spec, v))
    return tag, g


def fe(a):
    """FE boundary relative to the classifier, from ln rho at 0.97, 1.00 and 1.03 of the classifier value; rho at the middle of the window."""
    label, v, f, u, kd = a
    import build_gamma_table as bg
    import fe_floquet as ff
    import prob_stability as ps
    import reliability as rl
    from dataclasses import replace
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    fac = dict(zip([rv.name for rv in rl.GUIDEWAY], f))
    pp = rl.vehicle_params(u, p0=replace(p0, **{k: getattr(p0, k) * x for k, x in fac.items() if k != "V"}))
    tab = bg.build(pp, v * p0.Vc * fac["V"], n_interior=60, nfreq=12001)
    F, V = tab["frac"], float(tab["V"])
    kdiv = pp.R * np.sqrt(pp.M * pp.g / pp.C)
    e = ps.eig_sweep(pp, V, F * 2 * np.pi * V / pp.L, tab["H"], tab["cp"], np.array([kd]), int(tab["N"]), int(tab["cp_order"]), int(tab["gamma_order"]))
    tr = ps.track_branches(e[0])
    old, new = (min([c[0] for c in ps.crossings(tr, F, jump_tol=t) if c[1] > 0 and c[0] > 1.05 * kdiv] or [np.nan]) for t in (0.6, 1.0))
    m, S, _ = ff.make_model(M=pp.M, R=pp.R, C=pp.C, gap=pp.gap, EI=pp.EI, rhoA=pp.rhoA, ks=pp.ks, zeta=pp.zeta, speed_ratio=v * fac["V"],
                            speed_reference_vc=p0.Vc, elements_per_span=4, sponge=40.0, sponge_start=0.5)
    rel = (0.97, 1.0, 1.03)
    lr = np.log([ff.spectral_radius(m, S, r * new, kd, 320 if v == 0.3 else 160) for r in rel])
    k = next((rel[i] - lr[i] * (rel[i + 1] - rel[i]) / (lr[i + 1] - lr[i]) for i in (0, 1) if lr[i] <= 0 < lr[i + 1]), np.nan)
    return label, v, kd, kdiv, old, new, k, ff.spectral_radius(m, S, np.sqrt(kdiv * new), kd, 320 if v == 0.3 else 160)


def main(tmp, mode, arg="14", backup=""):
    import results
    t0, L = time.time(), []
    if mode == "move":
        for tag in LOOPS:
            src, dst = os.path.join(tmp, "double_loop_" + tag), os.path.join(arg, "double_loop_" + tag)
            bad = [f for f in sorted(glob.glob(os.path.join(src, "g_*.npz"))) if np.isnan(np.load(f)["K_fit"]).any()]
            if bad:
                os.makedirs(dst, exist_ok=True)
            for f in bad:
                shutil.move(f, os.path.join(dst, os.path.basename(f)))
            L.append("%s: %d files moved to %s" % (tag, len(bad), dst))
    elif mode == "nominal":
        import run_double_loop as dl
        from scipy.stats import norm, qmc
        U = norm.ppf(np.clip(qmc.Sobol(4, scramble=True, seed=77).random(256), 1e-9, 1 - 1e-9))
        jobs = [(tmp, v, np.zeros((1, 4)), x) for v in TABLES for x in np.array_split(np.round(np.arange(5e3, 6.0001e5, 5e3), 1), 2)]
        jobs += [(tmp, v, u, dl.ROWS[v]) for v in TABLES for u in np.array_split(U, 8)]
        acc = {}
        with Pool(int(arg), initializer=low) as pool:
            for v, nu, n, d in pool.imap(nominal, jobs):
                e = acc.setdefault((v, nu > 1), [0, {}])
                e[0] += n
                for k, c in d.items():
                    e[1][k] = e[1].get(k, 0) + c
        for (v, veh), (n, d) in acc.items():
            L.append("V/Vc = %.2f, %s: %d sample-row pairs, crossings differ on %d; rows %s"
                     % (v, "256 vehicles on the rows of the paper" if veh else "nominal vehicle, Kd = 0.05-6.0e5", n, sum(d.values()),
                        ", ".join("%.3ge5 (%d)" % (k / 1e5, c) for k, c in sorted(d.items())) or "none"))
    elif mode == "controls":
        out, rng, jobs = os.path.join(tmp, "check_jump_test"), np.random.default_rng(12), []
        for tag, (v, seed, ng, spec) in LOOPS.items():
            Ug = np.random.default_rng(seed).standard_normal((ng, 5))
            assert all(os.path.exists(os.path.join(tmp, "double_loop_" + tag, "g_%04d.npz" % g)) for g in range(ng)), "run run_double_loop.py first"
            new = {int(os.path.basename(f)[2:6]) for f in glob.glob(os.path.join(backup, "double_loop_" + tag, "g_*.npz"))}
            old = np.array(sorted(set(range(ng)) - new))
            jobs += [(tag, int(g), Ug[g], out) for g in rng.choice(old, 14 if v == 1.25 else 7, replace=False)]
        dev = {}
        with Pool(int(arg), initializer=low) as pool:
            for tag, g in pool.imap_unordered(control, jobs):
                a_, b_ = (np.load(os.path.join(d, "g_%04d.npz" % g)) for d in (os.path.join(tmp, "double_loop_" + tag), os.path.join(out, tag)))
                assert np.allclose(a_["factors"], b_["factors"], rtol=1e-12)
                dev.setdefault(tag, []).append(np.abs(a_["K_fit"] / b_["K_fit"] - 1).max())
        for tag, d in dev.items():
            L.append("%s: %d unaffected guideway samples repeated, 48 vehicles on all rows: largest relative difference of Kp* %.1e" % (tag, len(d), max(d)))
    elif mode == "soft":
        P = np.load(results.path(tmp, "double_loop_pack", "v125_tailIS"))
        assert not np.isnan(np.load(results.path(tmp, "double_loop_pack", "v125"))["K_fit"]).any()
        n = np.isnan(P["K_fit"][:, :, P["KDF"] < 1.45e5])
        idx = np.where(n.any(axis=(1, 2)))[0]
        j = n[idx].sum(axis=1).argmax(axis=1)
        s = [int(np.where(n[i, :, k])[0][0]) for i, k in zip(idx, j)]
        with Pool(int(arg), initializer=low) as pool:
            rho = np.array(pool.map(soft, [(P["factors"][i], P["U_fit"][i][q] if P["U_fit"].ndim == 3 else P["U_fit"][q], float(P["KDF"][k])) for i, q, k in zip(idx, s, j)]))
        for i, k, r in zip(idx, j, rho):
            L.append("sample %3d: ks %.2f, zeta %.2f; design points without boundary on Kd = %.1fe5: %d of 48; one of them in the FE model: rho %.4f-%.4f over Kp = 1.5e4-3e6 V/m"
                     % (P["g"][i], P["factors"][i, 0], P["factors"][i, 3], P["KDF"][k] / 1e5, n[i, :, k].sum(), r.min(), r.max()))
        L.append("%d guideway samples, ks factors %.2f-%.2f; unstable at every gain in the FE model: %d" % (len(idx), P["factors"][idx, 0].min(), P["factors"][idx, 0].max(), (rho.min(axis=1) > 1).sum()))
    elif mode == "fe":
        import pooled_tail_mis as pm
        jobs = [("nominal", v, np.ones(5), np.zeros(4), kd) for v in TABLES for kd in (3e3, 5e3, 7e3, 1e4, 1.5e4, 2e4)]
        jobs += [("nominal", 1.25, np.ones(5), np.zeros(4), kd) for kd in (2.5e4, 3e4, 3.5e4, 4e4, 4.5e4, 5e4)]
        for tag in ("M075_v125", "M075_v125_tailIS"):
            D = [np.load(f) for f in sorted(glob.glob(os.path.join(backup, "double_loop_" + tag, "g_*.npz")))]
            fac = np.array([d["factors"] for d in D])
            w = np.exp(pm.logdens(fac, {}) - pm.logdens(fac, dict((r[0], r[1]) for r in pm.RUNS)["tailIS" if "tailIS" in tag else ""]))
            nan = np.array([np.isnan(d["K_fit"][:, 0]).sum() for d in D])
            for i in np.argsort(-w * nan)[:12]:
                for s in np.where(np.isnan(D[i]["K_fit"][:, 0]))[0][:2]:
                    jobs.append((tag, 1.25, fac[i], D[i]["U_fit"][s], float(D[i]["KDF"][0])))
        with Pool(int(arg), initializer=low) as pool:
            res = pool.map(fe, jobs, chunksize=1)
        for lab, sel in ([("nominal guideway, V/Vc = %.2f" % v, [r for r in res if r[0] == "nominal" and r[1] == v]) for v in TABLES]
                         + [("guideway samples without boundary before, Kd = 0.9e5", [r for r in res if r[0] != "nominal"])]):
            k = np.array([r[6] for r in sel])
            L.append("%s: %d cases, upper end of the window %.3g-%.3g V/m; lost by the former test in %d; FE boundary against classifier %+.2f to %+.2f %%, not "
                     "bracketed %d; largest rho at the middle of the window %.4f" % (lab, len(sel), min(r[5] for r in sel), max(r[5] for r in sel),
                     sum(np.isnan(r[4]) for r in sel), 100 * (np.nanmin(k) - 1), 100 * (np.nanmax(k) - 1), np.isnan(k).sum(), max(r[7] for r in sel)))
        for r in res:
            if r[0] == "nominal":
                L.append("   V/Vc = %.2f, Kd = %.1fe4: window %.3f-%.3fe4 V/m (former test %.3fe4), FE %+.2f %%" % (r[1], r[2] / 1e4, r[3] / 1e4, r[5] / 1e4, r[4] / 1e4, 100 * (r[6] - 1)))
    L.append("%.0f s" % (time.time() - t0))
    with open(results.path(tmp, "check_jump_test_" + mode).replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[2] not in ("nominal", "controls", "move", "fe", "soft"):
        raise SystemExit(__doc__)
    main(*sys.argv[1:5])
