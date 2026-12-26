"""Finite-element Floquet check of the classifier on the guideway samples that govern the pooled beta = 3 frontier.

Usage (from the code folder):   python fe_check_guideways.py <results dir> [n_processes]
e.g.  python fe_check_guideways.py ../results 8            (a few minutes)

The check of Section 3 uses the nominal guideway.  Here the governing samples of the double loops at V/Vc = 0.8 are used:
on each row of ROWS the N_TOP guideway samples with the largest contribution to the pooled failure probability at the
combined beta = 3 frontier (weights and conditional distribution functions of pooled_tail_mis.py), in the baseline and in
the importance-sampling loop.  For each pair (guideway sample, row) and for two vehicles, the nominal one and an adverse
one (light, small electromagnet constant: standard normal values -1.5 along the gradient of ln Kp*), the boundary
position of the classifier is compared with the gain at which the spectral radius of the FE model passes one
(interpolation of ln rho between 0.97, 1.00 and 1.03 of the classifier value, as in validate_fe_floquet.py).
Mesh: four elements per span as in Section 3; on the upper branch (Kd >= 4.8e5), where the difference is largest, also
six, for the governing samples and for the nominal guideway.
Output: fe_check_guideways[_TAG].npz and .txt.
"""
import sys, os, time
import numpy as np
from dataclasses import replace
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

ROWS = (2.5e5, 3.2e5, 3.8e5, 5.0e5, 5.8e5)
N_TOP = 3
REL = (0.97, 1.00, 1.03)
SPONGE = dict(sponge=40.0, sponge_start=0.5)


def select(tmp):
    """[(row, run, index in run, factors, share of the pooled Pf, vehicle gradient)] of the governing samples."""
    import results
    import pooled_tail_mis as pm
    mis = np.load(results.path(tmp, "pooled_tail_mis_v080", "baseline_tailIS"))
    data = [np.load(results.path(tmp, "frontier_double_loop_v080", s)) for s in ("", "tailIS")]
    pack = [np.load(results.path(tmp, "double_loop_pack", s)) for s in ("", "tailIS")]
    cond = np.concatenate([d["cond"] for d in data])
    fac = np.vstack([d["factors"] for d in data])
    coef = np.concatenate([p["coef"] for p in pack])
    which, w = mis["which"], mis["weights"]
    first = np.array([np.argmax(which == k) for k in range(2)])
    out = []
    for kd in ROWS:
        j = int(np.argmin(np.abs(data[0]["KDF"] - kd)))
        r = int(np.argmin(np.abs(mis["KDF"] - kd)))
        F = pm.cdfs(np.log(cond[:, :, j]), np.array([np.log(mis["est"][1, r])]))[:, 0]
        c = w * F / (w * F).sum()
        for i in np.argsort(-c)[:N_TOP]:
            out.append((kd, int(which[i]), int(i - first[which[i]]), fac[i], float(c[i]), coef[i, 1:5, j]))
    return out


def one(a):
    kd, run, g, f, share, grad, ne = a
    import build_gamma_table as bg
    import reliability as rl
    import fe_floquet as ff
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    fac = dict(zip([rv.name for rv in rl.GUIDEWAY], f))
    pg = replace(p0, **{k: getattr(p0, k) * x for k, x in fac.items() if k != "V"})
    tab = bg.build(pg, 0.8 * p0.Vc * fac["V"], n_interior=60, nfreq=12001)
    # gradient of ln Kp* with respect to the standard normal variables (elasticity times relative scatter)
    s = np.array([rv.cov_effective for rv in rl.VEHICLE]) * grad
    adverse = -1.5 * np.sign(s) * (np.abs(s) > 0.1 * np.abs(s).max())
    res = []
    for u in (np.zeros(4), adverse):
        pp = rl.vehicle_params(u, p0=pg)
        k, fr = rl.boundary(tab, pp, [kd])
        m, S, _ = ff.make_model(M=pp.M, R=pp.R, C=pp.C, gap=pp.gap, EI=pp.EI, rhoA=pp.rhoA, ks=pp.ks, zeta=pp.zeta,
                                speed_ratio=0.8 * fac["V"], speed_reference_vc=p0.Vc, elements_per_span=ne, **SPONGE)
        lr = np.log([ff.spectral_radius(m, S, r * k[0], kd, 160) for r in REL])
        kfe = np.nan
        for i in range(len(REL) - 1):
            if lr[i] <= 0.0 < lr[i + 1]:
                kfe = REL[i] - lr[i] * (REL[i + 1] - REL[i]) / (lr[i + 1] - lr[i])
        res.append((k[0], fr[0], kfe, *lr, *u))
    return kd, run, g, share, f, np.array(res), ne


def main(tmp, nproc=8):
    import results
    sel = select(tmp)
    nom = [(kd, -1, -1, np.ones(5), 0.0, next(s[5] for s in sel if s[0] == kd)) for kd in ROWS if kd >= 4.8e5]
    jobs = [s + (6,) for s in sel + nom if s[0] >= 4.8e5] + [s + (4,) for s in sel + nom]       # slow ones first
    t0, out = time.time(), []
    with Pool(nproc) as pool:
        for r in pool.imap(one, jobs):
            out.append(r)
            kd, run, g, share, f, a, ne = r
            print("%d elements, Kd=%.1fe5 %s sample %3d (share of Pf %.2f; ks %.2f, zeta %.2f, rhoA %.2f): FE against classifier %+.2f %% (nominal vehicle), "
                  "%+.2f %% (adverse)  (%.0f s)" % (ne, kd / 1e5, ("baseline", "tailIS", "nominal")[run], g, share, f[0], f[3], f[2],
                                                    100 * (a[0, 2] - 1), 100 * (a[1, 2] - 1), time.time() - t0), flush=True)
    d = np.array([r[5][:, 2] - 1 for r in out])
    fac = np.array([r[4] for r in out])
    up, ne, gov = np.array([r[0] >= 4.8e5 for r in out]), np.array([r[6] for r in out]), np.array([r[1] >= 0 for r in out])
    line = []
    for txt, s in (("governing samples, rising branch, 4 elements", gov & ~up & (ne == 4)), ("governing samples, upper branch, 4 elements", gov & up & (ne == 4)),
                   ("governing samples, upper branch, 6 elements", gov & up & (ne == 6)), ("nominal guideway, upper branch, 4 elements", ~gov & (ne == 4)),
                   ("nominal guideway, upper branch, 6 elements", ~gov & (ne == 6))):
        line.append("%s: %d guideway samples and rows, two vehicles: FE against classifier %+.2f to %+.2f %%, median |diff| %.2f %%, not bracketed %d"
                    % (txt, s.sum(), 100 * np.nanmin(d[s]), 100 * np.nanmax(d[s]), 100 * np.nanmedian(np.abs(d[s])), np.isnan(d[s]).sum()))
    fac = fac[gov]
    line += ["ks factors %.2f-%.2f, zeta %.2f-%.2f, rhoA %.2f-%.2f" % (fac[:, 0].min(), fac[:, 0].max(), fac[:, 3].min(), fac[:, 3].max(),
                                                                      fac[:, 2].min(), fac[:, 2].max()),
            "%.0f s with %d processes" % (time.time() - t0, nproc)]
    np.savez(results.path(tmp, "fe_check_guideways"), kd=[r[0] for r in out], run=[r[1] for r in out], g=[r[2] for r in out],
             share=[r[3] for r in out], factors=np.array([r[4] for r in out]), res=np.array([r[5] for r in out]), elements=ne, rel=REL)
    with open(results.path(tmp, "fe_check_guideways").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(line) + "\n")
    print("\n".join(line))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
