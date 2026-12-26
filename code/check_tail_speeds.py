"""Checks of the double loops at V/Vc = 0.3 and 1.25 on the guideway samples that govern the pooled beta = 3 frontier.

Usage (from the code folder):   python check_tail_speeds.py <results dir> [n_processes]
e.g.  python check_tail_speeds.py ../results 16            (a few minutes)
      python check_tail_speeds.py ../results 16 fe         repeat part 2 only; part 1 from the stored file

1. Row reference at V/Vc = 1.25.  The row count assumes N_0 = 1 unstable exponent below the divergence boundary.  At
   supercritical speed a guideway with very soft supports can have an instability for every Kp.  For every guideway sample of the two loops whose own V/Vc exceeds OWN_MIN, and for five vehicles (nominal,
   M and C at +-1.5 standard normal values), the row reference is compared with the column count anchored at
   Kd = 4e5 V s/m, Kp = 1e7 V/m on the rows of the double loop.
2. Finite-element Floquet check, as in fe_check_guideways.py: on the rows FE_ROWS the N_TOP guideway samples with the
   largest contribution to the pooled failure probability at the combined beta = 3 frontier; nominal vehicle; the gain at
   which the spectral radius of the FE model passes one is compared with the boundary position of the classifier.  At
   V/Vc = 0.3 both the surrogate rows and the directly simulated rows are included.  A gain-independent instability would
   show as a spectral radius above one below the boundary as well (additional point at half the boundary gain).
Output: check_tail_speeds[_TAG].npz and .txt.
"""
import sys, os, time
import numpy as np
from dataclasses import replace
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

OWN_MIN = 1.40
FE_ROWS = {"v125": (0.9e5, 1.0e5, 1.1e5, 1.5e5, 2.0e5, 2.5e5, 3.0e5), "v030": (2.0e5, 2.5e5), "v030d": (0.85e5, 1.15e5, 1.45e5, 1.70e5, 1.90e5)}
SPEED = {"v125": 1.25, "v030": 0.3, "v030d": 0.3}
N_TOP = 3
REL = (0.5, 0.94, 0.97, 1.00, 1.03, 1.06)
KD_ANCHOR, KP_REF = 4.0e5, 1.0e7


def own_ratio(speed, fac):
    """V/Vc with the critical speed of the sample itself; Vc of a beam on a Winkler foundation ~ (ks EI)^(1/4) / rhoA^(1/2)."""
    return speed * fac[:, 4] / ((fac[:, 0] * fac[:, 1]) ** 0.25 / fac[:, 2] ** 0.5)


def table(speed, f):
    import build_gamma_table as bg
    import reliability as rl
    from karel_hill import KarelParameters
    p0 = KarelParameters()
    fac = dict(zip([rv.name for rv in rl.GUIDEWAY], f))
    pg = replace(p0, **{k: getattr(p0, k) * x for k, x in fac.items() if k != "V"})
    return p0, pg, fac, bg.build(pg, speed * p0.Vc * fac["V"], n_interior=60, nfreq=12001)


def reference(a):
    i, f, rows = a
    import reliability as rl
    import prob_stability as ps
    _, pg, _, tab = table(1.25, f)
    out = []
    for u in ((0, 0, 0, 0), (-1.5, 0, 0, 0), (1.5, 0, 0, 0), (0, -1.5, 0, 0), (0, 1.5, 0, 0)):
        pp = rl.vehicle_params(np.array(u, float), p0=pg)
        k, _ = rl.boundary(tab, pp, rows)
        *_, shift = ps.stability_map_anchored(pp, float(tab["V"]), tab["frac"], tab["H"], tab["cp"], np.array([KP_REF]), rows,
                                              KP_REF, KD_ANCHOR, N=int(tab["N"]), cp_order=int(tab["cp_order"]), gamma_order=int(tab["gamma_order"]))
        out.append(np.column_stack([k, shift]))
    return i, np.array(out)                                                        # (vehicle, row, [Kp*, shift])


def fe(a):
    case, kd, run, g, f, share = a
    import reliability as rl
    import fe_floquet as ff
    p0, pg, fac, tab = table(SPEED[case], f)
    pp = rl.vehicle_params(np.zeros(4), p0=pg)
    k, fr = rl.boundary(tab, pp, [kd])
    m, S, _ = ff.make_model(M=pp.M, R=pp.R, C=pp.C, gap=pp.gap, EI=pp.EI, rhoA=pp.rhoA, ks=pp.ks, zeta=pp.zeta,
                            speed_ratio=SPEED[case] * fac["V"], speed_reference_vc=p0.Vc, elements_per_span=4, sponge=40.0, sponge_start=0.5)
    lr = np.log([ff.spectral_radius(m, S, r * k[0], kd, 160) for r in REL])
    kfe = np.nan
    for i in range(1, len(REL) - 1):
        if lr[i] <= 0.0 < lr[i + 1]:
            kfe = REL[i] - lr[i] * (REL[i + 1] - REL[i]) / (lr[i + 1] - lr[i])
            break
    return case, kd, run, g, share, f, k[0], fr[0], kfe, lr


def select(tmp):
    import results
    import pooled_tail_mis as pm
    out = []
    for case in ("v125", "v030"):
        mis = np.load(results.path(tmp, "pooled_tail_mis_" + case, "baseline_tailIS"))
        subs = (case, case + "_tailIS")
        data = [np.load(results.path(tmp, "frontier_double_loop_v080", s)) for s in subs]
        pack = [np.load(results.path(tmp, "double_loop_pack", s)) for s in subs]
        nog = np.concatenate([np.isnan(p["K_fit"]).any(axis=1) for p in pack])
        cond = np.where(nog[:, None, :], np.nan, np.concatenate([d["cond"] for d in data]))
        fac = np.vstack([d["factors"] for d in data])
        which, w = mis["which"], mis["weights"]
        for kd in FE_ROWS[case]:
            j, r = int(np.argmin(np.abs(data[0]["KDF"] - kd))), int(np.argmin(np.abs(mis["KDF"] - kd)))
            c = w * pm.cdfs(np.log(cond[:, :, j]), np.array([np.log(mis["est"][1, r])]))[:, 0]
            for i in np.argsort(-c)[:N_TOP]:
                out.append((case, kd, int(which[i]), int(i), fac[i], float(c[i] / c.sum())))
        if case == "v125":
            soft = np.where(own_ratio(1.25, fac) > OWN_MIN)[0]
            ref = ([(int(i), fac[i], np.array(data[0]["KDF"][(data[0]["KDF"] >= 0.895e5) & (data[0]["KDF"] <= 3.105e5)])) for i in soft],
                   fac, w, which, nog)
    import pooled_direct_mis as pd
    d = np.load(results.path(tmp, "frontier_double_loop_direct_mis_v030"))
    P = np.concatenate([pd.read(tmp, s)["p"] for s in ("v030", "v030_tailIS")])
    for kd in FE_ROWS["v030d"]:
        r = int(np.argmin(np.abs(d["rows"] - kd)))
        k = int(np.searchsorted(d["Kp"], d["frontier_interp"][1, r]))
        c = d["weights"] * P[:, r, k]
        for i in np.argsort(-c)[:N_TOP]:
            out.append(("v030d", kd, int(d["which"][i]), int(i), d["factors"][i], float(c[i] / c.sum())))
    return out, ref


def main(tmp, nproc=16, only=""):
    import results
    sel, (jobs, fac, w, which, nog) = select(tmp)
    t0, lines = time.time(), []
    with Pool(nproc) as pool:
        r1 = pool.map_async(reference, [] if only == "fe" else jobs, chunksize=1)
        out = []
        for r in pool.imap(fe, sel):
            out.append(r)
            print("%-5s Kd=%.2fe5 %s sample %3d share %.2f (ks %.2f, rhoA %.2f, zeta %.2f): Kp* %.3fe7, Omega*/omega1 %.2f, FE against classifier %+.2f %%, "
                  "ln rho at half the gain %+.4f  (%.0f s)" % (r[0], r[1] / 1e5, ("baseline", "tailIS")[r[2]], r[3], r[4], r[5][0], r[5][2], r[5][3], r[6] / 1e7, r[7],
                                                               100 * (r[8] - 1), r[9][0], time.time() - t0), flush=True)
        ref = r1.get()
    if only == "fe":
        old = np.load(results.path(tmp, "check_tail_speeds"))
        assert np.allclose(old["ref_rows"], jobs[0][2]) and np.array_equal(old["ref_index"], [j[0] for j in jobs])
        ref = list(zip(old["ref_index"], old["ref"]))
    idx, R = np.array([r[0] for r in ref]), np.array([r[1] for r in ref])                                   # R (sample, vehicle, row, 2)
    rows = jobs[0][2]
    wrong = np.isfinite(R[..., 0]) & (R[..., 1] != 0)                                                      # boundary found, but wrong reference
    lines.append("row reference at V/Vc = 1.25: %d of %d guideway samples have an own V/Vc above %.2f (largest %.2f), five vehicles each"
                 % (len(idx), len(fac), OWN_MIN, own_ratio(1.25, fac).max()))
    W = w / w.sum()
    for q, kd in enumerate(rows):
        a = wrong[:, :, q].any(axis=1)
        b = np.isnan(R[:, :, q, 0]).any(axis=1)
        known = nog[idx][:, int(np.argmin(np.abs(np.load(results.path(tmp, "frontier_double_loop_v080", "v125"))["KDF"] - kd)))]
        if a.any() or b.any():
            lines.append("  Kd=%.2fe5: boundary found although the column count differs from the row reference for %d samples (weight %.1e, of which not already "
                         "counted as failed %.1e); no boundary for %d samples (weight %.1e)" % (kd / 1e5, a.sum(), W[idx[a]].sum(), W[idx[a & ~known]].sum(), b.sum(), W[idx[b]].sum()))
    ok = ~wrong.any(axis=(0, 1))
    lines.append("  rows on which the row reference is confirmed for all of them: Kd = %s" % ", ".join("%.2f" % (x / 1e5) for x in rows[ok]))
    for case in ("v125", "v030", "v030d"):
        s = [r for r in out if r[0] == case]
        d = np.array([r[8] - 1 for r in s])
        half = np.array([r[9][0] for r in s])
        lines.append("FE check %s: %d combinations of row and governing guideway sample (nominal vehicle): FE against classifier %+.2f to %+.2f %%, median |diff| %.2f %%, "
                     "not bracketed %d; unstable at half the gain %d; ks %.2f-%.2f, zeta %.2f-%.2f, rhoA %.2f-%.2f"
                     % ((case, len(s), 100 * np.nanmin(d), 100 * np.nanmax(d), 100 * np.nanmedian(np.abs(d)), np.isnan(d).sum(), (half > 0).sum())
                        + tuple(f([r[5][i] for r in s]) for i in (0, 3, 2) for f in (min, max))))
    lines.append("%.0f s with %d processes" % (time.time() - t0, nproc))
    np.savez(results.path(tmp, "check_tail_speeds"), case=[r[0] for r in out], kd=[r[1] for r in out], run=[r[2] for r in out], index=[r[3] for r in out],
             share=[r[4] for r in out], factors=np.array([r[5] for r in out]), kstar=[r[6] for r in out], fraction=[r[7] for r in out],
             kfe=[r[8] for r in out], lnrho=np.array([r[9] for r in out]), rel=REL, ref_index=idx, ref=R, ref_rows=rows)
    with open(results.path(tmp, "check_tail_speeds").replace(".npz", ".txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16, sys.argv[3] if len(sys.argv) > 3 else "")
