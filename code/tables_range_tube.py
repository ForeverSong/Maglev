"""LaTeX rows of the supplement tables on the speeds passed and on the tube guideway, and the derived numbers quoted in the text.

Usage (from the code folder):   python tables_range_tube.py <results dir>          (seconds; needs analyse_speedrange.py and analyse_tube.py)
Output: tables_range_tube[_TAG].txt.
"""
import os
import re
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "legacy")]
import make_fig_range_tube as mf  # noqa: E402
import results  # noqa: E402


def nominal_errors(tmp, name="tube"):
    """Held-out error (%) of the vehicle-level surrogate on the nominal guideway, per row in the order of the three configurations (<name>[_TAG].txt)."""
    with open(results.path(tmp, name).replace(".npz", ".txt"), encoding="utf-8") as fh:
        return [float(x) for x in re.findall(r"error on the nominal guideway ([\d.]+) %", fh.read())]


def main(tmp):
    s, t, tv = (np.load(results.path(tmp, x)) for x in ("speedrange", "tube", "tubevac"))
    L = ["Table, speeds passed (gains in 1e7 V/m, margins in %)"]
    for j, kd in enumerate(s["kd"]):
        L.append("$%.1f$ & $%.2f$ & $%.2f$ ($%.2f$) & $%.2f$ & $%.2f$ & $%.1f$ & $%.1f$ & $%.0f$ & $%.1f$ & $%.1f$\\\\"
                 % (kd / 1e5, s["nom"][j, -1] / 1e7, s["knom"][j] / 1e7, s["vmin"][j], s["K"][j, -1] / 1e7, s["k_all"][j] / 1e7, s["m_veh"][j], s["m_all"][j], 100 * s["share"][j], s["b_run"][j], s["need"][j]))
    L.append("Table, tube with the pre-stress due to the vacuum; last three columns without it (margins in %, share in %; dash: surrogate of the nominal guideway not accurate to 1 %)")
    err = nominal_errors(tmp, "tubevac")
    assert len(err) == sum(len(tv["rows_%d" % i]) for i in range(3))
    err = iter(err)
    for i in range(3):
        u = 1e5 if i < 2 else 1e4
        for j, kd in enumerate(tv["rows_%d" % i]):
            f = tv["f_ratio_tube_%d" % i][j]
            L.append("%s & $%s$ & $%#.3g$ & $%.1f$ & %s & $%.1f$ & $%.0f$ & $%.0f$ & $%#.3g$ & $%.1f$ & $%.0f$\\\\"
                     % ("", ("%.1f" % (kd / 1e4)) if i < 2 else "%.1f" % kd, tv["nom_%d" % i][j] / u, f, "$%.1f$" % tv["m_veh_%d" % i][j] if next(err) < 1.0 else "--", tv["m_dir_%d" % i][j], 100 * tv["share_%d" % i][j],
                        100 * tv["kmh_%d" % i][:, j].min() / tv["kmh_%d" % i][-1, j], t["nom_%d" % i][j] / u, t["m_dir_%d" % i][j], 100 * t["share_%d" % i][j]))
    names = [str(x) for x in t["variables"]]
    g = ("ks", "EI", "rhoA", "zeta", "V")
    for lab, t_, i in [(a, b, i) for a, b in (("with pre-stress", tv), ("without", t)) for i in range(3)]:
        v = {n: (e * mf.SD[n]) ** 2 for n, e in zip(names, t_["f_elast_tube_%d" % i])}
        tot = sum(v[n] for n in g)
        L.append("rows on which rhoA has the largest share of the guideway-level variance: %d of %d; nominal boundary against that without pre-stress x %.2f-%.2f"
                 % (sum(max(g, key=lambda n: v[n][j]) == "rhoA" for j in range(len(tot))), len(tot), *((lambda z: (z.min(), z.max()))(t_["nom_%d" % i] / t["nom_%d" % i]))))
        L.append(lab + ", tube %d: share of the guideway-level variance (first order), median over the rows (range): " % i + ", ".join("%s %.0f %% (%.0f-%.0f)" % (n, *(100 * f(v[n] / tot) for f in (np.median, np.min, np.max))) for n in g))
        r = tot - v["rhoA"]
        L.append(lab + ", tube %d: guideway-level standard deviation that remains when rhoA is identified: %.2f of the original (median)" % (i, np.median(np.sqrt(r / tot))))
    for key in ("v030", "v080", "v125"):
        v = {n: (e * mf.SD[n]) ** 2 for n, e in zip(names, t["f_elast_%s_0" % key])}
        tot = sum(v[n] for n in g)
        L.append("reference %s: share of the guideway-level variance (first order), median: " % key + ", ".join("%s %.0f %%" % (n, 100 * np.median(v[n] / tot)) for n in g))
    a = np.concatenate([t["f_ratio_%s_0" % k] for k in ("v030", "v080", "v125")])
    b = np.concatenate([tv["f_ratio_tube_%d" % i] for i in range(3)])
    ga, gb = np.concatenate([t["f_guideway_%s_0" % k] for k in ("v030", "v080", "v125")]), np.concatenate([tv["f_guideway_tube_%d" % i] for i in range(3)])
    L.append("critical/cut-off frequency: reference %.1f-%.1f, tube with pre-stress %.1f-%.1f (at least 3 on %d of %d rows); guideway std of ln Kp*: reference %.2f-%.2f (median %.2f), tube %.3f-%.3f (median %.3f)"
             % (a.min(), a.max(), b.min(), b.max(), (b >= 3).sum(), len(b), ga.min(), ga.max(), np.median(ga), gb.min(), gb.max(), np.median(gb)))
    # speed relative to the critical speed of the sampled guideway, and rows on which the guideway level carries more than half of the variance
    import analyse_lowgain as al
    import gamma_fast as gf
    import pooled_tail_mis as pm
    import run_tube as rt
    for name, left in (("tube", 1.0), ("tubevac", gf.VACUUM)):
        fac, which = [], []
        for k, (tag, _) in enumerate(al.RUNS):
            d = os.path.join(tmp, "_".join(x for x in (name, results.TAG, tag) if x))
            for g in sorted(f for f in os.listdir(d) if f.startswith("g_") and ".part" not in f):
                with np.load(os.path.join(d, g)) as z:
                    fac.append(z["factors"])
                which.append(k)
        fac, which = np.array(fac), np.array(which)
        w, i = pm.weights(fac, al.RUNS, which), {n: k for k, n in enumerate(g_ for g_ in ("ks", "EI", "rhoA", "zeta", "V"))}
        ratio = rt.SPEED / gf.tube(vacuum=left).Vc * fac[:, i["V"]] * np.sqrt(fac[:, i["rhoA"]]) / (fac[:, i["ks"]] * fac[:, i["EI"]]) ** 0.25
        q = tv if name == "tubevac" else t
        sh = np.concatenate([q["share_%d" % k] for k in range(3)])
        L.append("%s: nominal V/Vc %.2f; above the critical speed: %d of %d guideway samples, probability %.2f; guideway share above one half on %d of %d rows; margins %.1f-%.1f %%"
                 % (name, rt.SPEED / gf.tube(vacuum=left).Vc, (ratio > 1).sum(), len(w), w[ratio > 1].sum() / w.sum(), (sh > 0.5).sum(), len(sh), *(lambda z: (z.min(), z.max()))(np.concatenate([q["m_dir_%d" % k] for k in range(3)]))))
    path = results.path(tmp, "tables_range_tube").replace(".npz", ".txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
