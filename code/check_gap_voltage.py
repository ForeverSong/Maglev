"""Voltage that the PD control demands for a gap error of 1 mm at the critical frequency w* of the stability boundary: |Kp + i w* Kd| x 1 mm (Section 2).

Steel tube: nominal boundary and frequency of check_tube_steel_nominal.py, and the pooled beta = 3 and annual 1e-3 frontiers at the same frequency.
Reference guideway at V/Vc = 0.8: one nominal table.

Usage (from the code folder):   python check_gap_voltage.py <results dir>        a few seconds -> check_gap_voltage.txt
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "legacy")]


def main(tmp):
    import analyse_tube as at
    import gamma_fast as gf
    import results
    import two_mass as tm
    from karel_hill import KarelParameters
    f = lambda x, q="%.2f": " ".join(q % y for y in x)
    volt = lambda kp, kd, w: abs(kp + 1j * w * kd) * 1e-6                   # kV for 1 mm
    L = []
    with np.load(os.path.join(tmp, "tube_steel_nominal.npz")) as d, np.load(results.path(tmp, "tube_design")) as g:
        rows, k, w = d["rows"], d["nom_1000"], d["freq_1000"]
        L.append("steel tube, Kd (1e4 V s/m) %s: frequency (rad/s) %s" % (f(rows / 1e4, "%.1f"), f(w, "%.1f")))
        for name, y in (("nominal boundary", k), ("pooled beta = 3", g["nom"] * (1 - g["m_all"] / 100)), ("annual target 1e-3", g["nom"] * (1 - g["year_margins"][list(g["year_targets"]).index(1e-3)] / 100))):
            L.append("   %-20s voltage for 1 mm (kV) %s, from Kp alone %s" % (name, f(volt(y, rows, w)), f(y * 1e-6)))
    p = KarelParameters()
    ratio, kd, anchor = at.CASES["v080"]
    m = kd >= 2.4e5
    st = (kd[m], anchor, None, 0.0, "lag")
    tab = gf.build(p, ratio * p.Vc)
    lo, hi, om, _ = tm.windows(p, tab, *st)
    w = np.array([at.dominant(p, tab, a, b, x, *st[2:]) for a, b, x in zip(kd[m], hi, om)])
    v = volt(hi, kd[m], w)
    L.append("reference guideway, V/Vc = 0.8, Kd (1e5 V s/m) %s: frequency (rad/s) %s" % (f(kd[m] / 1e5, "%.1f"), f(w, "%.0f")))
    L.append("   nominal boundary     voltage for 1 mm (kV) %s (%.0f-%.0f), from Kp alone %s" % (f(v, "%.0f"), v.min(), v.max(), f(hi * 1e-6, "%.0f")))
    print("\n".join(L))
    with open(os.path.join(tmp, "check_gap_voltage.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
