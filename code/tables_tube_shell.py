"""LaTeX rows of the supplement table on the evacuated tube with wall modes, and the derived numbers quoted in Section 6.1 and Supplement S11.

Usage (from the code folder):   python tables_tube_shell.py <results dir>          (seconds; needs analyse_tube_shell.py and nonlinear_shell.py run)
Output: tables_tube_shell[_TAG].txt.
"""
import os
import re
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "legacy")]
import results  # noqa: E402

CONF = ("single mass, ideal voltage", "suspension, lag 0.2 ms", "suspension, current command 1 ms")
DIV = (9.71 * (7650 * 9.81 / 0.05) ** 0.5,) * 2 + ((7650 * 9.81 / 0.05) ** 0.5,)          # divergence boundary: V/m, V/m, A/m
NAME = dict(EI="E", rhoA="\\rho", zeta="\\zeta", ks="k_{\\mathrm s}", V="V")


def main(tmp):
    d, v = np.load(results.path(tmp, "tube_shell")), np.load(os.path.join(tmp, "nonlinear_shell.npz"))
    g = [str(x) for x in d["variables"]]
    L = ["Table, evacuated tube: Kd | wall 22 mm: Kp*, critical frequency (rad/s), beta=3 margins vehicle and all (%), guideway share (%), leading property, lowest boundary 200-1000 km/h (%) | wall 16 mm: the same"]
    first = lambda h, c: np.array([NAME[g[i]] for i in np.argmax(d["first_%d_%d" % (h, c)], axis=0)])
    for c in range(3):
        rows, u = d["rows_22_%d" % c], 1e5 if c < 2 else 1e4
        for j, kd in enumerate(rows):
            s = "$%s$" % (("%.1f" % (kd / 1e4)) if c < 2 else "%.1f" % kd)
            for h in (22, 16):
                q = {k: d["%s_%d_%d" % (k, h, c)][j] for k in ("nom", "w", "m_veh", "m_all", "share", "lower")}
                gain = q["nom"] * (1 - q["m_all"] / 100) > q["lower"] * DIV[c]                    # upper above lower beta = 3 frontier
                s += " & $%s$ & $%.0f$ & $%.1f$ & %s & $%.0f$ & $%s$ & %s" % ("%#.3g" % (q["nom"] / u) if q["nom"] / u < 1e3 else "%.0f" % (q["nom"] / u), q["w"], q["m_veh"], "$%.1f$" % q["m_all"] if gain else "none", 100 * q["share"], first(h, c)[j],
                                                                                   "$%.0f$" % (100 * d["kmh_%d_%d" % (h, c)][:, j].min() / d["kmh_%d_%d" % (h, c)][-1, j]) if c < 2 else "")
            L.append(s.replace(".$ &", "$ &") + "\\\\")
    n_half = n_volt = 0
    for h in (22, 16):
        for c in range(3):
            q = {k: d["%s_%d_%d" % (k, h, c)] for k in ("nom", "m_veh", "m_all", "lo", "up", "lower", "share", "shift", "wnone")}
            sh, f = 100 * q["share"], q["shift"][np.isfinite(q["shift"])]
            L.append("wall %d mm, %s: beta=3 margin %.1f-%.1f %% (median %.1f), vehicle level %.1f-%.1f (median %.1f); guideway share %.0f-%.0f %% (median %.0f), more than half on %d of %d rows; support share of the guideway variance at most %.1f %%; lower end x %.2f-%.2f; largest weight without a stable gain %.1e; rows without a gain between the lower and the upper beta=3 frontier: %s%s"
                     % (h, CONF[c], q["m_all"].min(), q["m_all"].max(), np.median(q["m_all"]), q["m_veh"].min(), q["m_veh"].max(), np.median(q["m_veh"]), sh.min(), sh.max(), np.median(sh), (sh > 50).sum(), len(sh),
                        100 * d["first_%d_%d" % (h, c)][g.index("ks")].max(), q["lower"].min(), q["lower"].max(), q["wnone"].max(),
                        ", ".join("%.3g" % x for x in d["rows_%d_%d" % (h, c)][q["nom"] * (1 - q["m_all"] / 100) <= q["lower"] * DIV[c]]) or "none",
                        "; factor in Kd against the nominal boundary at the same Kp %.2f-%.2f (median %.2f, %d rows)" % (f.min(), f.max(), np.median(f), len(f)) if len(f) else ""))
            r = first(h, c)
            L.append("   leading property of the guideway: " + ", ".join("%s on %d" % (x, (r == x).sum()) for x in sorted(set(r))) + " of %d rows" % len(r)
                     + "; its first-order share %.0f-%.0f %% of the guideway variance" % (100 * d["first_%d_%d" % (h, c)].max(axis=0).min(), 100 * d["first_%d_%d" % (h, c)].max()))
            if c < 2:
                n_half, n_volt = n_half + (sh > 50).sum(), n_volt + len(sh)
                k = d["kmh_%d_%d" % (h, c)]
                L.append("   nominal boundary: ratio of the largest to the smallest row %.0f; steps between neighbouring rows up to x %.1f; lowest value between %d and %d km/h: %s %% of that at 1000 km/h"
                         % (q["nom"].max() / q["nom"].min(), (q["nom"][1:] / q["nom"][:-1]).max(), d["kmh"][0], d["kmh"][-1], " ".join("%.0f" % x for x in 100 * k.min(axis=0) / k[-1])))
    L.append("voltage control, both walls: guideway share above one half on %d of %d rows" % (n_half, n_volt))
    L.append("Table, largest Kp (1e5 V/m) at which an offset of 1 mm decays, suspension and lag; frontier = pooled beta=3")
    for i, h in enumerate(v["walls"]):
        k, b = d["nom_%d_1" % h], d["nom_%d_1" % h] * (1 - d["m_all_%d_1" % h] / 100)
        f = lambda y: " & ".join("$%#.3g$" % (x / 1e5) if x < 1e7 else "$%.0f$" % (x / 1e5) for x in y).replace(".$", "$")
        L += ["wall %d mm, nominal: %s" % (h, f(k)), "wall %d mm, frontier: %s" % (h, f(b))]
        for n, u in enumerate(v["umax"]):
            lo = v["lo"][i, n]
            L.append("wall %d mm, %g kV: %s | frontier lower on %d of %d rows; limit/nominal %.2f-%.2f; limit in units of Umax/z0 %.2f-%.2f; frontier below the limit by (%%) %s"
                     % (h, u / 1e3, f(lo), (b <= lo).sum(), len(b), (lo / k).min(), (lo / k).max(), (lo * 1e-3 / u).min(), (lo * 1e-3 / u).max(), " ".join("%.1f" % x for x in 100 * (1 - b / lo))))
    b = {}                                                  # nominal boundary with a frequency-independent loss factor (check_tube_damping.py)
    for line in open(os.path.join(tmp, "check_tube_damping.txt"), encoding="utf-8"):
        q = re.match(r"wall (\d+) mm, configuration (\d), (viscous|loss factor [\d.]+): boundary \(1e5 V/m\)(.*?)\|", line)
        if q:
            b[int(q[1]), int(q[2]), q[3]] = np.array([float(x) for x in q[4].split()])
    for h in (22, 16):
        for c in range(2):
            for law in ("loss factor 0.0166", "loss factor 0.0020"):
                r = 100 * (b[h, c, law] / b[h, c, "viscous"] - 1)
                L.append("wall %d mm, %s, %s instead of viscous damping: nominal boundary %+.0f to %+.0f %% (median %+.0f)" % (h, CONF[c], law, r.min(), r.max(), np.median(r)))
    f = results.path(tmp, "tube_lines")
    if os.path.exists(f):                                   # single lines and simulated commissioning test (tube_lines.py)
        t = np.load(f)
        s, b3, b5 = [str(x) for x in t["scenarios"]], list(t["betas_22"]).index(3.0), list(t["betas_22"]).index(5.6)
        L.append("Table, single lines, suspension and lag: Kd | wall 22 mm: beta=5.6 margin of the vehicle level, frontiers met for 95 % of the guideways at beta=3 and 5.6, pooled beta=3 margin before and after the test (median line), gain (%) | wall 16 mm: the same")
        col = {}
        for h in (22, 16):
            k, p, F = t["nom_%d" % h], t["prior_%d" % h], t["F_%d" % h][s.index("dfx")]
            col[h] = [t["veh_%d" % h][b5], t["c95_%d" % h][b3], t["c95_%d" % h][b5], 100 * (1 - p / k), 100 * (1 - np.median(F, axis=0) / k), 100 * (F.mean(axis=0) / p - 1)]
            med = lambda x: "%.1f-%.1f (median %.1f)" % (x.min(), x.max(), np.median(x))
            L.append("wall %d mm: beta=5.6 vehicle level %s; 95 %% of the guideways beta=3 %s, beta=5.6 %s; before the test %s, after %s; expected gain %s; points gained by the test per row %s"
                     % ((h,) + tuple(med(x) for x in col[h]) + (med(col[h][3] - col[h][4]),)))
        for j, kd in enumerate(t["rows_22"]):
            L.append("$%.1f$ & " % (kd / 1e4) + " & ".join("$%.1f$" % c[j] if i < 5 else "$%.0f$" % c[j] for h in (22, 16) for i, c in enumerate(col[h])) + "\\\\")
    path = results.path(tmp, "tables_tube_shell").replace(".npz", ".txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
