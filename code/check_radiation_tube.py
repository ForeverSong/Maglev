"""How much of the stable domain of the evacuated steel tube is due to its flexibility, and is there a gain between the two beta = 3 frontiers?

(1) As check_radiation.py, for the tube at 1000 km/h (tube_shell.py): nominal boundary with the full compliance, with the real part of the direct
    compliance gamma_0 only (the tube yields but takes no energy) and with a rigid guideway.
(2) For every row of the double loops: pooled beta = 3 frontier of the upper end divided by that of the lower end of the stable interval
    (analyse_tube_shell.py).  Below 1 no proportional gain meets beta = 3 on the row.
Runs in about 1 min with 12 processes and writes <results>/check_radiation_tube.txt.

Usage (from the code folder):  python check_radiation_tube.py <results dir> [n_processes]
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "legacy")]
os.environ.setdefault("RESS_TUBE", "shell22")
SPEED, CONF = 1000 / 3.6, ("single mass, ideal voltage", "suspension, lag 0.2 ms", "suspension, current command 1 ms")


def part(a):
    import tube_shell as ts
    h, fr = a
    return ts.build(ts.tube(h=1e-3 * h), SPEED, frac=fr, N=6)


def main(tmp, nproc=12, parts=6):
    from multiprocessing import Pool
    import results
    import run_tube as rt
    import tube_shell as ts
    import two_mass as tm
    z, L = np.load(results.path(tmp, "tube_shell")), []
    fr = tm.fractions(SPEED, ts.tube().L, (tm.CONFIGS[1],))[0]
    with Pool(nproc) as pool:
        q = pool.map(part, [(h, fr[i::parts]) for h in (22, 16) for i in range(parts)], chunksize=1)
    for i, h in enumerate((22, 16)):
        r, p = q[i * parts:(i + 1) * parts], ts.tube(h=1e-3 * h)
        H = np.empty((len(fr),) + r[0]["H"].shape[1:], dtype=complex)
        for j in range(parts):
            H[j::parts] = r[j]["H"]
        tab, g0 = dict(r[0], H=H, frac=fr), int(r[0]["gamma_order"])
        for c in (0, 1):
            s = rt.setting(c, p.M)
            full = tm.windows(p, tab, *s)[1]
            L.append("wall %d mm, %s: Kd (1e4 V s/m) %s" % (h, CONF[c], " ".join("%6.2g" % (x / 1e4) for x in s[0])))
            L.append("   nominal boundary (1e5 V/m)  %s | stored %s" % (" ".join("%6.3g" % (x / 1e5) for x in full), " ".join("%.3g" % (x / 1e5) for x in z["nom_%d_%d" % (h, c)])))
            for name in ("real", "rigid"):
                G = np.zeros_like(H)
                if name == "real":
                    G[:, :, g0] = H[:, :, g0].real
                x = tm.windows(p, dict(tab, H=G), *s)[1] / full
                L.append("   %-5s / full                %s | range %.3f-%.3f" % (name, " ".join("%6.3f" % y for y in x), np.nanmin(x), np.nanmax(x)))
        for c in range(3):
            up = z["nom_%d_%d" % (h, c)] * (1 - z["m_all_%d_%d" % (h, c)] / 100)
            low = z["lower_%d_%d" % (h, c)] * (1.0 if c == 2 else p.R) * np.sqrt(p.M * p.g / p.C)
            L.append("wall %d mm, %s: upper / lower beta = 3 frontier %s | rows without an admissible gain: %s"
                     % (h, CONF[c], " ".join("%.2f" % x for x in up / low), ", ".join("%.3g" % x for x in z["rows_%d_%d" % (h, c)][up < low]) or "none"))
    text = "\n".join(L) + "\n"
    print(text)
    with open(os.path.join(tmp, "check_radiation_tube.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
