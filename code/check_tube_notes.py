"""Two remarks on the evacuated tube with viscous damping (Supplement S11): share of the vehicles without an upper end of the stable interval, and the
guideway sample that sets the pooled beta = 3 frontier of the current command for the wall of 16 mm.

Usage (from the code folder):   python check_tube_notes.py <results dir>        a few seconds, stored samples only -> check_tube_notes.txt
"""
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import analyse_tube_shell as at  # noqa: E402


def main(tmp):
    L = []
    for h in (22, 16):
        data, which, fac, w = at.load(tmp, h)
        for c, name in enumerate(at.NAMES):
            hi, lo = (np.array([d["%s_%d" % (k, c)][1:49] for d in data], float) for k in ("hi", "lo"))      # (guideway, vehicle, row)
            v = w / w.sum()
            x = (v[:, None] * np.isinf(hi).mean(axis=1)).sum(axis=0)
            L.append("wall %d mm, %s: weighted share of the vehicles without an upper end, largest over the rows %.1e" % (h, name, x.max()))
            if h == 16 and c == 2:
                with np.load(os.path.join(tmp, "tube_shell_M075.npz")) as d:
                    nom, m, low = d["nom_16_2"], d["m_all_16_2"], d["lower_16_2"]
                div = np.nanmedian(lo)
                for j in (0, 1):
                    q = nom[j] * (1 - m[j] / 100)
                    i = np.flatnonzero((np.where(np.isnan(hi[:, :, j]), 0.0, hi[:, :, j]) <= 1.001 * q).any(axis=1))
                    L.append("   row %d: pooled upper frontier %.4g A/m, lower beta = 3 frontier over the divergence boundary %.3f (median lower end %.4g); guideways with vehicles below the upper one: %s"
                             % (j + 1, q, low[j], div, "; ".join("sample %d, E x %.3f, weight %.1e" % (k, fac[k, 1], v[k]) for k in i[:8])))
    print("\n".join(L))
    with open(os.path.join(tmp, "check_tube_notes.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results"))
