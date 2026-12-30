"""LaTeX rows of the supplement table on the speeds passed (the tube: tables_tube_shell.py).

Usage (from the code folder):   python tables_range_tube.py <results dir>          (seconds; needs analyse_speedrange.py)
Output: tables_range_tube[_TAG].txt.
"""
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "legacy")]
import results  # noqa: E402


def main(tmp):
    s = np.load(results.path(tmp, "speedrange"))
    L = ["Table, speeds passed (gains in 1e7 V/m, margins in %)"]
    for j, kd in enumerate(s["kd"]):
        L.append("$%.1f$ & $%.2f$ & $%.2f$ ($%.2f$) & $%.2f$ & $%.2f$ & $%.1f$ & $%.1f$ & $%.0f$ & $%.1f$ & $%.1f$\\\\"
                 % (kd / 1e5, s["nom"][j, -1] / 1e7, s["knom"][j] / 1e7, s["vmin"][j], s["K"][j, -1] / 1e7, s["k_all"][j] / 1e7, s["m_veh"][j], s["m_all"][j], 100 * s["share"][j], s["b_run"][j], s["need"][j]))
    path = results.path(tmp, "tables_range_tube").replace(".npz", ".txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
