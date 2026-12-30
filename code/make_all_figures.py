"""Draw all figures of the manuscript into ../figures (or the folder given as second argument).

Usage:  python make_all_figures.py [results dir] [figure dir]

With Times New Roman installed (Windows, macOS) the figures use it; otherwise a Times clone is used.
Figures are drawn at the text width of the manuscript (4.79 in = 345 pt, elsarticle preprint 10pt); fig_design_margins needs design_margins.py
to have been run once (it writes design_margins_<tag>.npz from the existing surrogates, a few seconds).
"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from multiprocessing import Pool

import figstyle as fs
import make_fig_model, make_fig_method, make_fig_speeds, make_fig_flowchart
import make_fig_frontier_vehicle, make_fig_mechanism_map, make_fig_frontier_all, make_fig_speed_frontiers
import make_fig_nonlinear, make_fig_design_margins, make_fig_tube, make_fig_range, make_fig_mc_convergence, make_fig_measurement_update

JOBS = [("fig_model.pdf", make_fig_model.draw, True), ("fig_method.pdf", make_fig_method.draw, True),
        ("fig_speeds_validation.pdf", make_fig_speeds.draw, True), ("fig_flowchart.pdf", make_fig_flowchart.draw, False),
        ("fig_frontier_vehicle_v080.pdf", make_fig_frontier_vehicle.draw, True),
        ("fig_mechanism_map_v080.pdf", make_fig_mechanism_map.draw, True),
        ("fig_frontier_all_v080.pdf", make_fig_frontier_all.draw, True),
        ("fig_measurement_update.pdf", make_fig_measurement_update.draw, True),
        ("fig_speed_frontiers.pdf", make_fig_speed_frontiers.draw, True),
        ("fig_tube.pdf", make_fig_tube.draw, True), ("fig_range.pdf", make_fig_range.draw, True),
        ("fig_design_margins.pdf", make_fig_design_margins.draw, True),
        ("fig_nonlinear_v080.pdf", make_fig_nonlinear.draw, True), ("fig_mc_convergence.pdf", None, True)]


def one(a):
    k, tmp, figdir = a
    name, draw, needs_data = JOBS[k]
    font = fs.apply()
    if draw is None:
        make_fig_mc_convergence.main(tmp, figdir)                   # Supplement S7
        return name, font
    fig = draw(tmp) if needs_data else draw()
    fig.savefig(os.path.join(figdir, name))
    plt.close(fig)
    return name, font


if __name__ == "__main__":
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "results")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "figures")
    os.makedirs(figdir, exist_ok=True)
    with Pool(4) as pool:
        for name, font in pool.imap_unordered(one, [(k, tmp, figdir) for k in range(len(JOBS))][::-1], chunksize=1):
            print("saved", name, "| font:", font, flush=True)
