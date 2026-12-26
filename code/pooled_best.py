"""Best available estimate of the pooled frontiers per speed, used by the figures and by summarize_results.py.

surrogate(tmp, case)  rows with a vehicle-level surrogate: baseline and widened double loop combined by importance sampling
                      (pooled_tail_mis.py ... baseline,tailIS <case>) where that file exists, otherwise the plain loop
direct(tmp, case)     rows without surrogate, direct double loops: combined (pooled_direct_mis.py <case>) where that file
                      exists; at V/Vc = 0.8 the rows of the 2T band, which have no widened loop, keep the plain estimate
case: v030, v080, v125.  Import module, no command line.
"""
import os
import numpy as np
import results

SUB = {"v030": "v030", "v080": "", "v125": "v125"}
TAG = {"v030": "0p30", "v080": "0p80", "v125": "1p25"}
CASE = {v: k for k, v in TAG.items()}


def _load(tmp, base, sub=""):
    p = results.path(tmp, base, sub)
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def surrogate(tmp, case):
    """dict: KDF (all rows), p2, p3, lo3, hi3 (NaN on rows not used), combined (bool)."""
    d = _load(tmp, "frontier_double_loop_v080", SUB[case])
    if d is None:
        return None
    KDF, b = d["KDF"], list(d["betas"])
    ok = d["valid"].astype(bool) & np.isfinite(d["pooled"]).all(axis=0)
    out = dict(KDF=KDF, combined=False, n_guideway=len(d["factors"]))
    for key, beta in (("p2", 2.0), ("p3", 3.0)):
        out[key] = np.where(ok, d["pooled"][b.index(beta)], np.nan)
    out["lo3"], out["hi3"] = np.full(len(KDF), np.nan), np.full(len(KDF), np.nan)
    m = _load(tmp, "pooled_tail_mis_" + case, "baseline_tailIS")
    if m is not None:
        j = np.array([int(np.argmin(np.abs(KDF - x))) for x in m["KDF"]])
        for key, v in (("p2", m["est"][0]), ("p3", m["est"][1]), ("lo3", m["lo"][1]), ("hi3", m["hi"][1])):
            out[key] = np.full(len(KDF), np.nan)
            out[key][j] = v
        out.update(combined=True, n_guideway=len(m["weights"]))
    return out


def direct(tmp, case):
    """dict: rows, Kp, pf (row, Kp), est, lo, hi (2, row) for beta = 2, 3, nominal, combined (per row)."""
    d = _load(tmp, "frontier_double_loop_direct_v080") if case == "v080" else None
    m = _load(tmp, "frontier_double_loop_direct_mis_" + case)
    if d is None and m is None:
        return None
    s = d if d is not None else m
    out = dict(rows=s["rows"].copy(), Kp=s["Kp"], pf=s["pf"].copy(), est=s["frontier_interp"].copy(), lo=s["ci_lo"].copy(),
               hi=s["ci_hi"].copy(), nominal=s["nominal"].copy(), combined=np.full(len(s["rows"]), d is None))
    if d is not None and m is not None:
        assert np.allclose(m["Kp"], d["Kp"])
        for i, x in enumerate(m["rows"]):
            j = int(np.argmin(np.abs(out["rows"] - x)))
            assert abs(out["rows"][j] - x) < 1.0
            out["pf"][j], out["combined"][j] = m["pf"][i], True
            out["est"][:, j], out["lo"][:, j], out["hi"][:, j] = m["frontier_interp"][:, i], m["ci_lo"][:, i], m["ci_hi"][:, i]
    return out
