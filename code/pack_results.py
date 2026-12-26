"""Pack the per-guideway result files of one tag into single files, for copying and plotting.

Usage:  python pack_results.py <results dir> <tag>
Writes  <results>/double_loop_pack_<tag>.npz        from <results>/double_loop_<tag>/g_*.npz
        (KDF, factors, coef, err, switch, frontier, K_fit, F_fit, U_fit, m_half_width)
and, if the folder exists, <results>/double_loop_direct_all_<tag>.npz from <results>/double_loop_direct_<tag>/g_*.npz
        (rows, Kp, factors, n_vehicle, n_fail, n_2t, kstar, U, m_half_width).
Needs numpy only.
"""
import sys, os, glob
import numpy as np


def _load(folder):
    files = sorted(glob.glob(os.path.join(folder, "g_*.npz")))
    if not files:
        return None
    D = [np.load(f) for f in files]
    mhw = np.array([float(d["m_half_width"]) if "m_half_width" in d.files else 0.135 for d in D])
    if np.ptp(mhw) > 1e-9:
        raise SystemExit("%s mixes vehicle mass models" % folder)
    return D, mhw[0]


def main(tmp, tag):
    out = _load(os.path.join(tmp, "double_loop_" + tag))
    if out is None:
        raise SystemExit("no results in %s" % os.path.join(tmp, "double_loop_" + tag))
    D, mhw = out
    path = os.path.join(tmp, "double_loop_pack_%s.npz" % tag)
    np.savez_compressed(path, KDF=D[0]["KDF"], g=np.array([int(d["g"]) for d in D]),
                        factors=np.stack([d["factors"] for d in D]), coef=np.stack([d["coef"] for d in D]),
                        err=np.stack([d["err"] for d in D]), switch=np.stack([d["switch"] for d in D]),
                        frontier=np.stack([d["frontier"] for d in D]),
                        K_fit=np.stack([d["K_fit"] for d in D]).astype(np.float32),
                        F_fit=np.stack([d["F_fit"] for d in D]).astype(np.float32),
                        U_fit=np.stack([d["U_fit"] for d in D]).astype(np.float32), m_half_width=mhw)
    print("%s: %d guideway samples, M half width %.5f" % (path, len(D), mhw))
    pack_direct(tmp, tag)


def pack_direct(tmp, tag):
    out = _load(os.path.join(tmp, "double_loop_direct_" + tag))
    if out is not None:
        D, mhw = out
        path = os.path.join(tmp, "double_loop_direct_all_%s.npz" % tag)
        np.savez_compressed(path, rows=D[0]["rows"], Kp=D[0]["Kp"], g=np.array([int(d["g"]) for d in D]),
                            factors=np.stack([d["factors"] for d in D]),
                            n_vehicle=np.array([int(d["n_vehicle"]) for d in D]),
                            n_fail=np.stack([d["n_fail"] for d in D]), n_2t=np.stack([d["n_2t"] for d in D]),
                            kstar=np.stack([d["kstar"] for d in D]), U=np.stack([d["U"] for d in D]),
                            m_half_width=mhw)
        print("%s: %d guideway samples, M half width %.5f" % (path, len(D), mhw))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
