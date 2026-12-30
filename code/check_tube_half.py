"""Crossings of the tube at Omega = omega1/2 (three configurations of run_tube.py): there the eigenvalues Kp of the period-doubling boundary are real, and
prob_stability.crossings recognises them by |Im Kp| < 1e-6 |Kp|.  The truncated sum over the supports leaves a small imaginary part.  This script
computes the eigenvalues at this one frequency for all stored samples and marks the vehicles with an eigenvalue that lies at or below the stored
boundary and between the tolerance and 1e-3 (either a missed crossing or a pair of complex eigenvalues close to the real axis); the marked vehicles
are classified again with the symmetric sum over the supports (tube_shell.build, sym) and compared with the stored boundary.

Usage (from the code folder):   python check_tube_half.py <results dir> [n_processes]          about 25 min with 22 processes; writes check_tube_half.txt
                                python check_tube_half.py <results dir> repair 22 [pool|tail] writes the corrected boundaries into the samples of tube_lines.py
"""
import glob
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
TOL, WIDE = 1e-6, 1e-3


def half(a):
    """Marks (vehicle, row), largest |Im/Re| of the recognised crossings, and boundary of the marked vehicles with the symmetric sum."""
    h, fac, U, K, J, sym, c = a
    import actuator as ac
    import reliability as rl
    import tube_lines as tl
    import tube_shell as ts
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell%d" % h
    import run_tube as rt
    rows, anchor, dyn, tau, kind = rt.setting(c, ts.tube(h=1e-3 * h).M)
    p, V = tl.shell(h, fac), rt.SPEED * fac[4]
    if ts.reserve(p) <= 1.0:
        return np.zeros(np.shape(K), bool), 0.0, np.array(K)
    tab = ts.build(p, V, frac=[0.5], N=rt.N_SHELL[c], J=J, sym=sym)
    mark, seen, new = np.zeros(np.shape(K), bool), 0.0, np.array(K)
    for i, (u, k) in enumerate(zip(U, K)):
        pp = rl.vehicle_params(u, p0=p)
        EA3, A1, _, P, R4, S4, T = ac.matrices(pp, V, tab["frac"] * 2.0 * np.pi * V / pp.L, tab["H"], tab["cp"], int(tab["N"]), int(tab["cp_order"]), int(tab["gamma_order"]), tau, kind, dyn)
        X = np.linalg.solve(EA3, np.concatenate([S4, T], axis=2))
        m = P.shape[1]
        B = EA3 @ np.linalg.inv(A1)
        Y = np.linalg.solve(R4, np.concatenate([B @ (P - A1 @ X[:, :, m:]), -B @ (A1 @ X[:, :, :m])], axis=2))[0]
        z = np.linalg.eigvals(Y[None, :, :m] + np.asarray(rows)[:, None, None] * Y[None, :, m:])                       # (row, branch)
        r, low = np.abs(z.imag) / np.maximum(np.abs(z.real), 1.0), (z.real > 0) & (z.real <= 1.001 * np.where(np.isfinite(k), k, np.inf)[:, None])
        mark[i] = ((r >= TOL) & (r < WIDE) & low).any(axis=1)
        seen = max(seen, r[(r < TOL) & low].max(initial=0.0))
    if mark.any():
        tab = ts.build(p, V, frac=tm.fractions(V, p.L, (tm.CONFIGS[1],))[0], N=rt.N_SHELL[c], J=J, sym=True)
        for i in np.where(mark.any(axis=1))[0]:
            new[i] = tm.windows(rl.vehicle_params(U[i], p0=p), tab, rows, anchor, dyn, tau, kind)[1]
    return mark, seen, new


def changed(K, new):
    """Marked results that differ by more than 0.1 % or in the existence of the boundary."""
    a, b = np.where(np.isnan(K), -1.0, np.minimum(K, 1e12)), np.where(np.isnan(new), -1.0, np.minimum(new, 1e12))
    return np.abs(a - b) > 1e-3 * np.abs(b)


def line_jobs(tmp, kind, h):
    import tube_lines as tl
    D, idx = tl.read(tl.folder(tmp, kind, h))
    return [(h, d["factors"], d["U"], d["K"], 30 if kind == "pool" else 50, False, 1) for d in D], idx


def main(tmp, nproc=22, n_current=40):
    import analyse_tube_shell as at
    import tube_lines as tl
    from run_lowgain import low_priority
    L = []
    with Pool(nproc, initializer=low_priority) as pool:
        for h in tl.WALLS:
            A, _, fac, _ = at.load(tmp, h)
            jobs = {n: [(h, f, d["U"], d["hi_%d" % c], 50, False, c) for f, d in zip(fac, A)][:n_current if c == 2 else None]
                    for c, n in enumerate(("double loops, single mass", "double loops, suspension and lag", "double loops, current command"))}
            jobs["single lines"] = [(h, d["factors"], d["U"], d["K"], 50, False, 1) for d in tl.read(tl.folder(tmp, "tail", h))[0]]
            for name, J in jobs.items():
                S = pool.map(half, J, chunksize=1)
                M, X = np.array([s[0].sum(axis=0) for s in S]), [changed(j[3], s[2]) for j, s in zip(J, S)]
                r = np.concatenate([np.abs(s[2][x] / j[3][x] - 1) for j, s, x in zip(J, S, X)])
                L.append("wall %d mm, %s: %d guideway samples, %d evaluations; marked %d in %d samples, per row %s; largest |Im/Re| of the recognised crossings %.1e; changed by more than 0.1 %% with the symmetric sum: %d, per row %s, change %s"
                         % (h, name, len(J), sum(len(j[2]) for j in J) * M.shape[1], M.sum(), M.any(axis=1).sum(), " ".join("%d" % x for x in M.sum(axis=0)), max(s[1] for s in S),
                            sum(x.sum() for x in X), " ".join("%d" % x for x in sum(x.sum(axis=0) for x in X)), " ".join("%.3f" % x for x in np.sort(r)[-8:]) or "-"))
                print(L[-1], flush=True)
    open(os.path.join(tmp, "check_tube_half.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def repair(tmp, nproc=22, kind="pool"):
    import tube_lines as tl
    from run_lowgain import low_priority
    with Pool(nproc, initializer=low_priority) as pool:
        for h in tl.WALLS:
            d = tl.folder(tmp, kind, h)
            J, idx = line_jobs(tmp, kind, h)
            n = v = 0
            for i, j, s in zip(idx, J, pool.imap(half, J, chunksize=1)):
                x = changed(j[3], s[2])
                if x.any():
                    n, v, f = n + 1, v + x.sum(axis=0), os.path.join(d, "g_%04d.npz" % i)
                    with np.load(f) as z:
                        out = {k: z[k] for k in z.files}
                    np.savez(f[:-4] + ".part.npz", **dict(out, K=s[2]))
                    os.replace(f[:-4] + ".part.npz", f)
            print("wall %d mm: boundary corrected in %d of %d samples (%s), per row %s of %d vehicles" % (h, n, len(J), kind, v, sum(len(j[2]) for j in J)), flush=True)


if __name__ == "__main__":
    if sys.argv[2:3] == ["repair"]:
        repair(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 22, *sys.argv[4:5])
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 22)
