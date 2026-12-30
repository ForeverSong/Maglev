"""Steel tube with the loss factor of steel on 41 values of Kd: samples of the two double loops (Section 6.1, Fig. 1, Fig. 5, Supplement S11).

Usage (from the code folder):   python tube_dense.py <results dir> run [n_processes] [n_guideways, for a trial]          about 1.4 h with 20 processes
                                python tube_dense.py <results dir> check [trial]     (seconds; the ten rows against tube_loss.py -> check_tube_dense.txt)
A run can be interrupted and resumed.

The ten rows of run_tube.py are kept, and every interval between them is divided into equal steps of ln Kd, so that the 41 rows are 5-7 % apart.
Guideway samples, vehicles and weights are those of tube_loss.py; the compliances come from the adaptive quadrature (tube_quad.py) as in tube_steel.py.
The ten rows are computed again: they check the new samples against the stored ones.  The compliance table of every guideway sample is stored as well.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from multiprocessing import Pool  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import tube_lines as tl  # noqa: E402
import tube_steel as st  # noqa: E402

H, N_V, N_NOM, CHUNK = st.H, 512, 8192, 512                             # vehicles per guideway sample, on the nominal guideway, and per file of it
TEN = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.4, 2.0, 3.0]) * 1e4
STEPS = (5, 4, 3, 3, 2, 4, 6, 6, 7)                                     # steps between two of the ten rows


def rows41():
    """The 41 rows and the places of the ten rows among them."""
    r = [TEN[i] * (TEN[i + 1] / TEN[i]) ** (np.arange(n) / n) for i, n in enumerate(STEPS)] + [TEN[-1:]]
    return np.concatenate(r), np.concatenate([[0], np.cumsum(STEPS)])


def folder(tmp, trial=False):
    return tl.folder(tmp, "dense", H) + ("_trial" if trial else "")


def one(a):
    """Boundaries of the vehicles U on one guideway for the 41 rows; the table of the guideway is stored in tab_*.npz and used again."""
    path, fac, U, tpath = a
    if os.path.exists(path):
        return 0.0
    import conditional_tail as ct
    import reliability as rl
    import tube_quad as tq
    import tube_shell as ts
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell%d" % H
    import run_tube as rt
    t0 = time.time()
    p = st.steel(fac)
    ten, anchor, dyn, tau, _ = rt.setting(tl.CF, ts.tube(h=1e-3 * H).M)
    rows, at = rows41()
    assert np.allclose(rows[at], ten)
    K, N0 = np.full((len(U), len(rows)), np.nan), np.ones((len(U), len(rows)))
    ok = ts.reserve(p) > 1.0
    if ok:
        V = rt.SPEED * fac[4]
        if os.path.exists(tpath):
            with np.load(tpath) as z:
                tab = {k: z[k] for k in z.files}
        else:
            tab = tq.build(p, V, tm.fractions(V, p.L, (tm.CONFIGS[1],))[0], N=rt.N_SHELL[tl.CF], tol=st.TOL_Q)
            save(tpath, **tab)
    t1 = time.time()
    for i, u in enumerate(U if ok else []):
        try:
            _, K[i], _, N0[i] = ct.evaluate(rl.vehicle_params(u, p0=p), tab, rows, anchor, full=True, tau=tau, dyn=dyn)
        except FloatingPointError:                                      # steady air gap not positive
            pass
    save(path, factors=fac, U=U, K=K, bad=int((N0 != 1).sum()), bad_rows=(N0 != 1).sum(axis=0), rows=rows, seconds=(t1 - t0, time.time() - t1))
    return time.time() - t0


def save(path, **x):
    part = "%s.%d.part.npz" % (path[:-4], os.getpid())
    with open(part, "wb") as fh:                                        # on the disk before it gets its name
        np.savez(fh, **x)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)


def run(tmp, nproc=20, n=0):
    import analyse_tube_shell as at
    import conditional_tail as ct
    import results
    from run_lowgain import low_priority
    results.check_model()
    d = folder(tmp, bool(n))
    os.makedirs(d, exist_ok=True)
    fac, Un = at.load(tmp, H)[2], ct.points(tl.N_NOM, 720)[:N_NOM]
    J = np.arange(len(fac)) if not n else np.linspace(0, len(fac) - 1, n).astype(int)
    jobs = [(os.path.join(d, "g_%04d.npz" % i), fac[i], ct.points(tl.N_T, 60000 + i)[:64 if n else N_V], os.path.join(d, "tab_%04d.npz" % i)) for i in J]
    nom = [(os.path.join(d, "nominal_%03d.npz" % i), np.ones(5), Un[i * CHUNK:(i + 1) * CHUNK], os.path.join(d, "tab_nominal.npz")) for i in range(1 if n else N_NOM // CHUNK)]
    jobs = nom[:1] + jobs + nom[1:]                                     # the table of the nominal guideway exists when the other parts start
    jobs = [a for a in jobs if not os.path.exists(a[0])]
    t0, work = time.time(), 0.0
    with Pool(nproc, initializer=low_priority) as pool:
        for k, s in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            work += s
            if (k + 1) % 20 == 0 or k + 1 == len(jobs):
                print("41 rows: %d of %d, %.0f s elapsed, %.0f core-s" % (k + 1, len(jobs), time.time() - t0, work), flush=True)


def check(tmp, trial=False):
    """The ten rows of the new samples against the stored samples of tube_loss.py."""
    import glob
    d, old = folder(tmp, trial), tl.folder(tmp, "loss", H)
    at, L, E, T, worst = rows41()[1], [], [], [], []
    miss = other = 0
    for f in sorted(glob.glob(os.path.join(d, "g_*.npz"))):
        if ".part" in f:
            continue
        with np.load(f) as a, np.load(os.path.join(old, os.path.basename(f))) as b:
            m = len(a["U"])
            assert np.allclose(a["U"], b["U"][:m]) and np.allclose(a["factors"], b["factors"])
            x, y = a["K"][:, at], b["K"][:m]
            miss += int((np.isnan(x) != np.isnan(y)).sum())
            other += int(a["bad"])
            e = np.abs(x / y - 1)
            E.append(e[np.isfinite(e)])
            T.append(a["seconds"])
            worst.append((np.nanmax(e) if np.isfinite(e).any() else 0.0, os.path.basename(f)))
    e, T = np.concatenate(E), np.array(T)
    L.append("41 rows, ten of them against tube_loss.py: %d guideway samples, %d boundaries; relative difference: median %.1e, 99 %% %.1e, 99.9 %% %.1e, largest %.1e (%s); above 1 %%: %.2g of the boundaries"
             % (len(T), len(e), np.median(e), *np.quantile(e, [0.99, 0.999]), *max(worst), (e > 0.01).mean()))
    L.append("   differing in having a stable gain: %d; row reference other than 1 (41 rows): %d; seconds per guideway: table %.0f, vehicles %.0f (medians)" % (miss, other, *np.median(T, axis=0)))
    print("\n".join(L))
    if not trial:
        with open(os.path.join(tmp, "check_tube_dense.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    s = sys.argv
    if len(s) < 3:
        raise SystemExit(__doc__)
    if s[2] == "check":
        check(s[1], len(s) > 3)
    else:
        run(s[1], int(s[3]) if len(s) > 3 else 20, int(s[4]) if len(s) > 4 else 0)
