"""Nominal steel tube with the loss factor (wall of 22 mm, vehicle with suspension and amplifier lag; Section 6.1, Supplement S11).

(1) Nominal boundary and dominant frequency at 200-1000 km/h (KMH of analyse_tube_shell.py).
(2) At 1000 km/h: share of the boundary that is left with the real part of the direct compliance only (the tube yields but takes no energy) and with a rigid
    guideway, as in check_radiation_tube.py; boundary on a fine grid of Kd.
Tables by the adaptive quadrature of tube_quad.py.  Writes <results>/tube_steel_nominal.npz and .txt.

Usage (from the code folder):  python check_tube_steel_nominal.py <results dir> [n_processes]        about 20 min with 3 processes
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "legacy")]
os.environ["RESS_TUBE"] = "shell22"
KMH = (1000, 900, 800, 700, 600, 500, 400, 300, 200)
PARTS = 3
FINE = np.geomspace(0.28, 3.1, 73) * 1e4                                # V s/m


def fractions(kmh):
    import two_mass as tm
    return tm.fractions(kmh / 3.6, 16.0, (tm.CONFIGS[1],))[0]


def part(a):
    import tube_quad as tq
    import tube_steel as st
    kmh, i = a
    V = kmh / 3.6
    N = 6 if kmh == 1000 else int(np.ceil(700.0 / (2 * np.pi * V / 16.0)))
    return tq.build(st.steel(), V, fractions(kmh)[i::PARTS], N=N, tol=1e-3 if kmh < 1000 else 2e-4)


def main(tmp, nproc=3):
    from multiprocessing import Pool
    from run_lowgain import low_priority
    import analyse_tube as at
    import run_tube as rt
    import tube_steel as st
    import two_mass as tm
    L, save, p = [], {}, st.steel()
    s = rt.setting(1, p.M)
    f = lambda x, q="%6.3g": " ".join(q % y for y in x)
    L.append("Kd (1e4 V s/m)                 " + f(s[0] / 1e4))
    with Pool(nproc, initializer=low_priority) as pool:
        it = pool.imap(part, [(v, i) for v in KMH for i in range(PARTS)], chunksize=1)
        for v in KMH:
            r, fr = [next(it) for _ in range(PARTS)], fractions(v)
            H = np.empty((len(fr),) + r[0]["H"].shape[1:], dtype=complex)
            for j in range(PARTS):
                H[j::PARTS] = r[j]["H"]
            tab = dict(r[0], H=H, frac=fr)
            lo, hi, om, _ = tm.windows(p, tab, *s)
            w = np.array([at.dominant(p, tab, kd, k, x, *s[2:]) if np.isfinite(k) else np.nan for kd, k, x in zip(s[0], hi, om)])
            save["nom_%d" % v], save["freq_%d" % v] = hi, w
            L += ["%4d km/h: boundary (1e5 V/m)   %s" % (v, f(hi / 1e5)), "           frequency (rad/s)    %s" % f(w)]
            if v == 1000:
                g0 = int(tab["gamma_order"])
                for name in ("real", "rigid"):
                    G = np.zeros_like(H)
                    if name == "real":
                        G[:, :, g0] = H[:, :, g0].real
                    x = tm.windows(p, dict(tab, H=G), *s)[1] / hi
                    L.append("           %-5s over full      %s" % (name, f(x, "%6.3f")))
                    save[name] = x
                save["fine"], save["nom_fine"] = FINE, tm.windows(p, tab, FINE, *s[1:])[1]
            else:
                q = np.array([save["nom_%d" % u] for u in KMH if u >= v]) / save["nom_1000"]
                L.append("           smallest boundary so far, share of that at 1000 km/h  %s" % f(q.min(axis=0), "%6.3f"))
            print("\n".join(L[-3:]), flush=True)
            np.savez(os.path.join(tmp, "tube_steel_nominal.npz"), rows=s[0], **save)
            with open(os.path.join(tmp, "tube_steel_nominal.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
