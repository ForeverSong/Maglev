"""Tabulate the beam compliances gamma_l(Omega + k*omega1) for one guideway and one speed.

Usage:  python build_gamma_table.py <out.npz> <V/Vc> [n_interior]

The table depends only on the guideway parameters (EI, rhoA, ks, L, zeta) and
on the absolute speed V, so it is built once (about 1 min with the default
settings) and reused for every sample of the vehicle / electrical parameters
(M, C, R, gap).

Backend: the vectorised frequency-grid quadrature of KarelHillSolver
(gamma_backend="grid").  At V/Vc = 0.8 this backend reproduces Karel's
Fig. 2(b) and two independent FE computations; the solver's default
"adaptive" backend (karel_beam.gamma_coeff) does not (see README.md).
"""
import sys, os, time
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

CP_ORDER, GAMMA_ORDER, N_HARM, NFREQ = 9, 16, 5, 24001


def build(p, V, n_interior=120, nfreq=NFREQ, cp_order=CP_ORDER, gamma_order=GAMMA_ORDER, N=N_HARM):
    """Return the table as a dict for guideway parameters ``p`` and absolute speed ``V`` (m/s)."""
    from karel_hill import KarelHillSolver
    import prob_stability as ps
    sol = KarelHillSolver(p, N=N, cp_order=cp_order, gamma_order=gamma_order, nfreq=nfreq, gamma_backend="grid")
    frac = ps.omega_fractions(n_interior)
    om1 = 2.0 * np.pi * V / p.L
    H, cp = ps.gamma_table(sol, V, frac * om1)
    return dict(H=H, cp=cp, frac=frac, V=float(V), speed_ratio=float(V / p.Vc), N=sol.N,
                gamma_order=sol.gamma_order, cp_order=sol.cp_order, nfreq=sol.nfreq,
                EI=p.EI, rhoA=p.rhoA, ks=p.ks, L=p.L, zeta=p.zeta, Vc=p.Vc)


def build_adaptive(p, V, tol=0.03, base=60, levels=4, nfreq=12001, cp_order=CP_ORDER, gamma_order=GAMMA_ORDER, N=N_HARM):
    """As build(), but with samples of Omega added where the compliances change quickly (used by check_pooled_direct.py).

    Starts from ``base`` equal intervals on (0, omega1/2] and halves, at most ``levels`` times, every interval over which
    (Omega + k omega1)^2 gamma_l changes by more than ``tol`` times its largest absolute value.  Soft supports with little
    damping have resonances that are narrower than the interval of the uniform grid."""
    from karel_hill import KarelHillSolver
    sol = KarelHillSolver(p, N=N, cp_order=cp_order, gamma_order=gamma_order, nfreq=nfreq, gamma_backend="grid")
    om1, step = 2.0 * np.pi * V / p.L, 2 ** levels
    n = 2 * base * step                                                            # Omega = i / n * omega1, i <= n / 2
    inds, linds = np.arange(-N, N + 1), np.arange(-gamma_order, gamma_order + 1)

    def column(fr):
        return np.array([sol._gamma_array(float((fr + k) * om1), float(V), linds) for k in inds])

    eps = 1.0e-3
    H0 = [column(eps), column(2 * eps)]
    H = {i: column(i / n) for i in range(step, n // 2 + 1, step) if i / n > 3 * eps}
    G = {i: ((i / n + inds) ** 2)[:, None] * h for i, h in H.items()}
    keys = sorted(H)
    front = list(zip(keys[:-1], keys[1:]))
    for _ in range(levels):
        top, new = max(np.abs(g).max() for g in G.values()), []
        for a, b in front:
            if np.abs(G[b] - G[a]).max() > tol * top:
                m = (a + b) // 2
                H[m] = column(m / n)
                G[m] = ((m / n + inds) ** 2)[:, None] * H[m]
                new += [(a, m), (m, b)]
        front = new
    keys = sorted(H)
    cp = sol._gamma_array(0.0, float(V), np.arange(-cp_order, cp_order + 1))
    return dict(H=np.array(H0 + [H[i] for i in keys]), cp=cp, frac=np.array([eps, 2 * eps] + [i / n for i in keys]), V=float(V),
                speed_ratio=float(V / p.Vc), N=N, gamma_order=gamma_order, cp_order=cp_order, nfreq=nfreq,
                EI=p.EI, rhoA=p.rhoA, ks=p.ks, L=p.L, zeta=p.zeta, Vc=p.Vc)


def main(out, speed_ratio, n_interior=120, params=None):
    from karel_hill import KarelParameters
    p = params or KarelParameters()
    t0 = time.time()
    tab = build(p, speed_ratio * p.Vc, n_interior)
    np.savez(out, **tab)
    print("gamma table %s: %d Omega x %d harmonics x %d orders in %.0f s (grid backend, nfreq=%d)"
          % (os.path.basename(out), tab["H"].shape[0], tab["H"].shape[1], tab["H"].shape[2], time.time() - t0, tab["nfreq"]))
    return out


if __name__ == "__main__":
    a = sys.argv
    main(a[1], float(a[2]), int(a[3]) if len(a) > 3 else 120)
