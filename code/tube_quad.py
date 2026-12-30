"""Adaptive quadrature for the compliances of the steel tube with the small, frequency-independent damping of bare steel (Section 6.1, Supplement S11).

The integrand of tube_shell.Table.gamma has narrow peaks where a wave of the wall travels with the vehicle; with the loss factor 0.002 of steel a uniform
grid has to resolve them everywhere.  Here the frequency axis is divided into panels with 15 Gauss-Kronrod nodes, and a panel is halved until the embedded
rule of 7 nodes agrees.  The result replaces tube_shell.build in the runs with the loss factor.

Usage (check against the stored boundaries of tube_loss.py, from the code folder):   python tube_quad.py <results dir> [n_processes]       -> check_tube_quad.txt
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))
import tube_shell as ts  # noqa: E402

_x = np.array([0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
               0.586087235467691130294144691693013, 0.405845151377397166906606412076961, 0.207784955007898467600689403773245, 0.0])
_k = np.array([0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
               0.169004726639267902826583426598550, 0.190350578064785409913256402421014, 0.204432940075298892414161999234649, 0.209482141084727828012999174891714])
_g = np.array([0.0, 0.129484966168869693270611432679082, 0.0, 0.279705391489276667901467771423780, 0.0, 0.381830050505118944950369775488975, 0.0, 0.417959183673469387755102040816327])
XK, WK, WG = np.concatenate([-_x, _x[-2::-1]]), np.concatenate([_k, _k[-2::-1]]), np.concatenate([_g, _g[-2::-1]])
TOL = 2.0e-4                                                            # difference of the two rules on a panel over the largest compliance
BLOCK = 14                                                              # panels evaluated together


class Quad:
    def __init__(self, p, V, J=30, kmax=14.0, tol=TOL):
        self.p, self.V, self.J, self.tol = p, V, J, tol
        a, b = (np.array([np.sinc(n * x / (2.0 * p.Rt) / np.pi) for n in range(p.Nc + 1)]) for x in (p.bm, p.bs))
        self.fa, self.fb, self.fc = a ** 2, a * b * (-1.0) ** np.arange(p.Nc + 1), b ** 2
        w1, wmax = 2.0 * np.pi * V / p.L, kmax * V
        low = np.array([0.0, 1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0, 30.0])
        e = np.concatenate([low, np.linspace(low[-1], wmax, int(np.ceil((wmax - low[-1]) / (w1 / 6.0))) + 1)[1:]])
        e = np.concatenate([-e[::-1], e[1:]])                           # 0 is an edge: the loss factor changes its sign there
        self.edges = np.column_stack([e[:-1], e[1:]])
        self.nodes = 0

    def panels(self, E, Omega, kmax, G, half):
        """Integrals over the panels E of the products of columns and of the diagonal part, and the differences of the two rules."""
        p, J, K, near = self.p, self.J + int(half), 2.0 * np.pi / self.p.L, kmax + G
        j = np.arange(-J, self.J + 1)[:, None]
        h = 0.5 * (E[:, 1] - E[:, 0])
        w = (0.5 * (E[:, 1] + E[:, 0])[:, None] + h[:, None] * XK).ravel()
        kap = (w - Omega)[None, :] / self.V - K * j
        x = (kap * p.Rt) ** 2
        acc = np.zeros((3, 2) + x.shape)
        ar, ai, br, bi, q2, t1 = (np.empty(x.shape) for _ in range(6))

        def horner(co, out, part):                                      # x is real: real and imaginary part one after the other
            np.multiply(getattr(co[-1], part), x, out=out)
            for v in co[-2:0:-1]:
                out += getattr(v, part)
                out *= x
            out += getattr(co[0], part)

        for n in range(p.Nc + 1):
            d, u = ts.rational(p, n, w)
            horner(d, ar, "real")
            horner(d, ai, "imag")
            horner(u, br, "real")
            horner(u, bi, "imag")
            np.multiply(br, br, out=q2)
            q2 += np.multiply(bi, bi, out=t1)
            np.multiply(ar, br, out=t1)
            t1 += ai * bi
            t1 /= q2                                                    # real part of the quotient
            ai *= br
            ar *= bi
            ai -= ar
            ai /= q2
            for i, v in enumerate((self.fa[n], self.fb[n], self.fc[n])):
                acc[i, 0] += np.multiply(t1, v, out=br)
                acc[i, 1] += np.multiply(ai, v, out=br)
        A, B, C = acc[:, 0] + 1j * acc[:, 1]
        f, g = np.sinc(kap * (p.lm / (2.0 * np.pi))), np.sinc(kap * (p.ls / (2.0 * np.pi)))
        c = 1.0 / p.L / (1.0 / (p.ks * (1.0 + 1j * w * p.zeta)) + (C * g * g).sum(axis=0) / p.L)
        B = (B * f * g)[J - near:J + near + 1]
        m = slice(near - kmax, near + kmax + 1)
        D = (A * f * f)[J - kmax:J + kmax + 1] - c * B[m] ** 2
        P, q = len(E), np.repeat(h, 15) / (2.0 * np.pi * self.V)
        t = lambda y: y.reshape(len(y), P, 15).transpose(1, 0, 2)
        Bn, Bm, Dt = t(B).transpose(0, 2, 1), t(B[m] * (q * c)), t(D * q)
        self.nodes += len(w)
        return (Bm * WK) @ Bn, Dt @ WK, np.maximum(np.abs((Bm * (WK - WG)) @ Bn).max(axis=(1, 2)), np.abs(Dt @ (WK - WG)).max(axis=1))

    def gamma(self, Omega, kmax, G, half=False):
        near = kmax + G
        full, dia, scale = np.zeros((2 * kmax + 1, 2 * near + 1), dtype=complex), np.zeros(2 * kmax + 1, dtype=complex), None
        E = self.edges
        for level in range(24):
            keep = []
            r = [self.panels(E[i:i + BLOCK], Omega, kmax, G, half) for i in range(0, len(E), BLOCK)]
            F, D, e = (np.concatenate([x[i] for x in r]) for i in range(3))
            if scale is None:
                scale = np.abs(D.sum(axis=0)).max()
            ok = e < self.tol * scale if level < 23 else np.ones(len(e), dtype=bool)
            full += F[ok].sum(axis=0)
            dia += D[ok].sum(axis=0)
            keep = E[~ok]
            if not len(keep):
                break
            mid = keep.mean(axis=1)
            E = np.vstack([np.column_stack([keep[:, 0], mid]), np.column_stack([mid, keep[:, 1]])])
        out = np.empty((2 * kmax + 1, 2 * G + 1), dtype=complex)
        for i, k in enumerate(range(-kmax, kmax + 1)):
            out[i] = -full[i, near + k - G:near + k + G + 1]
            out[i, G] = dia[i]
        return out


def build(p, V, frac, N=6, cp_order=9, gamma_order=16, J=30, tol=TOL):
    """Table as tube_shell.build with sym=True."""
    G, om1 = max(gamma_order, cp_order + N + 2), 2.0 * np.pi * V / p.L
    t = Quad(p, V, J=max(J, N + G + 3), tol=tol)
    H = np.array([t.gamma(f * om1, N, G, half=f == 0.5) for f in frac])
    return dict(H=H, cp=t.gamma(0.0, 0, cp_order)[0], frac=np.asarray(frac), V=float(V), N=N, gamma_order=G, cp_order=cp_order, EI=p.EI, rhoA=p.rhoA, ks=p.ks, L=p.L, zeta=p.zeta,
                nodes=t.nodes / (len(frac) + 1))


def _check(a):
    path, tol = a
    from dataclasses import replace
    import conditional_tail as ct
    import reliability as rl
    import tube_lines as tl
    import two_mass as tm
    os.environ["RESS_TUBE"] = "shell22"
    import run_tube as rt
    with np.load(path) as z:
        fac, U, K = z["factors"], z["U"][:24], z["K"][:24]
    p = tl.shell(22, fac)
    p = replace(p, eta=0.002 * p.zeta / ts.ZETA)
    V = rt.SPEED * fac[4]
    t0 = time.time()
    tab = build(p, V, tm.fractions(V, p.L, (tm.CONFIGS[1],))[0], tol=tol)
    t = time.time() - t0
    rows, anchor, dyn, tau, _ = rt.setting(tl.CF, ts.tube(h=0.022).M)
    k = np.array([ct.evaluate(rl.vehicle_params(u, p0=p), tab, rows, anchor, full=True, tau=tau, dyn=dyn)[1] for u in U])
    return t, tab["nodes"], np.nanmax(np.abs(k / K - 1)), np.nanmedian(np.abs(k / K - 1)), int((np.isnan(k) != np.isnan(K)).sum())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    from multiprocessing import Pool
    import tube_lines as tl_
    from run_lowgain import low_priority
    d_ = tl_.folder(sys.argv[1], "loss", 22)
    J_ = [(os.path.join(d_, "g_%04d.npz" % i), tol) for tol in (4e-3, 2e-4) for i in (3, 57, 211, 340)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8, initializer=low_priority) as pool_:
        L_ = ["adaptive quadrature against the stored boundaries of tube_loss.py (24 vehicles, 10 rows)"]
        for (p_, tol_), r_ in zip(J_, pool_.imap(_check, J_, chunksize=1)):
            L_.append("   tolerance %.0e, %s: table %.0f s, %.0f nodes per frequency; largest and median change of Kp* %.1e, %.1e; differing in having a stable gain: %d" % (tol_, os.path.basename(p_), *r_))
            print(L_[-1], flush=True)
    with open(os.path.join(sys.argv[1], "check_tube_quad.txt"), "w", encoding="utf-8") as fh_:
        fh_.write("\n".join(L_) + "\n")
