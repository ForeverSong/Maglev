"""Effect of support-to-support variability of ks on the stability boundary (finite-element ring, time domain).

Usage (from the code folder):
    python support_variability.py <results dir> [n_processes] [n_sequences] [n_spans_run] [mode]
e.g.  python support_variability.py ../results 8
      python support_variability.py ../results 1 1 400 check      (identical supports against Floquet)

With non-identical supports the coefficients are not periodic and Floquet multipliers do not exist.  Their place is
taken by the largest Lyapunov exponent, the mean growth of ln|x| per support span along a long line: for identical
supports it equals ln(rho), rho being the spectral radius of fe_floquet.py, and the boundary is where it vanishes.

Model: the ring of fe_floquet.py (32 spans, 4 Hermite elements per span, absorbing layer opposite to the vehicle) and the
same linearised vehicle.  After each span the ring is shifted back by one span; the support that leaves behind the
vehicle is replaced, in the absorbing layer, by a new one with its own stiffness.  The stiffness factors are independent
lognormal variables with mean one, so that only the local scatter is examined; the scatter of the line average is the
guideway-level variable ks of the paper.  The modulation of the static gap by the uneven supports is neglected, as is the
one by the periodic supports in fe_floquet.py.

Time integration: implicit midpoint rule (160 steps per span, 320 at V/Vc = 0.3) as in fe_floquet.py.  The beam matrices are constant within
one span, so that one inverse per span is enough and the vehicle enters through a scalar equation for the contact force;
all gain pairs are advanced together with the same supports.
Output: support_variability.npz and .txt in the results dir (nominal parameters: independent of the result set).
"""
import sys, os, time
import numpy as np
from multiprocessing import Pool

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "legacy"))

SPONGE = dict(sponge=40.0, sponge_start=0.5)
COVS = (0.05, 0.10, 0.25)
FACT = np.array([0.80, 0.88, 0.94, 0.97, 1.00, 1.03, 1.06, 1.12])
# speed ratio -> (file with the deterministic boundary, rows in 1e5 V s/m)
CASES = {0.8: ("frontier_vehicle_v080", (2.7, 3.2, 3.8, 4.3, 4.8, 5.3, 5.8)),
         0.3: ("frontier_vehicle_0p30", (1.2, 1.4, 2.0, 2.4)),
         1.25: ("frontier_vehicle_1p25", (1.5, 2.2, 3.0))}
BURN = 150
STEPS = {0.8: 160, 0.3: 320, 1.25: 160}                  # as in validate_fe_floquet.py and check_speeds.py


class Line:
    def __init__(self, speed, Kp, Kd):
        import fe_floquet as ff
        steps = STEPS[speed]
        self.m, _, self.V = ff.make_model(speed_ratio=speed, **SPONGE)
        b, p = self.m.beam, self.m.p
        self.b, self.p, self.steps = b, p, steps
        self.dt = p.L / self.V / steps
        self.sup = 2 * np.arange(b.n_spans) * b.elements_per_span                 # vertical dof of the supports
        self.zs = b.C[self.sup, self.sup] - self._beam_diag(b)                    # damping of the nominal supports
        self.K0, self.C0 = b.K.copy(), b.C.copy()
        self.K0[self.sup, self.sup] -= p.ks
        self.C0[self.sup, self.sup] -= self.zs
        x0 = 0.5 * b.x_nodes[-1]
        sh = [b.contact_shape(x0 + self.V * (j + 0.5) * self.dt, self.V) for j in range(steps)]
        self.N, self.Nd = np.array([s[0] for s in sh]), np.array([s[1] for s in sh])
        self.Kp, self.Kd = np.asarray(Kp, float), np.asarray(Kd, float)

    def _beam_diag(self, b):
        """Diagonal of the damping matrix at the support dofs without the supports (elements only)."""
        import fe_floquet as ff
        from dataclasses import replace
        nb = type(b)(replace(b.p, ks=0.0), n_spans=b.n_spans, elements_per_span=b.elements_per_span, periodic_ring=True)
        C = ff.sponge_damping(nb, SPONGE["sponge"], SPONGE["sponge_start"])
        s = 2 * np.arange(b.n_spans) * b.elements_per_span
        return C[s, s]

    def run(self, factors, seed=0):
        """ln|x| after each span (n_spans_run, n_gains) for the stiffness factors of the supports met along the line."""
        m, p, b, dt = self.m, self.p, self.b, self.dt
        nq, nc, ns = b.ndof, len(self.Kp), b.n_spans
        nrun = len(factors) - ns
        rng = np.random.default_rng(seed)
        q, v = 1e-6 * rng.standard_normal((nq, 1)) * np.ones(nc), np.zeros((nq, nc))
        z, w, I = np.full(nc, 1e-3), np.zeros(nc), np.zeros(nc)
        g_p, g_d = m.f4 * self.Kp, m.f4 * self.Kd + m.f6
        ci = 1.0 / (1.0 + 0.5 * dt * m.f3)
        out, acc = np.empty((nrun, nc)), np.zeros(nc)
        scale_v, scale_I = p.L / self.V, p.gap / p.I0                              # comparable units in the norm
        h = 0.5 * dt
        for n in range(nrun):
            f = factors[n:n + ns]
            K, C = self.K0.copy(), self.C0.copy()
            K[self.sup, self.sup] += p.ks * f
            C[self.sup, self.sup] += self.zs * f
            H = np.linalg.inv(b.M + h * C + h * h * K)
            HM, HK = H @ b.M, h * (H @ K)
            HN = H @ self.N.T                                                      # (nq, steps)
            hnn, hdn = np.einsum("sj,js->s", self.N, HN), np.einsum("sj,js->s", self.Nd, HN)
            for j in range(self.steps):
                nn, nd = self.N[j], self.Nd[j]
                r = HM @ v - HK @ q                                                # velocity at mid-step without contact force
                a_n, a_d, qn, qd = nn @ r, nd @ r, nn @ q, nd @ q
                D0 = z + h * w - qn - h * a_n
                D1 = -h * h * (1.0 / p.M + hnn[j])
                E0 = w - a_n - qd - h * a_d
                E1 = -h * (1.0 / p.M + hnn[j]) - h * h * hdn[j]
                i0 = ci * (I + h * (g_p * D0 + g_d * E0))
                i1 = ci * h * (g_p * D1 + g_d * E1)
                F = (m.f1 * i0 - m.f2 * D0) / (1.0 - m.f1 * i1 + m.f2 * D1)
                vm = r + h * HN[:, j, None] * F
                wm = w - h * F / p.M
                q = q + dt * vm
                v = 2.0 * vm - v
                z = z + dt * wm
                w = 2.0 * wm - w
                I = 2.0 * (i0 + i1 * F) - I
            q = np.roll(q.reshape(b.n_nodes, 2, nc), -b.elements_per_span, axis=0).reshape(nq, nc)
            v = np.roll(v.reshape(b.n_nodes, 2, nc), -b.elements_per_span, axis=0).reshape(nq, nc)
            s = np.sqrt((q[::2] ** 2).sum(0) + scale_v ** 2 * (v[::2] ** 2).sum(0) + z ** 2 + (scale_v * w) ** 2
                        + (scale_I * I) ** 2)
            acc += np.log(s)
            out[n] = acc
            q, v, z, w, I = q / s, v / s, z / s, w / s, I / s
        return out


def exponent(y, burn=BURN):
    """Growth of ln|x| per span: least-squares slope after the transient."""
    n = np.arange(len(y) - burn) - 0.5 * (len(y) - burn - 1)
    return (n[:, None] * y[burn:]).sum(0) / (n ** 2).sum()


def endpoint(y, burn=BURN):
    """The same from windowed end values, unbiased for a random walk (used for the random supports)."""
    k = 50
    return (y[-k:].mean(0) - y[burn:burn + k].mean(0)) / (len(y) - burn - k)


def zero(lam, kp):
    """First gain at which the exponent changes from negative to positive, linear between the gains."""
    for a in range(len(kp) - 1):
        if lam[a] <= 0.0 < lam[a + 1]:
            return kp[a] - lam[a] * (kp[a + 1] - kp[a]) / (lam[a + 1] - lam[a])
    return np.nan


def job(a):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    speed, kd, kp, cov, seq, nrun = a
    Kp, Kd = kp.ravel(), np.repeat(kd, kp.shape[1])
    s = np.sqrt(np.log(1.0 + cov * cov))
    u = np.random.default_rng(4000 + seq).standard_normal(nrun + 32)                # same draws for every scatter
    y = Line(speed, Kp, Kd).run(np.exp(s * u - 0.5 * s * s))
    lam = (exponent(y) if cov == 0.0 else endpoint(y)).reshape(kp.shape)
    return speed, cov, seq, lam


def gains(tmp, speed):
    import results
    f = np.load(results.path(tmp, CASES[speed][0]))
    kd = np.array(CASES[speed][1]) * 1e5
    k = np.array([f["k_det"][int(np.argmin(np.abs(f["KDF"] - x)))] for x in kd])
    return kd, k[:, None] * FACT[None], k


def check(tmp, nrun):
    """Identical supports: the exponent against ln(rho) of the state-transition matrix."""
    import fe_floquet as ff
    for speed in CASES:
        kd, kp, k = gains(tmp, speed)
        t0 = time.time()
        lam = job((speed, kd, kp, 0.0, 0, nrun))[3]
        t1 = time.time() - t0
        m, S, _ = ff.make_model(speed_ratio=speed, **SPONGE)
        for j in (0, len(kd) - 1):
            for i in (3, 5):
                rho = ff.spectral_radius(m, S, kp[j, i], kd[j], STEPS[speed])
                print("V/Vc=%.2f Kd=%.2e Kp=%.2f k_det: exponent %+.5f, ln(rho) %+.5f" % (speed, kd[j], FACT[i], lam[j, i], np.log(rho)), flush=True)
        print("   boundary / k_det:", np.round([zero(l, g) / x for l, g, x in zip(lam, kp, k)], 4), "(%.0f s for %d spans)" % (t1, nrun), flush=True)


def main(tmp, nproc=8, nseq=12, nrun=1500):
    jobs = []
    for speed in CASES:
        kd, kp, _ = gains(tmp, speed)
        jobs += [(speed, kd, kp, 0.0, 0, 900)] + [(speed, kd, kp, c, s, nrun) for c in COVS for s in range(nseq)]
    t0, lam = time.time(), {}
    with Pool(nproc) as pool:
        for i, (speed, cov, seq, l) in enumerate(pool.imap_unordered(job, jobs)):
            lam[speed, cov, seq] = l
            print("%3d/%d  V/Vc=%.2f CoV=%.2f sequence %d  (%.0f s)" % (i + 1, len(jobs), speed, cov, seq, time.time() - t0), flush=True)
    lines = ["boundary with independent support stiffnesses (mean kept) relative to identical supports, %d sequences of %d spans"
             % (nseq, nrun)]
    save = dict(covs=COVS, fact=FACT, nrun=nrun, nseq=nseq)
    for speed in CASES:
        kd, kp, k = gains(tmp, speed)
        base = np.array([zero(l, g) for l, g in zip(lam[speed, 0.0, 0], kp)])
        lines.append("V/Vc=%.2f: FE boundary with identical supports against the classifier: %s %%"
                     % (speed, np.round(100 * (base / k - 1), 2).tolist()))
        shift = np.array([[[zero(l, g) for l, g in zip(lam[speed, c, s], kp)] for s in range(nseq)] for c in COVS]) / base - 1
        pooled = np.array([[zero(l, g) for l, g in zip(np.mean([lam[speed, c, s] for s in range(nseq)], axis=0), kp)] for c in COVS]) / base - 1
        for i, c in enumerate(COVS):
            for j in range(len(kd)):
                x = shift[i, :, j]
                lines.append("V/Vc=%.2f Kd=%.2fe5 CoV %.2f: boundary shift %+.2f %% (mean exponent); single sequences %+.2f to %+.2f %%"
                             % (speed, kd[j] / 1e5, c, 100 * pooled[i, j], 100 * np.nanmin(x), 100 * np.nanmax(x)))
        t = "%.2f" % speed
        save.update({"kd_" + t: kd, "kp_" + t: kp, "kdet_" + t: k, "base_" + t: base, "shift_" + t: shift, "pooled_" + t: pooled,
                     "lam_" + t: np.array([[lam[speed, c, s] for s in range(nseq)] for c in COVS]), "lam0_" + t: lam[speed, 0.0, 0]})
    lines.append("%.0f s with %d processes" % (time.time() - t0, nproc))
    np.savez(os.path.join(tmp, "support_variability.npz"), **save)
    with open(os.path.join(tmp, "support_variability.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a = sys.argv
    nrun = int(a[4]) if len(a) > 4 else 1500
    if len(a) > 5 and a[5] == "check":
        check(a[1], nrun)
    else:
        main(a[1], int(a[2]) if len(a) > 2 else 8, int(a[3]) if len(a) > 3 else 12, nrun)
