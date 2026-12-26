"""Rendered scene of Fig. 1(a): a pod levitated below the track of a tube that rests on springs and columns.

A small ray marcher in NumPy (signed distance functions), so that the scene is reproducible and free of third-party art.
Schematic: proportions are chosen for legibility and are not those of Table 1.

Usage:  python render_scene.py [results dir] [width in px] [processes]
Output: <results>/fig1_scene.npz with rgb (uint8) and the camera, from which make_fig_model.py projects the label anchors.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ASPECT = 4.79 / 1.62                                # width / height of the panel
L, RT, ZC = 6.0, 1.0, 3.05                          # support spacing, tube radius, height of the tube axis
XP = -0.25                                          # centre of the pod
POD = (2.45, 0.54, 0.47)                            # half axes of the pod
ZR = ZC + 0.64                                      # lower face of the track
GAP = 0.085
MAG = np.array([-1.17, -0.39, 0.39, 1.17])          # positions of the magnets
# materials: linear base colour, specular strength, gloss
MAT = {0: ((0.93, 0.94, 0.96), 0.0, 10), 1: ((0.018, 0.115, 0.36), 0.9, 90), 2: ((0.20, 0.225, 0.27), 0.7, 60),
       3: ((0.72, 0.20, 0.018), 0.6, 50), 4: ((0.72, 0.68, 0.63), 0.08, 12), 5: ((0.86, 0.90, 0.95), 0.9, 120),
       6: ((0.02, 0.05, 0.11), 1.0, 160), 7: ((0.66, 0.18, 0.016), 0.5, 40)}
SUN = np.array([0.35, -0.62, 0.95]) / np.linalg.norm([0.35, -0.62, 0.95])


class Camera:
    def __init__(self, yaw=36.0, pitch=2.8, dist=14.5, target=(0.55, 0.0, 2.42), hfov=52.0):
        a, b = np.radians(yaw), np.radians(pitch)
        self.t = np.array(target, float)
        self.o = self.t + dist * np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
        self.f = (self.t - self.o) / np.linalg.norm(self.t - self.o)
        self.r = np.cross(self.f, [0, 0, 1.0])
        self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.r, self.f)
        self.s = np.tan(np.radians(hfov) / 2)

    def rays(self, px, py):
        """Directions for image coordinates px in (-1, 1), py in (-1/ASPECT, 1/ASPECT)."""
        d = self.f[None] + self.s * (px[:, None] * self.r[None] + py[:, None] * self.u[None])
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def project(self, p):
        """Image coordinates (0..1 from the left, 0..1 from the bottom) of a point of the scene."""
        q = np.asarray(p, float) - self.o
        z = q @ self.f
        return 0.5 + 0.5 * (q @ self.r) / z / self.s, 0.5 + 0.5 * (q @ self.u) / z / self.s * ASPECT


def box(x, y, z, hx, hy, hz, r=0.0):
    qx, qy, qz = np.abs(x) - hx + r, np.abs(y) - hy + r, np.abs(z) - hz + r
    out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
    return out + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0) - r


def parts(p):
    """Distances to the parts, one row per material key in ORDER."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    xf = x - 0.5 * L - L * np.round(x / L - 0.5)                                         # supports at (n + 1/2) L
    zt = z - ZC
    rho = np.sqrt(y * y + zt * zt)
    ground = z
    # pod: superellipsoid with a slender nose
    s = np.abs(x - XP) / POD[0]
    zp = zt + 0.10
    k = np.sqrt(s ** 3.0 + (y / POD[1]) ** 2 + (zp / POD[2]) ** 2)
    pod = (k - 1.0) * POD[2] * 0.75
    # magnets on the roof of the pod, and their pedestals
    xm = x - XP - np.clip(np.round((x - XP - 0.39) / 0.78) * 0.78 + 0.39, MAG[0], MAG[-1])
    zm = ZR - GAP - 0.075
    magnet = box(xm, y, z - zm, 0.27, 0.27, 0.075, 0.02)
    pedestal = box(xm, y, z - (zm - 0.14), 0.13, 0.13, 0.10, 0.02)
    # track: rail and web
    rail = np.minimum(box(x * 0, y, z - (ZR + 0.05), 1.0, 0.33, 0.05, 0.01), box(x * 0, y, z - (ZR + 0.22), 1.0, 0.045, 0.15))
    # collar of the tube at each support
    d = np.stack([np.abs(xf) - 0.13, np.abs(rho - RT - 0.035) - 0.05])
    collar = np.sqrt((np.maximum(d, 0) ** 2).sum(axis=0)) + np.minimum(d.max(axis=0), 0)
    saddle = np.maximum(box(xf, y, z - 1.93, 0.20, 0.42, 0.16, 0.03), RT + 0.02 - rho)
    # support spring: one helix per column
    z0, z1, turns, rs, a = 1.17, 1.80, 3.5, 0.25, 0.052
    pitch = (z1 - z0) / turns
    r2 = np.sqrt(xf * xf + y * y)
    h = z - z0 - pitch * np.arctan2(y, xf) / (2 * np.pi)
    h = h - pitch * np.round(h / pitch)
    spring = np.maximum(np.sqrt((r2 - rs) ** 2 + (0.97 * h) ** 2) - a, np.maximum(z0 - 0.02 - z, z - z1 - 0.02)) * 0.8
    # column with head
    w = 0.17 + 0.05 * np.clip(1.0 - z, 0, 1)
    column = np.minimum(box(xf, y, z - 0.5, w, 0.30 + (w - 0.17), 0.55, 0.05) * 0.95, box(xf, y, z - 1.08, 0.33, 0.44, 0.07, 0.03))
    return np.stack([ground, pod, rail, np.minimum(spring, collar), column, magnet, saddle, pedestal])


KEYS = np.array([0, 1, 2, 3, 4, 5, 7, 2])


def dist(p):
    return parts(p).min(axis=0)


def gapdist(p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    xm = x - XP - np.clip(np.round((x - XP - 0.39) / 0.78) * 0.78 + 0.39, MAG[0], MAG[-1])
    return np.maximum(box(xm, y, z - (ZR - 0.5 * GAP), 0.25, 0.25, 0.3 * GAP), 0)


def march(o, d, tmax=60.0, n=150):
    t = np.full(len(d), 4.0, np.float32)
    glow = np.full(len(d), 9.0, np.float32)
    act = np.arange(len(d))
    hit = np.zeros(len(d), bool)
    for _ in range(n):
        p = o + t[act, None] * d[act]
        h = dist(p)
        glow[act] = np.minimum(glow[act], gapdist(p))
        done = h < 0.0009 * t[act] * 0.35
        hit[act[done]] = True
        t[act] += np.where(done, 0, np.maximum(h, 0.0005) * 0.92)
        act = act[~done & (t[act] < tmax)]
        if len(act) == 0:
            break
    return t, hit, glow


def normal(p, e=0.0012):
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], float)
    n = sum(v[None] * dist(p + e * v)[:, None] for v in k)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def shadow(p, l, k=9.0):
    r, t = np.ones(len(p)), np.full(len(p), 0.03)
    act = np.arange(len(p))
    for _ in range(38):
        h = dist(p[act] + t[act, None] * l)
        r[act] = np.minimum(r[act], np.clip(k * h / t[act], 0, 1))
        t[act] += np.clip(h, 0.03, 0.35)
        act = act[(r[act] > 0.01) & (t[act] < 7.0)]
        if len(act) == 0:
            break
    return r


def sky(d):
    """Studio environment for reflections: bright from above, a soft window at the side."""
    up = np.clip(d[:, 2], -1, 1)
    c = 0.55 + 0.45 * np.clip(up, 0, 1) - 0.30 * np.clip(-up, 0, 1)
    strip = np.exp(-((up - 0.62) / 0.10) ** 2) * 1.3
    return (c + strip)[:, None] * np.array([0.96, 0.98, 1.02])


def shade(o, d, t, hit, glow):
    """Colour in linear light, white background."""
    col = np.ones((len(d), 3))
    p = o + t[:, None] * d
    i = np.where(hit)[0]
    if len(i):
        q, v = p[i], -d[i]
        D = parts(q)
        m = KEYS[D.argmin(axis=0)]
        which = D.argmin(axis=0)
        nn = normal(q)
        base = np.array([MAT[k][0] for k in m])
        spec = np.array([MAT[k][1] for k in m])
        gloss = np.array([MAT[k][2] for k in m], float)
        # livery of the pod: light upper shell, blue belt, dark window band
        pod = which == 1
        zz, sx = q[:, 2] - ZC + 0.10, (q[:, 0] - XP) / POD[0]
        win = pod & (np.abs(zz - 0.13) < 0.058) & (np.abs(sx) < 0.70)
        front = pod & (sx > 0.735) & (sx < 0.93) & (zz > 0.075)
        base[win | front] = MAT[6][0]
        gloss[win | front] = 160
        line = pod & (np.abs(zz + 0.075) < 0.014) & ~win
        base[line] = (0.75, 0.86, 0.97)
        coil = (which == 5) & (np.abs(q[:, 2] - (ZR - GAP - 0.085)) < 0.035)
        base[coil] = (0.78, 0.36, 0.08)
        sh = shadow(q + 0.004 * nn, SUN[None])
        ndl = np.clip(nn @ SUN, 0, 1)
        ao = np.ones(len(i))
        for a, w in ((0.06, 0.45), (0.18, 0.35), (0.42, 0.22)):
            ao -= w * np.clip(1 - dist(q + a * nn) / a, 0, 1)
        ao = np.clip(ao, 0.12, 1)
        hemi = 0.5 + 0.5 * nn[:, 2]
        diff = base * ((1.25 * ndl * sh)[:, None] * np.array([1.0, 0.97, 0.92]) + (0.46 * ao * (0.50 + 0.50 * hemi))[:, None] * np.array([0.93, 0.97, 1.05]))
        hv = SUN[None] + v
        hv /= np.linalg.norm(hv, axis=1, keepdims=True)
        sp = spec * sh * np.clip((nn * hv).sum(axis=1), 0, 1) ** gloss
        r = d[i] - 2 * (d[i] * nn).sum(axis=1)[:, None] * nn
        fres = 0.05 + 0.95 * (1 - np.clip((nn * v).sum(axis=1), 0, 1)) ** 5
        env = sky(r) * (spec * fres * (0.35 + 0.65 * ao))[:, None]
        c = diff + 0.9 * sp[:, None] + env
        # the ground is a white studio floor that only receives the shadows
        g = which == 0
        fl = 0.16 * (1 - sh) + 0.55 * (1 - ao)
        c[g] = 1.0 - np.clip(fl[g], 0, 0.75)[:, None] * np.array([0.92, 0.86, 0.78])
        # fade into the white page with the distance
        far = np.clip((np.linalg.norm(q - o, axis=1) - 17.0) / 17.0, 0, 1) ** 1.1
        col[i] = c * (1 - far[:, None]) + far[:, None]
    # the tube: analytic cylinder about the x axis, back wall and glass front
    oy, oz, dy, dz = o[1], o[2] - ZC, d[:, 1], d[:, 2]
    A = dy ** 2 + dz ** 2
    B = oy * dy + oz * dz
    disc = B ** 2 - A * (oy ** 2 + oz ** 2 - RT ** 2)
    ok = disc > 0
    sq = np.sqrt(np.where(ok, disc, 0))
    t = np.where(hit, t, 1e9)
    for sign, name in ((1, "back"), (-1, "front")):
        tt = (-B + sign * sq) / A
        j = np.where(ok & (tt < t))[0]
        q = o + tt[j, None] * d[j]
        nn = np.stack([np.zeros(len(j)), q[:, 1] / RT, (q[:, 2] - ZC) / RT], axis=1)
        c = np.abs((nn * d[j]).sum(axis=1))
        fog = np.clip(1 - (tt[j] - 17.0) / 17.0, 0, 1)
        if name == "back":
            lit = 0.80 + 0.22 * np.clip(-(nn @ SUN), 0, 1)
            wall = np.array([0.93, 0.845, 0.74])[None] * lit[:, None]
            a = 0.72 * fog
        else:
            hv = SUN[None] - d[j]
            hv /= np.linalg.norm(hv, axis=1, keepdims=True)
            gl = np.clip((nn * hv).sum(axis=1), 0, 1) ** 260
            band = np.exp(-((nn[:, 2] - 0.80) / 0.045) ** 2) * 0.42
            edge = (1 - c) ** 3.2
            wall = np.array([0.985, 0.955, 0.92])[None] * (1 - np.array([0.42, 0.55, 0.68])[None] * edge[:, None])
            a = np.clip(0.05 + 0.80 * edge + band + 0.8 * gl, 0, 0.92) * fog
        col[j] = col[j] * (1 - a[:, None]) + wall * a[:, None]
    # light in the air gap
    e = np.exp(-(glow / 0.030)) * 0.95 + 0.30 * np.exp(-(glow / 0.11))
    e = np.clip(e, 0, 1)[:, None]
    return col * (1 - e) + np.array([0.62, 0.93, 1.0]) * e


def strip(args):
    rows, W, H, ss = args
    cam = Camera()
    acc = np.zeros((len(rows), W, 3))
    for a in range(ss):
        for b in range(ss):
            X, Y = np.meshgrid((np.arange(W) + (a + 0.5) / ss) / W * 2 - 1, (1 - (np.array(rows) + (b + 0.5) / ss) / H * 2) / ASPECT)
            d = cam.rays(X.ravel(), Y.ravel())
            t, hit, glow = march(cam.o, d)
            acc += shade(cam.o, d, t, hit, glow).reshape(len(rows), W, 3)
    return rows[0], acc / ss ** 2


def tone(c):
    """Linear light to sRGB; white stays white."""
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def main(tmp, W=700, nproc=8, ss=1):
    t0 = time.time()
    H = int(round(W / ASPECT))
    jobs = [(list(range(a, min(a + 12, H))), W, H, ss) for a in range(0, H, 12)]
    img = np.zeros((H, W, 3))
    with ProcessPoolExecutor(nproc) as ex:
        for r0, c in ex.map(strip, jobs):
            img[r0:r0 + len(c)] = c
    rgb = (tone(img) * 255 + 0.5).astype(np.uint8)
    np.savez_compressed(os.path.join(tmp, "fig1_scene.npz"), rgb=rgb)
    print("rendered %d x %d in %.0f s" % (W, H, time.time() - t0))
    return rgb


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"), int(a[1]) if len(a) > 1 else 700,
         int(a[2]) if len(a) > 2 else 8, int(a[3]) if len(a) > 3 else 1)
