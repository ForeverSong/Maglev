"""Re-digitise the periodic-support stability boundaries (orange curves) of Fig. 2 of
van Leijden et al. (2026) from a high-resolution rendering of the published PDF.

The earlier digitisation (Karel.csv) was made from a low-resolution render; its axis
calibration of panel (c) was found to be off by 9-19 % in Kp.  Here page 8 of the PDF is
rendered at 4x (2382 x 3164 px), each panel is cropped, the axes are calibrated from the
tick marks measured in that rendering, and the centre lines of the orange curves are
extracted by row and column scans.  Points inside the insets and on the divergence line
at Kp ~ 1.2e4 V/m (drawn at the left edge of the axes) are excluded.

Usage:  python redigitise_karel.py <Karel_2026.pdf> <results dir>
Output: <results dir>/Karel_hr.csv  (columns: panel, Kp_V_per_m, Kd_Vs_per_m, source)
"""
import csv
import os
import sys

import numpy as np
import pypdfium2 as pdfium

# crop boxes as fractions of the page render (x0, y0, x1, y1)
CROP = {"a": (0.29, 0.03, 0.63, 0.28), "b": (0.62, 0.03, 0.97, 0.28), "c": (0.29, 0.30, 0.62, 0.505)}
# tick marks measured in the 4x rendering of each crop: (pixel, value) pairs
XTICKS = {"a": [(146.5, 0.0), (266.0, 0.5e7), (385.5, 1.0e7), (505.5, 1.5e7), (625.5, 2.0e7), (745.5, 2.5e7)],
          "b": [(204.5, 2e7), (324.5, 4e7), (444.5, 6e7), (564.0, 8e7), (683.5, 10e7)],
          "c": [(321.5, 2e7), (491.5, 4e7), (662.0, 6e7)]}
YTICKS = {"a": [(695.0, 0.0), (593.5, 0.5e5), (492.0, 1.0e5), (391.0, 1.5e5), (289.5, 2.0e5), (188.5, 2.5e5)],
          "b": [(610.5, 1e5), (526.0, 2e5), (441.5, 3e5), (357.0, 4e5), (272.5, 5e5), (188.5, 6e5)],
          "c": [(389.0, 1e5), (277.5, 2e5), (166.0, 3e5), (54.5, 4e5)]}
# main-axes pixel box (x0, x1, y0, y1) and inset boxes to exclude
AXES = {"a": (146, 746, 188, 695), "b": (85, 684, 188, 695), "c": (151, 745, 0, 500)}
INSETS = {"a": [(462, 730, 455, 640)], "b": [], "c": [(355, 725, 175, 430)]}
LEFT_EXCLUDE_PX = 14     # divergence line drawn at the left edge


def calib(ticks):
    p, v = np.array(ticks).T
    b, a = np.polyfit(p, v, 1)
    return lambda q: a + b * q


def clusters(idx, gap=3):
    out = []
    for i in idx:
        if out and i - out[-1][-1] <= gap:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def extract(img, panel):
    x0a, x1a, y0a, y1a = AXES[panel]
    org = (img[..., 0] > 180) & (img[..., 1] > 50) & (img[..., 1] < 130) & (img[..., 2] < 80)
    mask = np.zeros_like(org)
    mask[y0a:y1a, x0a + LEFT_EXCLUDE_PX:x1a] = True
    for (a, b, c, d) in INSETS[panel]:
        mask[c:d, a:b] = False
    org &= mask
    pts = []
    for y in range(y0a, y1a, 2):                      # steep parts: row scan
        for c in clusters(np.where(org[y])[0]):
            if len(c) <= 22:
                pts.append((np.mean(c), y))
    for x in range(x0a, x1a, 2):                      # flat parts: column scan
        for c in clusters(np.where(org[:, x])[0]):
            if len(c) <= 22:
                pts.append((x, np.mean(c)))
    pts = np.array(pts)
    # thin to one point per 5 x 5 px cell
    key = np.round(pts / 5).astype(int)
    _, keep = np.unique(key[:, 0] * 100000 + key[:, 1], return_index=True)
    pts = pts[np.sort(keep)]
    fx, fy = calib(XTICKS[panel]), calib(YTICKS[panel])
    return np.column_stack([fx(pts[:, 0]), fy(pts[:, 1])])


def main(pdf, tmp):
    page = pdfium.PdfDocument(pdf)[7]
    im = page.render(scale=4).to_pil().convert("RGB")
    W, H = im.size
    rows = []
    for panel, (fx0, fy0, fx1, fy1) in CROP.items():
        crop = np.asarray(im.crop((int(fx0 * W), int(fy0 * H), int(fx1 * W), int(fy1 * H)))).astype(int)
        for kp, kd in extract(crop, panel):
            rows.append((panel, "%.6g" % kp, "%.6g" % kd, "Fig.2 orange curve, 4x render, tick-calibrated"))
        print(panel, sum(r[0] == panel for r in rows), "points")
    with open(os.path.join(tmp, "Karel_hr.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["panel", "Kp_V_per_m", "Kd_Vs_per_m", "source"])
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
