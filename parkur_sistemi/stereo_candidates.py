# -*- coding: utf-8 -*-
"""Stereo eslestirme ADAY yontemleri (cevrimdisi deney; asl_replay ile karsilastirilir).

Sorun: kismi kutu / koyu govde-koyu cephe durumunda tek ZNCC sablonuna (kutunun ic %50'si)
arka plan dokusu girer; arka plan hedeften daha dokulu oldugundan ZNCC tepesi arka planin
disparity'sine kayar (test_20 sonu: +10 m).

zncc_fg: ic bolge cols x rows alt sablona bolunur, her biri ayri ZNCC ile eslenir.
Hedef havada ve arka planin ONUNDE -> daha BUYUK disparity. Alt sablon disparity'leri
kumelenir (tolerans tol_px); en az min_members uyeli kumeler arasindan en BUYUK
disparity'li kume hedef sayilir. Kumeler arasi ayrisma buyukse olcum "kirli" isaretlenir.
Donus: dict(disp, sigma, n_sub, n_cluster, spread, contaminated) ya da None.
"""
import numpy as np


def _zncc_sub(T, gl_full, img_right_gray, tx1, ty1, tw, th, dmax, min_score, uniq):
    import cv2
    h, w = img_right_gray.shape[:2]
    gl = gl_full
    if gl.std() < 2:
        return None
    sx1, sx2 = max(0, tx1 - dmax), min(w, tx1 + tw + 4)
    sy1, sy2 = max(0, ty1 - 1), min(h, ty1 + th + 1)
    strip = img_right_gray[sy1:sy2, sx1:sx2]
    if strip.shape[0] < th or strip.shape[1] < tw:
        return None
    res = cv2.matchTemplate(strip, gl, cv2.TM_CCOEFF_NORMED)
    _, best, _, loc = cv2.minMaxLoc(res)
    if best < min_score:
        return None
    bx, by = loc
    row = res[by].copy()
    row[max(0, bx - 3):bx + 4] = -1
    if row.size and row.max() > uniq * best:
        return None
    sub = 0.0
    if 0 < bx < res.shape[1] - 1:
        a, b, c = res[by, bx - 1], res[by, bx], res[by, bx + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-9:
            sub = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    d = float(tx1 - (sx1 + bx + sub))
    return (d, float(best)) if d > 0 else None


def zncc_fg(T, img_left, img_right, left_box, inner=0.8, cols=3, rows=2, tol_px=0.75,
            min_members=2, dmax=None, min_score=None, uniq=None):
    import cv2
    dmax = T.ZNCC_MAX_DISP_PX if dmax is None else dmax
    min_score = T.ZNCC_MIN_SCORE if min_score is None else min_score
    uniq = T.ZNCC_UNIQUENESS if uniq is None else uniq
    if img_left is None or img_right is None or left_box is None:
        return None
    H, W = img_left.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in left_box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 9 or bh < 6:
        return None
    ex, ey = int(bw * (1 - inner) / 2), int(bh * (1 - inner) / 2)
    ix1, iy1, ix2, iy2 = max(0, x1 + ex), max(0, y1 + ey), min(W, x2 - ex), min(H, y2 - ey)
    gL = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gR = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tw = max(4, (ix2 - ix1) // cols); th = max(3, (iy2 - iy1) // rows)
    cands = []
    for r in range(rows):
        for c in range(cols):
            tx1, ty1 = ix1 + c * tw, iy1 + r * th
            if tx1 + tw > W or ty1 + th > H:
                continue
            o = _zncc_sub(T, gL[ty1:ty1 + th, tx1:tx1 + tw], gR, tx1, ty1, tw, th, dmax, min_score, uniq)
            if o is not None:
                cands.append(o)
    if not cands:
        return None
    d = np.array([c[0] for c in cands]); s = np.array([c[1] for c in cands])
    order = np.argsort(-d)
    # kumeleme: buyukten kucuge, tol_px icindekiler ayni kume
    clusters = []
    for k in order:
        for cl in clusters:
            if abs(d[k] - np.median(d[cl])) <= tol_px:
                cl.append(k); break
        else:
            clusters.append([k])
    good = [cl for cl in clusters if len(cl) >= min_members]
    if not good:
        return None
    best = max(good, key=lambda cl: np.median(d[cl]))      # en buyuk disparity'li tutarli kume = on plan
    disp = float(np.average(d[best], weights=s[best]))
    spread = float(d.max() - d.min())
    sigma = max(float(T.ZNCC_DISP_SIGMA_PX), float(np.std(d[best])) if len(best) > 1 else 0.0)
    return {"disp": disp, "sigma": sigma, "n_sub": int(len(d)), "n_cluster": int(len(best)),
            "spread": spread, "contaminated": bool(len(good) > 1 or len(best) < len(d) // 2)}
