# -*- coding: utf-8 -*-
"""ADPD YOLO alt kumesinde dedektor olcumu (sinif ayrimi yapilmadan: en guvenli kutu, IoU>=0.5).
Kullanim: .venv/bin/python parkur_sistemi/adpd_dedektor_olc.py <agirlik.pt> <bolme: val|test> <cikti.json> [imgsz=832]"""
import sys, os, glob, json
import numpy as np
from ultralytics import YOLO
ag, bolme, cikti = sys.argv[1:4]; imgsz = int(sys.argv[4]) if len(sys.argv) > 4 else 832
K = os.path.join(os.environ.get("DVD_DATA", "data"), "adpd", "islem", "yolo")
res = sorted(glob.glob(f"{K}/images/{bolme}/*.jpg")); m = YOLO(ag)
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); k = max(0, x2 - x1) * max(0, y2 - y1)
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9)
S = []                                                    # (guven, dogru_mu) her tespit icin; n_gt
ngt = 0; bulundu = 0; kutusuz = 0; ious = []
for i in range(0, len(res), 4):
    for p, o in zip(res[i:i + 4], m.predict(res[i:i + 4], imgsz=imgsz, conf=0.001, verbose=False)):
        h, w = o.orig_shape
        G = [[(c - bw / 2) * w, (d - bh / 2) * h, (c + bw / 2) * w, (d + bh / 2) * h] for _, c, d, bw, bh in
             (map(float, s.split()) for s in open(p.replace("/images/", "/labels/")[:-4] + ".txt") if s.strip())]
        ngt += len(G); B = o.boxes.xyxy.cpu().numpy(); C = o.boxes.conf.cpu().numpy(); kul = set()
        for j in np.argsort(-C):
            e = max(((iou(B[j], g), k) for k, g in enumerate(G) if k not in kul), default=(0, -1))
            d = e[0] >= 0.5
            if d: kul.add(e[1])
            S.append((float(C[j]), d))
        g25 = [j for j in range(len(C)) if C[j] >= 0.25]
        if not g25: kutusuz += 1
        for g in G:
            e = max((iou(B[j], g) for j in g25), default=0.0)
            if e >= 0.5: bulundu += 1; ious.append(e)
S.sort(key=lambda s: -s[0]); tp = np.cumsum([s[1] for s in S]); fp = np.cumsum([not s[1] for s in S])
r = tp / max(ngt, 1); pr = tp / np.maximum(tp + fp, 1)
for k in range(len(pr) - 2, -1, -1): pr[k] = max(pr[k], pr[k + 1])
ap = float(np.trapz(pr, r)) if len(S) else 0.0
n25 = sum(1 for s in S if s[0] >= 0.25); tp25 = sum(1 for s in S if s[0] >= 0.25 and s[1])
O = dict(agirlik=ag, bolme=bolme, imgsz=imgsz, goruntu=len(res), gt=ngt, ap50=round(ap, 4), geri_cagirma_conf025=round(bulundu / max(ngt, 1), 4),
         kesinlik_conf025=round(tp25 / max(n25, 1), 4), kutusuz_goruntu_conf025=kutusuz, medyan_iou=round(float(np.median(ious)), 3) if ious else None)
json.dump(O, open(cikti, "w"), indent=1); print(O)
