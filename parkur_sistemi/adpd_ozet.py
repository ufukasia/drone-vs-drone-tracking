# -*- coding: utf-8 -*-
"""ADPD etiket ozeti (yalniz etiket/kalibrasyon okunur; goruntuye ve yontem ciktisina bakilmaz). Kullanim: python -I adpd_ozet.py <ham> <cikti.json>"""
import sys, os, csv, json, glob
import numpy as np
ham, cikti = sys.argv[1], sys.argv[2]
T = json.load(open(os.path.join(ham, "calibration/world_to_camera/world_to_camera.json")))
def bul(o, ad):
    if isinstance(o, dict):
        for k, v in o.items():
            if ad in k.lower() and isinstance(v, list): return v
            r = bul(v, ad)
            if r is not None: return r
M = None
for k, v in T.items():
    a = np.array(v, float) if isinstance(v, list) else None
    if a is not None and a.shape == (4, 4) and "inv" not in k.lower() and "camera_to_world" not in k.lower(): M = a; break
print("anahtarlar:", list(T.keys())); assert M is not None
oz = {"donusum_anahtar": k, "bolme": {}}
for b in ("train", "val", "test"):
    Z, R, V, n = [], [], [], 0
    for f in sorted(glob.glob(os.path.join(ham, "data", b, "sequence_*", "annotations.csv"))):
        rows = list(csv.DictReader(open(f, encoding="utf-8", errors="ignore")))
        P = np.array([[float(r["x_m"]), float(r["y_m"]), float(r["z_m"])] for r in rows]); C = P @ M[:3, :3].T + M[:3, 3]
        t = np.array([np.datetime64(r["camera_timestamp"]) for r in rows]).astype("datetime64[ms]").astype(float) / 1000
        dt = np.diff(t); v = np.linalg.norm(np.diff(P, axis=0), axis=1) / np.where(dt > 0, dt, np.nan)
        Z += list(C[:, 2]); R += list(np.linalg.norm(C, axis=1)); V += list(v[np.isfinite(v)]); n += 1
    q = lambda a: [round(float(x), 3) for x in np.percentile(a, [0, 5, 50, 95, 100])]
    oz["bolme"][b] = {"dizi": n, "kare": len(Z), "derinlik_z_m_p0_5_50_95_100": q(Z), "menzil_m": q(R), "hiz_m_s": q(V)}
    print(b, oz["bolme"][b])
K = json.load(open(os.path.join(ham, "calibration/stereo/stereo_calibration.json"))); print("kalibrasyon anahtarlari:", list(K.keys()))
# YOLO kutu genisligi (px)
for b in ("train", "val", "test"):
    w = [float(l.split()[3]) * 1920 for f in glob.glob(os.path.join(ham, "yolo/labels", b, "*.txt")) for l in open(f) if l.strip()]
    oz["bolme"][b]["yolo_kutu_genislik_px_p5_50_95"] = [round(float(x), 1) for x in np.percentile(w, [5, 50, 95])]; oz["bolme"][b]["yolo_kutu"] = len(w); print(b, "yolo", oz["bolme"][b]["yolo_kutu"], oz["bolme"][b]["yolo_kutu_genislik_px_p5_50_95"])
json.dump(oz, open(cikti, "w"), indent=1)
