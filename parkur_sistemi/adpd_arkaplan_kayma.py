# -*- coding: utf-8 -*-
"""§BH (07.12.2026): ADPD'de dizi basina stereo kayiklik kaymasinin YER DOGRUSUZ kestirimi — sabit arka plan eslesmelerinden.
Her dizinin ilk karesi yayimcinin kalibrasyonuyla rektifiye edilir; sol-sag SIFT eslesmelerinin kayikligi, referans dizideki
ayni (sol goruntude <= 2 px) noktalarin kayikligi ile karsilastirilir. Cikti: dizi -> medyan kayiklik farki (px), dikey artik, sol goruntu kaymasi.
Kullanim: python -I parkur_sistemi/adpd_arkaplan_kayma.py <cikti.json> [kare_sayisi=1]"""
import sys, os, glob, csv, json, datetime
import numpy as np, cv2
HAM = os.path.join(os.environ.get("DVD_DATA", "data"), "adpd", "ham"); GEN, YUK = 1920, 1080
c = json.load(open(HAM + "/calibration/stereo/stereo_calibration.json")); r = c["rectification"]; f = float(r["P1"][0][0])
Ky = np.array([[f, 0, GEN / 2.0], [0, f, YUK / 2.0], [0, 0, 1.0]])
ml = cv2.initUndistortRectifyMap(np.array(c["left"]["camera_matrix_px"]), np.array(c["left"]["distortion_coefficients"]), np.array(r["R1"]), Ky, (GEN, YUK), cv2.CV_16SC2)
mr = cv2.initUndistortRectifyMap(np.array(c["right"]["camera_matrix_px"]), np.array(c["right"]["distortion_coefficients"]), np.array(r["R2"]), Ky, (GEN, YUK), cv2.CV_16SC2)
sift = cv2.SIFT_create(6000); bf = cv2.BFMatcher(cv2.NORM_L2)


def esle(da, db):
    m = bf.knnMatch(da, db, k=2)
    return [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.7 * b.distance]


def kare(dz, a):
    L = cv2.remap(cv2.imread(dz + "/" + a["left_image"], 0), ml[0], ml[1], cv2.INTER_LINEAR)
    R = cv2.remap(cv2.imread(dz + "/" + a["right_image"], 0), mr[0], mr[1], cv2.INTER_LINEAR)
    kl, dl = sift.detectAndCompute(L, None); kr, dr = sift.detectAndCompute(R, None)
    P = []
    for m in esle(dl, dr):
        (xl, yl), (xr, yr) = kl[m.queryIdx].pt, kr[m.trainIdx].pt
        if abs(yl - yr) < 6 and 0 < xl - xr < 400: P.append((xl, yl, xl - xr, yl - yr))
    return np.array(P), (kl, dl)


D = {}
for dz in sorted(glob.glob(f"{HAM}/data/*/sequence_*")):
    ad = dz.split("/")[-2] + "_" + dz.split("/")[-1]
    A = list(csv.DictReader(open(dz + "/annotations.csv")))
    P, sol = kare(dz, A[0])
    D[ad] = dict(P=P, sol=sol, t=datetime.datetime.fromisoformat(A[0]["camera_timestamp"]).timestamp())
    print(ad, len(P), "dikey medyan", round(float(np.median(P[:, 3])), 2), flush=True)
ref = min(D, key=lambda k: D[k]["t"]); C = {}
Pr = D[ref]["P"]; klr, dlr = D[ref]["sol"]
for ad, d in D.items():
    P = d["P"]; fark = []
    for x, y, dd, _ in P:
        u = np.hypot(Pr[:, 0] - x, Pr[:, 1] - y); j = int(np.argmin(u))
        if u[j] <= 2.0: fark.append(dd - Pr[j, 2])
    kl, dl = d["sol"]; mm = esle(dlr, dl)
    sx = np.median([kl[m.trainIdx].pt[0] - klr[m.queryIdx].pt[0] for m in mm]) if mm else float("nan")
    sy = np.median([kl[m.trainIdx].pt[1] - klr[m.queryIdx].pt[1] for m in mm]) if mm else float("nan")
    C[ad] = dict(t=d["t"], n=len(P), ortak=len(fark), kayma_px=float(np.median(fark)) if fark else None, iqr=float(np.subtract(*np.percentile(fark, [75, 25]))) if fark else None,
                 dikey_px=float(np.median(P[:, 3])), sol_dx=float(sx), sol_dy=float(sy))
json.dump(dict(ref=ref, diziler=C), open(sys.argv[1], "w"), indent=1)
print("ref", ref)
