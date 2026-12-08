# -*- coding: utf-8 -*-
"""ADPD'de cevrimdisi rakipler R1-R3 (§AY6, 06.12.2026). Girdi: adpd_kestirim.py 'kareler' asamasinin dosyalari (AYNI kutu).
Sabit kamera: takipci durumu sifir, R_wb = I. R1 yaricapi = egitim dizilerinden boy / 2 (mono kolumuzla ayni bilgi).
Ayar: her rakibe 27 yapilandirma, YALNIZ egitim dizilerinde (dizi RMSE medyani); val/test tek gidis.
Kullanim: .venv/bin/python parkur_sistemi/adpd_rakip.py <kareler_dizini> <cikti.json>"""
import sys, os, glob, csv, json, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rakipler as rk
import adpd_kestirim as ak

KD, CIKTI = sys.argv[1], sys.argv[2]
Kc = ak.kalibrasyon(); f = Kc["f"]
K = {"fu": f, "fv": f, "cx": ak.GEN / 2.0, "cy": ak.YUK / 2.0, "w": ak.GEN, "h": ak.YUK}
Wt = ak.egitim_boyu(Kc)[0]


def oku(yol):
    out = []
    for r in csv.DictReader(open(yol)):
        gc = np.array([float(r["gt_X"]), float(r["gt_Y"]), float(r["gt_Z"])])
        out.append({"i": int(r["i"]), "t": float(r["t"]), "R_wb": np.eye(3), "p_f": np.zeros(3), "v_f": np.zeros(3),
                    "box": tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")) if r["w"] else None,
                    "Z_st": float(r["Z_st"]) if r["Z_st"] else None, "gt_body": rk.R_BC @ gc + rk.CAM_LEVER_BODY})
    return out


def bolme(ad):
    return {os.path.basename(y)[:-4]: oku(y) for y in sorted(glob.glob(f"{KD}/{ad}_sequence_*.csv"))}


UZAY_G1 = "ilk izgara (27'ser): R1 sigma_xy 0.03/0.1/0.3, kov 1/2/4, sigma_v 0.3/1/3; R2 sigma_v 0.01/0.1/1, sigma_mu 0.003/0.01/0.03, l0 0.1/0.2/0.4; R3 q 0.04/0.4/4, sigma2 1e-5/1e-4/1e-3, r0 1.5/2.5/3.5"
# G2 (06.12): G1'de secilen ayarlar kenardaydi (R1 kov=1; R2 sigma_v=1, sigma_mu=0.03; R3 q=0.04, sigma2=1e-3, r0=3.5) -> kural geregi kenar yonunde genisletildi (yine 27'ser).
UZAY = {
    "R1_vrba2020": (rk.kos_r1, {"yaricap_m": [Wt / 2.0], "sigma_xy": [0.03, 0.1, 0.3], "kov_sisirme": [0.25, 0.5, 1.0], "sigma_v": [0.3, 1.0, 3.0]}),
    "R2_ning2024": (rk.kos_r2, {"sigma_v": [1.0, 10.0, 100.0], "sigma_mu": [0.03, 0.1, 0.3], "l0": [0.1, 0.2, 0.4]}),
    "R3_li2023": (rk.kos_r3, {"q_ivme": [0.0004, 0.004, 0.04], "sigma2": [1e-3, 1e-2, 1e-1], "r0": [3.5, 5.0, 7.0]}),
}


def toplu(fn, prm, D):
    E = []; n = 0; dz = {}
    for ad, kar in D.items():
        res = fn(kar, K, prm); gt = {k["i"]: k["gt_body"] for k in kar}
        e = [np.asarray(est) - gt[i] for i, t, est, P, _ in res if est is not None]
        n += len(kar); E += e
        dz[ad] = float(np.sqrt(np.mean(np.sum(np.array(e) ** 2, 1)))) if e else float("nan")
    E = np.array(E); h = np.linalg.norm(E, axis=1)
    return {"n": len(E), "kapsama": round(len(E) / max(1, n), 4), "rmse3d_m": round(float(np.sqrt(np.mean(h ** 2))), 4),
            "medyan3d_m": round(float(np.median(h)), 4), "dizi_rmse": {a: round(v, 4) for a, v in dz.items()}}


TR, VA, TE = bolme("train"), bolme("val"), bolme("test")
O = {"W_egitim_m": round(float(Wt), 4), "dizi_sayisi": {"train": len(TR), "val": len(VA), "test": len(TE)}, "rakip": {}}
for ad, (fn, uz) in UZAY.items():
    an = list(uz); aday = []
    for deg in itertools.product(*[uz[a] for a in an]):
        prm = dict(zip(an, deg)); s = toplu(fn, prm, TR)
        aday.append((float(np.nanmedian(list(s["dizi_rmse"].values()))), prm))
    aday.sort(key=lambda t: t[0]); en, prm = aday[0]
    O["rakip"][ad] = {"ayar_sayisi": len(aday), "secilen": prm, "egitim_dizi_medyan_rmse": round(en, 4), "egitim_en_kotu_ayar": round(aday[-1][0], 4),
                      "varsayilan_test": toplu(fn, {"yaricap_m": Wt / 2.0} if ad.startswith("R1") else {}, TE),
                      "val": toplu(fn, prm, VA), "test": toplu(fn, prm, TE)}
    print(ad, prm, "egitim", round(en, 4), "val", O["rakip"][ad]["val"]["rmse3d_m"], "test", O["rakip"][ad]["test"]["rmse3d_m"],
          "kapsama", O["rakip"][ad]["test"]["kapsama"], "varsayilan_test", O["rakip"][ad]["varsayilan_test"]["rmse3d_m"], flush=True)
json.dump(O, open(CIKTI, "w"), indent=1)
