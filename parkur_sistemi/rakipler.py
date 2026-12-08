# -*- coding: utf-8 -*-
"""Makale RAKIP yontemleri — cevrimdisi, eslestirilmis (ayni kayit, ayni dedektor kutusu, ayni GT).

Butun kollar AYNI girdiyi kullanir: asl_replay.py'nin urettigi replay_frames.csv (yolo26l_v2 kutusu, ZNCC
stereo menzili) + ASL kaydindaki takipci ego durumu ve GT. Kollar arasindaki tek fark KESTIRIM yontemidir.

Kollar (ayrintili kunye ve denklem numaralari asagida, her sinifin basinda):
  R1  Vrba & Saska, RA-L 2020 (DOI 10.1109/LRA.2020.2972819): BILINEN boyutlu kure varsayimi, kutunun dikey
      kenar merkezlerinden iki isin -> l = r csc(alpha/2) (Denk. 1-5); izleyici: Vrba, Hert, Saska, RA-L 2019
      (DOI 10.1109/LRA.2019.2927130) dunya cercevesi sabit hizli KF (Denk. 9-17, Tablo I-II).
  R2  Ning, Zhang, Li, Chen, Zhao, IJRR 2024 (DOI 10.1177/02783649241229172): bearing-angle PLKF, boyu
      BILINMEYEN hedef, durum [p_T, v_T, l] (Denk. 1-3, 13-17, Bol. 4.5).
  R3  Li, Ning, He, Lee, Zhao, T-RO 2023 (DOI 10.1109/TRO.2022.3218268): yalniz yon (bearing-only) u-PLKF
      (Denk. 1-6, Bol. IV-C). Yalniz KESTIRICI; helis rehberlik yasasi kapsam disi (protokol farki).
  R4  Ogrenilmis metrik mono derinlik (Depth Anything V2 Metric) -> kutu ici derinlik + yon -> R1 ile AYNI
      izleyici (rakip_derinlik_onisle.py on hesaplar; bu modul yalniz okur).
  KAHIN_W   R1 olcum modeli, r = GT'den olculen gorunur yari genislik (ust sinir: boy tam biliniyor).
  ONERILEN  filter_replay.run_filter (canli FusionWorldEstimator'in kendisi): both / sparse10 / sparse20 /
            stereo / mono_init.

Kurallar: GT YALNIZ degerlendirmede kullanilir (KAHIN_W kolu haric; o adiyla ust sinirdir). Makalelerin
varsayilan parametreleri VARSAYILAN_*'da; esit butceli ayar uzaylari AYAR_UZAYI'nda (rakip_karsilastir.py --ayarla).
"""
import csv
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from asl_replay import quat_to_R, read_gt, rz  # noqa: E402

# Kamera govdeye gore: sol kamera (canli kodla ayni; drone vs drone.py CAM_OFFSET_*).
CAM_LEVER_BODY = np.array([0.4, -0.125, 0.0])
# Kamera (X sag, Y asagi, Z ileri) -> govde FRD (x ileri, y sag, z asagi) dondurmesi.
R_BC = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


# ============================================================ VERI
def kamera_ic(run_dir):
    """Ic parametreler KAYDIN KENDISINDEN (asl_replay ile ayni): fu, fv, cx, cy, genislik, yukseklik."""
    yml = open(os.path.join(run_dir, "asl", "mav0", "cam0", "sensor.yaml"), encoding="utf-8").read()
    fu, fv, cx, cy = [float(v) for v in re.search(r"intrinsics:\s*\[([^\]]+)\]", yml).group(1).split(",")]
    w, h = [int(v) for v in re.search(r"resolution:\s*\[(\d+)\s*,\s*(\d+)", yml).groups()]
    return {"fu": fu, "fv": fv, "cx": cx, "cy": cy, "w": w, "h": h}


def kareleri_oku(run_dir, frames_csv=None, ek_csv=None):
    """replay_frames.csv + ASL ego/GT -> kare listesi. Her kare:
    t, R_wb (govde->dunya, goruntu anina geri tasinmis), p_f, v_f (takipci), box (x1,y1,x2,y2) ya da None,
    Z_st (stereo menzil, m) ya da None, gt_body (hedef, govde merkezine gore FRD), ek sutunlar (R4: Z_da)."""
    mav = os.path.join(run_dir, "asl", "mav0")
    tf, pf, qf, vf = read_gt(os.path.join(mav, "state_groundtruth_estimate0", "data.csv"))
    rows = list(csv.DictReader(open(frames_csv or os.path.join(run_dir, "replay_frames.csv"), encoding="utf-8")))
    ek = {}
    if ek_csv and os.path.isfile(ek_csv):
        for r in csv.DictReader(open(ek_csv, encoding="utf-8")):
            ek[int(r["i"])] = r
    yaws = np.unwrap([math.atan2(quat_to_R(*q)[1, 0], quat_to_R(*q)[0, 0]) for q in qf])
    wz = np.gradient(yaws, tf * 1e-9) if len(tf) > 2 else np.zeros(len(tf))
    out = []
    for r in rows:
        i = int(r["i"]); t = int(r["t_ns"]) * 1e-9
        dtf = tf[i] * 1e-9 - t
        R_wb = quat_to_R(*qf[i]) @ rz(-wz[i] * dtf)
        p_f = pf[i] - vf[i] * dtf
        gt_cam = np.array([float(r["gt_X"]), float(r["gt_Y"]), float(r["gt_Z"])])
        gt_body = R_BC @ gt_cam + CAM_LEVER_BODY
        box = None
        if r.get("x1"):
            box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        z_st = float(r["Z_st"]) if r.get("Z_st") else None
        kare = {"i": i, "t": t, "R_wb": R_wb, "p_f": np.asarray(p_f, float), "v_f": np.asarray(vf[i], float),
                "box": box, "Z_st": z_st, "gt_body": gt_body}
        if i in ek:
            for k, v in ek[i].items():
                if k != "i" and v not in ("", None):
                    kare[k] = float(v)
        out.append(kare)
    return out


def kamera_dunya(kare):
    """Kamera merkezi (dunya) ve kamera->dunya dondurmesi."""
    R_wc = kare["R_wb"] @ R_BC
    return kare["p_f"] + kare["R_wb"] @ CAM_LEVER_BODY, R_wc


def isin(K, u, v):
    """Piksel -> kamera cercevesinde (normalize edilmemis) isin K^-1 [u v 1]^T."""
    return np.array([(u - K["cx"]) / K["fu"], (v - K["cy"]) / K["fv"], 1.0])


def dunya_to_govde(kare, p_world):
    """Hedef dunya konumu -> takipci GOVDE MERKEZINE gore FRD (gt_body ile ayni tanim)."""
    return kare["R_wb"].T @ (np.asarray(p_world, float) - kare["p_f"])


def govde_kov(kare, P_world3):
    return kare["R_wb"].T @ P_world3 @ kare["R_wb"]


# ============================================================ R1: Vrba & Saska 2020 + 2019 izleyici
VARSAYILAN_R1 = {
    "yaricap_m": 0.49,       # bilinen kure yaricapi. AirSim varsayilan quadrotor genisligi ~0.98 m (drone vs drone.py
                             # CAMERA_FOV yorumu) -> r = W/2. Kahin kolu bunu GT'den olcer.
    "sigma_xy": 0.3,         # 2019 Tablo I: olcum std x,y (m)
    "sigma_z": 0.3,          # 2019 Tablo I: z std 1 m'de (m); R_zz = sigma_z^2 z^2 (Denk. 4)
    "kov_sisirme": 4.0,      # 2020 Bol. III-B: CNN menzil kovaryansi "dusuk hassasiyete gore sisirildi" (deger verilmemis)
                             # -> sigma_z'ye carpan; AYAR_UZAYI ile esit butcede ayarlanir.
    "sigma_p": 1.0,          # 2019 Tablo II
    "sigma_v": 3.0,          # 2019 Tablo II
    "l_esik": -2.0,          # 2019 Tablo II: iliskilendirme log-olabilirlik esigi (yalniz kapi="loglik")
    "kapi": "ki2",           # SAPMA (belgelenmis): 2019 esigi l=-2 olcege bagli (Denk. 13'te log|S| var); 2020'de
                             # menzil kovaryansi sisirildigi halde yeni esik verilmemis -> sisirilmis R ile TUM olcumler
                             # reddediliyor. Tek hedefte esdeger, olcekten bagimsiz kapi: y^T S^-1 y < ki2_esik.
    "ki2_esik": 16.27,       # chi^2(3) %99.9
    "V_max": 20.0,           # 2019 Tablo II: azami iz belirsizligi (m^3)
}


def r1_olcum(kare, K, yaricap):
    """2020 Denk. 1-5: kutunun dikey kenar MERKEZLERINDEN iki isin; l = r csc(alpha/2); C = l a_c/|a_c|."""
    x1, y1, x2, y2 = kare["box"]
    vc = 0.5 * (y1 + y2)
    a1, a2 = isin(K, x1, vc), isin(K, x2, vc)
    cosa = float(np.dot(a1, a2) / (np.linalg.norm(a1) * np.linalg.norm(a2)))
    alpha = math.acos(max(-1.0, min(1.0, cosa)))                       # (1)
    if alpha <= 1e-6:
        return None
    l = yaricap / math.sin(alpha / 2.0)                                 # (2) = (3)
    ac = 0.5 * (a1 / np.linalg.norm(a1) + a2 / np.linalg.norm(a2))      # (4) birim isinlarin ortalamasi
    return l * ac / np.linalg.norm(ac)                                  # (5) kamera cercevesi


class VrbaIzleyici:
    """2019 RA-L, Bol. III-B: dunya cercevesi KF, x=[p, v] (Denk. 7), A (9), H=[I 0] (10),
    Q = blkdiag(dt sp^2 I, dt sv^2 I) (11), log-olabilirlik iliskilendirme (13-14), V=sqrt|Pp| (15),
    iz ilklendirme p=p_hat, v=0, Pp=R, Pv=sv^2 I (16-17). Tek hedef: en fazla bir iz tutulur."""

    def __init__(self, prm):
        self.p = prm; self.x = None; self.P = None; self.t = None

    def tahmin(self, t):
        if self.x is None:
            return
        dt = max(0.0, t - self.t)
        A = np.eye(6); A[:3, 3:] = dt * np.eye(3)
        Q = np.zeros((6, 6)); Q[:3, :3] = dt * self.p["sigma_p"] ** 2 * np.eye(3); Q[3:, 3:] = dt * self.p["sigma_v"] ** 2 * np.eye(3)
        self.x = A @ self.x; self.P = A @ self.P @ A.T + Q; self.t = t

    def guncelle(self, t, z, R):
        if self.x is None:
            self.x = np.concatenate([z, np.zeros(3)])
            self.P = np.zeros((6, 6)); self.P[:3, :3] = R; self.P[3:, 3:] = self.p["sigma_v"] ** 2 * np.eye(3)
            self.t = t
            return True
        self.tahmin(t)
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        y = z - H @ self.x; S = R + H @ self.P @ H.T
        d2 = float(y @ np.linalg.solve(S, y))
        if self.p["kapi"] == "loglik":
            ll = -0.5 * (d2 + math.log(np.linalg.det(S)) + 3 * math.log(2 * math.pi))     # (13)
            if ll <= self.p["l_esik"]:
                return False
        elif d2 >= self.p["ki2_esik"]:
            return False
        Kg = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + Kg @ y; self.P = (np.eye(6) - Kg @ H) @ self.P
        return True

    def denetle(self):
        if self.x is not None and math.sqrt(max(np.linalg.det(self.P[:3, :3]), 0.0)) > self.p["V_max"]:   # (15)
            self.x = self.P = None


def _r1_kov_dunya(kare, c_cam, prm):
    z = float(c_cam[2])
    sz = prm["sigma_z"] * prm["kov_sisirme"]
    R_cam = np.diag([prm["sigma_xy"] ** 2, prm["sigma_xy"] ** 2, (sz * z) ** 2])          # 2019 Denk. 4
    _, R_wc = kamera_dunya(kare)
    return R_wc @ R_cam @ R_wc.T


def kosu_izleyici(kareler, K, prm, olcum_fn):
    """R1/R4/KAHIN_W ortak dongusu: olcum (kamera cercevesi) -> dunya -> Vrba izleyici.
    Cikti: her kare icin (i, t, govde tahmini ya da None, govde kovaryansi, olcum_kullanildi)."""
    trk = VrbaIzleyici(prm); res = []
    for k in kareler:
        c = olcum_fn(k) if k["box"] is not None else None
        kullanildi = False
        if c is not None and np.all(np.isfinite(c)) and c[2] > 0.3:
            o, R_wc = kamera_dunya(k)
            kullanildi = trk.guncelle(k["t"], o + R_wc @ c, _r1_kov_dunya(k, c, prm))
        else:
            trk.tahmin(k["t"])
        trk.denetle()
        if trk.x is None:
            res.append((k["i"], k["t"], None, None, kullanildi)); continue
        res.append((k["i"], k["t"], dunya_to_govde(k, trk.x[:3]), govde_kov(k, trk.P[:3, :3]), kullanildi))
    return res


def kos_r1(kareler, K, prm=None):
    p = dict(VARSAYILAN_R1, **(prm or {}))
    return kosu_izleyici(kareler, K, p, lambda k: r1_olcum(k, K, p["yaricap_m"]))


def kahin_yaricap(kareler, K):
    """KAHIN_W: GT menzilinden gorunur genislik (yalniz ust sinir kolu icin; W_app = w Z_gt / f) medyani / 2."""
    ws = []
    for k in kareler:
        if k["box"] is not None:
            zc = (R_BC.T @ (k["gt_body"] - CAM_LEVER_BODY))[2]
            if zc > 1.0:
                ws.append((k["box"][2] - k["box"][0]) * zc / K["fu"])
    return 0.5 * float(np.median(ws)) if ws else float("nan")


def kos_kahin_w(kareler, K, prm=None):
    p = dict(VARSAYILAN_R1, **(prm or {}))
    p["yaricap_m"] = kahin_yaricap(kareler, K)
    return kosu_izleyici(kareler, K, p, lambda k: r1_olcum(k, K, p["yaricap_m"]))


# ============================================================ R4: ogrenilmis metrik mono derinlik
VARSAYILAN_R4 = dict(VARSAYILAN_R1, **{"derinlik_sutun": "Z_da", "olcek": 1.0})


def r4_olcum(kare, K, prm):
    """On hesaplanmis kutu ici derinlik (rakip_derinlik_onisle.py) + kutu merkezi isini -> kamera noktasi.
    Derinlik kamera Z (optik eksen) olarak yorumlanir (Depth Anything V2 metric ciktisi)."""
    Z = kare.get(prm["derinlik_sutun"])
    if Z is None or not np.isfinite(Z) or Z <= 0:
        return None
    x1, y1, x2, y2 = kare["box"]
    a = isin(K, 0.5 * (x1 + x2), 0.5 * (y1 + y2))
    return a * (Z * prm["olcek"])


def kos_r4(kareler, K, prm=None):
    p = dict(VARSAYILAN_R4, **(prm or {}))
    return kosu_izleyici(kareler, K, p, lambda k: r4_olcum(k, K, p))


# ============================================================ R2 / R3: PLKF (Zhao grubu)
def yon_ve_aci(kare, K):
    """Kutu merkezinden dunya yon vektoru g (R2 Bol. 3) ve kutunun gordugu aci theta
    (R2 Bol. 3: arccos((lL^2 + lR^2 - s^2) / (2 lL lR)), s = kutu genisligi, f/alpha = fu)."""
    x1, y1, x2, y2 = kare["box"]
    xc, yc, s = 0.5 * (x1 + x2), 0.5 * (y1 + y2), (x2 - x1)
    o, R_wc = kamera_dunya(kare)
    g = R_wc @ isin(K, xc, yc); g /= np.linalg.norm(g)
    f = K["fu"]; dx = abs(xc - K["w"] / 2.0); dy = abs(yc - K["h"] / 2.0)
    lL = math.sqrt(f * f + (dx - s / 2) ** 2 + dy * dy); lR = math.sqrt(f * f + (dx + s / 2) ** 2 + dy * dy)
    th = math.acos(max(-1.0, min(1.0, (lL * lL + lR * lR - s * s) / (2 * lL * lR))))
    return o, g, th


VARSAYILAN_R2 = {
    "sigma_v": 1e-3, "sigma_l": 1e-4, "sigma_mu": 0.01, "sigma_w": 0.01,   # Bol. 7 (50 Hz'de adim basina)
    "dt_ref": 0.02,          # makale ornekleme suresi (50 Hz). Sigma_q adim basina verildigi icin kayit
                             # hizina tasima: sigma^2 * dt/dt_ref (rastgele yuruyus yogunlugu korunur).
    "P0": 0.1,               # Bol. 7: P(t0) = 0.1 I
    "l0": 1.0,               # ilk boy tahmini (m); makale senaryolari 1.6 / 0.8 kullanir (boy BILINMIYOR varsayimi).
}


def _plkf_guncelle(x, P, H, z, Sv):
    S = H @ P @ H.T + Sv
    Kg = P @ H.T @ np.linalg.pinv(S)                                     # Moore-Penrose (R2 Bol. 4.5, R3 IV-C)
    return x + Kg @ (z - H @ x), (np.eye(len(x)) - Kg @ H) @ P


def kos_r2(kareler, K, prm=None):
    """R2 bearing-angle PLKF. x = [p_T; v_T; l] dunya (Bol. 4.1), F (2), Sigma_q (3),
    z = [P_g p_o; th p_o] (16a), H = [[P_g, 0, 0], [th I, 0, -g]] (16b), Sigma_nu = E diag(sm^2 I, sw^2) E^T,
    E = r_hat [[P_g, 0], [th I, -g]] (17), r_hat on-tahminden. Ilklendirme: p = p_o + (l0/th) g, v = 0."""
    p = dict(VARSAYILAN_R2, **(prm or {}))
    x = P = None; t_son = None; res = []
    for k in kareler:
        if x is not None:
            dt = max(0.0, k["t"] - t_son); t_son = k["t"]
            F = np.eye(7); F[:3, 3:6] = dt * np.eye(3)
            s = dt / p["dt_ref"]
            Q = np.diag([0, 0, 0] + [p["sigma_v"] ** 2 * s] * 3 + [p["sigma_l"] ** 2 * s])
            x = F @ x; P = F @ P @ F.T + Q
        if k["box"] is not None:
            o, g, th = yon_ve_aci(k, K)
            if th > 1e-5:
                if x is None:
                    x = np.concatenate([o + (p["l0"] / th) * g, np.zeros(3), [p["l0"]]])
                    P = p["P0"] * np.eye(7); t_son = k["t"]
                else:
                    Pg = np.eye(3) - np.outer(g, g)
                    H = np.zeros((6, 7)); H[:3, :3] = Pg; H[3:, :3] = th * np.eye(3); H[3:, 6] = -g
                    z = np.concatenate([Pg @ o, th * o])
                    r_hat = float(np.linalg.norm(x[:3] - o))
                    E = np.zeros((6, 4)); E[:3, :3] = Pg; E[3:, :3] = th * np.eye(3); E[3:, 3] = -g; E *= r_hat
                    Sv = E @ np.diag([p["sigma_mu"] ** 2] * 3 + [p["sigma_w"] ** 2]) @ E.T
                    x, P = _plkf_guncelle(x, P, H, z, Sv)
        if x is None:
            res.append((k["i"], k["t"], None, None, False)); continue
        res.append((k["i"], k["t"], dunya_to_govde(k, x[:3]), govde_kov(k, P[:3, :3]), k["box"] is not None))
    return res


VARSAYILAN_R3 = {
    "q_ivme": 0.04,          # Bol. VIII-A: Q = 0.04 I (hedef ivmesi kovaryansi), B Q B^T ile
    "sigma2": 1e-4,          # Bol. VIII-A: Sigma = 1e-4 I (yon gurultusu)
    "r0": 8.0,               # IV-C/VI: ilk menzil tahmini, p_T(0) = p(0) + r0 lambda(0); makale "ilk tahmin" der.
    "P0_p": 25.0, "P0_v": 4.0,   # ilk kovaryans makalede verilmemis -> bizim secimimiz (ayar uzayinda)
}


def kos_r3(kareler, K, prm=None):
    """R3 u-PLKF, yalniz yon. Takipci durumu bilindigi icin goreli (2) yerine esdeger HEDEF durumunda yazildi:
    x = [p_T; v_T], A (1a), Q_d = B Q B^T, H = [P_l 0], z = P_l p_o (6 ile esdeger: 0 = P_l (p_T - p_o) + r P_l nu),
    V = r_hat^- P_l, K = P H^T (H P H^T + V Sigma V^T)^+ (IV-C)."""
    p = dict(VARSAYILAN_R3, **(prm or {}))
    x = P = None; t_son = None; res = []
    for k in kareler:
        if x is not None:
            dt = max(0.0, k["t"] - t_son); t_son = k["t"]
            A = np.eye(6); A[:3, 3:] = dt * np.eye(3)
            B = np.vstack([0.5 * dt * dt * np.eye(3), dt * np.eye(3)])
            x = A @ x; P = A @ P @ A.T + B @ (p["q_ivme"] * np.eye(3)) @ B.T
        if k["box"] is not None:
            o, g, _ = yon_ve_aci(k, K)
            if x is None:
                x = np.concatenate([o + p["r0"] * g, np.zeros(3)])
                P = np.diag([p["P0_p"]] * 3 + [p["P0_v"]] * 3); t_son = k["t"]
            else:
                Pg = np.eye(3) - np.outer(g, g)
                H = np.hstack([Pg, np.zeros((3, 3))])
                r_hat = float(np.linalg.norm(x[:3] - o))
                V = r_hat * Pg
                x, P = _plkf_guncelle(x, P, H, Pg @ o, V @ (p["sigma2"] * np.eye(3)) @ V.T)
        if x is None:
            res.append((k["i"], k["t"], None, None, False)); continue
        res.append((k["i"], k["t"], dunya_to_govde(k, x[:3]), govde_kov(k, P[:3, :3]), k["box"] is not None))
    return res


# ============================================================ ONERILEN (canli EKF'in kendisi)
ONERILEN_KOLLARI = {
    "both": {"sensors": "both"},
    "sparse10": {"sensors": "both", "stereo_period_s": 1.0},
    "sparse20": {"sensors": "both", "stereo_period_s": 2.0},
    "stereo": {"sensors": "stereo"},
    "mono_init": {"sensors": "mono_init"},
}


def kos_onerilen(run_dir, T, K, kol="both", frames_csv=None):
    """filter_replay.run_filter ile (canli FusionWorldEstimator, ayni olcum olusturma). Ic parametreler kayittan."""
    import filter_replay
    T.CAMERA_FOV = math.degrees(2 * math.atan(K["w"] / (2 * K["fu"])))
    inp, W0 = filter_replay.build_inputs(run_dir, T, frames_csv=frames_csv)
    q = float(getattr(T, "FUSION_Q_PSD", 1.0))
    out = filter_replay.run_filter(T, inp, "world", 1, q, 0.0, 0.0, **ONERILEN_KOLLARI[kol])
    t2i = {round(x["t"], 6): k for k, x in enumerate(inp)}
    rows = list(csv.DictReader(open(frames_csv or os.path.join(run_dir, "replay_frames.csv"), encoding="utf-8")))
    res = []
    for t, err, sig in out:
        k = t2i[round(t, 6)]
        gt = inp[k]["gt"]
        res.append((int(rows[k]["i"]), t, np.asarray(gt) + np.asarray(err), np.diag(np.asarray(sig) ** 2), True))
    return res, W0


# ============================================================ OLCUTLER
def olcutler(res, kareler, ortak_i=None):
    """res: (i, t, est_body|None, P_body|None, olcum_kullanildi). ortak_i verilirse yalniz o kareler.
    3B RMSE, menzil RMSE, ileri/sag/asagi RMSE, ANEES (3 sd), %95 kapsama, kapsama orani."""
    gt = {k["i"]: k["gt_body"] for k in kareler}
    E, NE, RG = [], [], []
    n_toplam = len(ortak_i) if ortak_i is not None else len(kareler)
    for i, t, est, Pb, _ in res:
        if est is None or (ortak_i is not None and i not in ortak_i):
            continue
        e = np.asarray(est) - gt[i]; E.append(e)
        RG.append(np.linalg.norm(est) - np.linalg.norm(gt[i]))
        if Pb is not None:
            try:
                NE.append(float(e @ np.linalg.solve(np.asarray(Pb) + 1e-9 * np.eye(3), e)))
            except np.linalg.LinAlgError:
                pass
    if not E:
        return {"n": 0, "kapsama": 0.0}
    E = np.array(E); RG = np.array(RG); NE = np.array(NE) if NE else np.array([np.nan])
    return {"n": len(E), "kapsama": len(E) / max(1, n_toplam),
            "rmse3d": float(np.sqrt(np.mean(np.sum(E ** 2, 1)))), "menzil_rmse": float(np.sqrt(np.mean(RG ** 2))),
            "rmse_ileri": float(np.sqrt(np.mean(E[:, 0] ** 2))), "rmse_sag": float(np.sqrt(np.mean(E[:, 1] ** 2))),
            "rmse_asagi": float(np.sqrt(np.mean(E[:, 2] ** 2))), "anees": float(np.nanmean(NE)),
            "kapsama95": float(np.nanmean(NE < 7.815)), "menzil_yanlilik": float(np.mean(RG))}


RAKIPLER = {"R1_vrba2020": kos_r1, "R2_ning2024": kos_r2, "R3_li2023": kos_r3, "R4_derinlik": kos_r4,
            "KAHIN_W": kos_kahin_w}

# Esit butceli ayar uzaylari (gelistirme kumesinde; rakip_karsilastir.py --ayarla). Her rakip ~20-27 yapilandirma.
AYAR_UZAYI = {
    "R1_vrba2020": {"kov_sisirme": [1.0, 2.0, 4.0, 8.0], "sigma_v": [1.0, 3.0, 6.0], "yaricap_m": [0.45, 0.49, 0.53]},
    "R2_ning2024": {"sigma_v": [1e-3, 3e-3, 1e-2], "sigma_mu": [0.003, 0.01, 0.03], "l0": [0.5, 1.0, 1.5]},
    "R3_li2023": {"q_ivme": [0.04, 0.4, 4.0], "sigma2": [1e-5, 1e-4, 1e-3], "r0": [5.0, 8.0, 12.0]},
    "R4_derinlik": {"kov_sisirme": [1.0, 2.0, 4.0, 8.0], "sigma_v": [1.0, 3.0, 6.0], "olcek": [0.8, 1.0, 1.25]},
}
