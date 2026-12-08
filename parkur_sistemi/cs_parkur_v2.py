# -*- coding: utf-8 -*-
"""City Sample DEGERLENDIRME SETI v2 (kullanici onayi 2 Aralik 2026): D1-D10 davranis aileleri x L1-L4 zorluk x 5 tekrar.

Aileler (eski CityEnviron setinin davranislari; zorluk fiziksel buyuklukle tanimli, a = ivme siniri m/s2):
  D1 duz seyir (yon + hiz)           L: 1.5 / 3 / 5 / 7 m/s; yonler: bulvar K, bulvar G, cadde (x=-126) B, bulvar K
  D2 hiz patlamasi / ani fren        L: 3 -> {5,7,9,11} m/s, a {2,3,4,5}, ani fren
  D3 ani yanal kacis                 L: ileri 3 m/s, +-8 m yanal adim, yanal hiz {2,3,4,5}, a {2,3,4,5}
  D4 zikzak                          L: 5 m/s, +-6 m, yanal ivme {2,3,4,5} (periyot buna gore)
  D5 ani dikey (dalis/tirmanis)      L: ileri 3 m/s, +-6 m, dikey hiz {1.5,2.5,3.5,4.5}, a {2,3,4,5}
  D6 havada asili kalma + ani kalkis L: 8/6 s bekleme, kalkis hizi {3,4,5,6}, a {2,3,4,5}; ileri / capraz / yukari-ileri
  D7 geri gelme                      L: 50 m uzaklas, dur, takipciye dogru {2,4,6} m/s 40 m; L4: 4 m/s geri + 4 m alcalarak altindan gec
  D8 tirmanis / alcalma / tepe       L1 tirmanis 12->24, L2 alcalma 24->12, L3 tepe 12->26->12, L4 dik tepe 4 m/s
  D9 kavsak donusu                   L: {2,3,4,5} m/s, yay {6,8,10,12} m
  D9O kosede ortulme (GOZETIMLI)     L1/L2: takipci 20/24 m geriden, hedef bina kosesine 4 m kalarak doner (3/4 m/s)
  D10 kombine                        L: D2+D3+D5+D6 ayni duzeyde art arda
Tekrar: her parkur 5 kez; tohumla takipci baslangici (bosluk 8+-1 m, yanal +-1 m, dikey -1+-0.5 m) degisir, hedef rotasi ayni.
Denetim (cati haritasi): hedef acikligi >= 5 m (D9O 4 m, isaretli), takipci kirisleri (4-16 m) >= 3.5 m, takipci baslangicinin 30 m
arkasina geri cekilme bolgesi >= 3.5 m (D7 40 m, digerleri 10 m). D9O'da kiris engeli BEKLENIR (ortulme uzunlugu raporlanir).
Cikti: <proje>/cs_parkurlar_v2.json (run_parkur.py yukler), parkur_sonuclari/cs_parkur_v2/{denetim.json, harita.png}
"""
import argparse, json, math, os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cs_parkur_tasarim import Aciklik, yuvarlat, hiz_profili, HARITA, PROJE  # noqa: E402

BUL_Y, KAN_Y, CAD_X, GUN_X = 155.0, 74.0, 4.0, -126.0
Z0 = -12.0
DT = 0.2
A = [2.0, 3.0, 4.0, 5.0]


# ---------------------------------------------------------------- yorunge ureticileri
def nokta_kutle(P0, yaw_deg, prog, a_max, dt=0.02):
    """prog: [(sure_s, (v_ileri, v_sag, v_asagi))] yerel hiz komutlari; ivme vektor normu <= a_max. Donus: T, P (dunya NED)."""
    y = math.radians(yaw_deg); f = np.array([math.cos(y), math.sin(y), 0.0]); r = np.array([-math.sin(y), math.cos(y), 0.0])
    d = np.array([0.0, 0.0, 1.0]); p = np.array(P0, float); v = np.zeros(3); t = 0.0; T = [0.0]; P = [p.copy()]
    for sure, (vf, vr, vd) in prog:
        hedef = vf * f + vr * r + vd * d
        for _ in range(int(round(sure / dt))):
            dv = hedef - v; n = np.linalg.norm(dv); lim = a_max * dt
            v = v + (dv if n <= lim else dv * lim / n); p = p + v * dt; t += dt; T.append(t); P.append(p.copy())
    return np.array(T), np.array(P)


def ornekle(T, P, dt=DT):
    Tn = np.r_[np.arange(0, T[-1] - 0.05, dt), T[-1]]          # son ornek bir onceki ile cakismasin (dt ~ 0 -> sonsuz hiz)
    return Tn, np.stack([np.interp(Tn, T, P[:, k]) for k in range(3)], 1)


def geometrik(kose, r, v, a_yan, a_uzun=2.0):
    P, s = yuvarlat(kose, r) if r > 0 else yuvarlat(kose, 1.0)
    t, sp = hiz_profili(P, s, v, a_uzun=a_uzun, a_yan=a_yan)
    Tn = np.r_[np.arange(0, t[-1] - 0.05, DT), t[-1]]; sT = np.interp(Tn, t, sp)
    return Tn, np.stack([np.interp(sT, s, P[:, m]) for m in range(3)], 1)


def zikzak(P0, yaw_deg, v, A_m, a_yan, L):
    w = math.sqrt(a_yan / A_m)                        # yanal ivme = A w^2
    y = math.radians(yaw_deg); f = np.array([math.cos(y), math.sin(y), 0.0]); r = np.array([-math.sin(y), math.cos(y), 0.0])
    # yumusak giris/cikis: 2 s ivmelenme (a 2) + genlik zarfi
    t_hiz = v / 2.0; T = np.arange(0, L / v + 2 * t_hiz + 4, 0.02); P = []
    s = 0.0; vv = 0.0
    for t in T:
        kalan = L - s
        vv = min(v, vv + 2.0 * 0.02, math.sqrt(max(0.0, 2 * 2.0 * kalan)))
        s += vv * 0.02
        zarf = min(1.0, s / 30.0, max(0.0, kalan) / 30.0)
        P.append(np.array(P0) + s * f + A_m * zarf * math.sin(w * t) * r)
    return T, np.array(P)


# ---------------------------------------------------------------- parkur tanimlari
def tanimlar():
    T = []                                            # (ad, aile, duzey, aciklama, uretici, baslangic_yaw, ozel)
    bas_K = [-180.0, BUL_Y, Z0]; bas_G = [185.0, BUL_Y - 4, Z0]
    # D1
    hiz = [1.5, 3.0, 5.0, 7.0]
    yon = [("bulvar K", bas_K, 0.0, 220), ("bulvar G", bas_G, 180.0, 320), ("cadde B (x=-126)", [GUN_X, 150.0, Z0], -90.0, 240), ("bulvar K", bas_K, 0.0, 330)]
    for k in range(4):
        ad, P0, yw, L = yon[k]
        T.append((f"D1_duz_L{k+1}", "D1", k + 1, f"Duz seyir {hiz[k]} m/s, {ad} ({L} m).",
                  lambda P0=P0, yw=yw, L=L, v=hiz[k]: nokta_kutle(P0, yw, [(L / v, (v, 0, 0)), (v / 2.0 + 3, (0, 0, 0))], 2.0), yw, {}))
    # D2 hiz patlamasi / ani fren
    for k in range(4):
        vp, a = [5, 7, 9, 11][k], A[k]
        prog = [(10, (3, 0, 0)), (6, (vp, 0, 0)), (6, (2, 0, 0)), (5, (vp, 0, 0)), (6, (0, 0, 0))]
        T.append((f"D2_hiz_patlama_L{k+1}", "D2", k + 1, f"3 m/s seyir -> {vp} m/s'ye {a} m/s2 ile patlama -> 2 m/s'ye ani fren -> tekrar {vp} -> dur.",
                  lambda prog=prog, a=a: nokta_kutle(bas_K, 0.0, prog, a), 0.0, {}))
    # D3 ani yanal kacis
    for k in range(4):
        vl, a = [2, 3, 4, 5][k], A[k]; t8 = 8.0 / vl
        prog = [(8, (3, 0, 0)), (t8, (3, vl, 0)), (6, (3, 0, 0)), (2 * t8, (3, -vl, 0)), (6, (3, 0, 0)), (t8, (3, vl, 0)), (6, (3, 0, 0)), (3, (0, 0, 0))]
        T.append((f"D3_yanal_kacis_L{k+1}", "D3", k + 1, f"Ileri 3 m/s; +8 / -8 / 0 m ani yanal adimlar, yanal hiz {vl} m/s, ivme {a} m/s2.",
                  lambda prog=prog, a=a: nokta_kutle(bas_K, 0.0, prog, a), 0.0, {}))
    # D4 zikzak
    for k in range(4):
        a = A[k]
        T.append((f"D4_zikzak_L{k+1}", "D4", k + 1, f"5 m/s'de +-6 m zikzak, yanal ivme {a} m/s2 (periyot {2*math.pi*5*math.sqrt(6/a):.0f} m).",
                  lambda a=a: zikzak(bas_K, 0.0, 5.0, 6.0, a, 340.0), 0.0, {}))
    # D5 ani dikey
    for k in range(4):
        vz, a = [1.5, 2.5, 3.5, 4.5][k], A[k]; t6 = 6.0 / vz; P0 = [-180.0, BUL_Y, -14.0]
        prog = [(8, (3, 0, 0)), (t6, (3, 0, -vz)), (5, (3, 0, 0)), (t6, (3, 0, vz)), (5, (3, 0, 0)), (t6, (3, 0, -vz)), (5, (3, 0, 0)), (t6, (3, 0, vz)), (5, (3, 0, 0)), (3, (0, 0, 0))]
        T.append((f"D5_dikey_L{k+1}", "D5", k + 1, f"Ileri 3 m/s; 14 <-> 20 m ani tirmanis/dalis, dikey hiz {vz} m/s, ivme {a} m/s2.",
                  lambda prog=prog, a=a, P0=P0: nokta_kutle(P0, 0.0, prog, a), 0.0, {}))
    # D6 asili kalma + ani kalkis
    for k in range(4):
        vk, a = [3, 4, 5, 6][k], A[k]; d = 30.0 / vk
        prog = [(8, (0, 0, 0)), (d, (vk, 0, 0)), (6, (0, 0, 0)), (d, (vk * 0.9, vk * 0.35, 0)), (6, (0, 0, 0)), (d, (vk * 0.9, -vk * 0.35, 0)), (6, (0, 0, 0)),
                (d * 0.6, (vk * 0.8, 0, -vk * 0.5)), (6, (0, 0, 0)), (d * 0.6, (vk * 0.8, 0, vk * 0.5)), (4, (0, 0, 0))]
        T.append((f"D6_asili_kalkis_L{k+1}", "D6", k + 1, f"Havada asili kalma (6-8 s) ve {vk} m/s'ye {a} m/s2 ile ani kalkis: ileri, sag-capraz, sol-capraz, yukari, asagi.",
                  lambda prog=prog, a=a: nokta_kutle([-150.0, BUL_Y, Z0], 0.0, prog, a), 0.0, {}))
    # D7 geri gelme
    for k in range(4):
        vb = [2, 4, 6, 4][k]; a = [2, 3, 4, 3][k]
        geri = (40.0 / vb, (-vb, 0, 4.0 / (40.0 / vb) if k == 3 else 0.0))
        prog = [(50.0 / 4 + 2, (4, 0, 0)), (2, (0, 0, 0)), geri, (4, (0, 0, 0))]
        ack = f"4 m/s ile 50 m uzaklas, dur, takipciye dogru {vb} m/s ile 40 m geri gel" + (" ve 4 m alcalarak altindan gec." if k == 3 else ".")
        T.append((f"D7_geri_gelme_L{k+1}", "D7", k + 1, ack, lambda prog=prog, a=a: nokta_kutle([-130.0, BUL_Y, Z0], 0.0, prog, a), 0.0, {"geri_cekilme_m": 40.0}))
    # D8 tirmanis / alcalma / tepe
    d8 = [("tirmanis 12->24 m (60 m yolda)", [-180, BUL_Y, -12.0], [(10, (3, 0, 0)), (20, (3, 0, -0.6)), (10, (3, 0, 0)), (3, (0, 0, 0))], 2.0),
          ("alcalma 24->12 m (60 m yolda)", [-180, BUL_Y, -24.0], [(10, (3, 0, 0)), (20, (3, 0, 0.6)), (10, (3, 0, 0)), (3, (0, 0, 0))], 2.0),
          ("tepe 12->26->12 m (80 m yolda)", [-180, BUL_Y, -12.0], [(10, (3, 0, 0)), (13.3, (3, 0, -1.05)), (13.3, (3, 0, 1.05)), (10, (3, 0, 0)), (3, (0, 0, 0))], 2.0),
          ("dik tepe 12->28->12 m, 4 m/s (50 m yolda)", [-180, BUL_Y, -12.0], [(8, (4, 0, 0)), (6.25, (4, 0, -2.56)), (6.25, (4, 0, 2.56)), (8, (4, 0, 0)), (3, (0, 0, 0))], 3.0)]
    for k, (ack, P0, prog, a) in enumerate(d8):
        T.append((f"D8_irtifa_L{k+1}", "D8", k + 1, f"Irtifa: {ack}.", lambda P0=P0, prog=prog, a=a: nokta_kutle(P0, 0.0, prog, a), 0.0, {}))
    # D9 kavsak donusu (kanyon kuzey -> x=4 dogu)
    for k in range(4):
        v, r, ay = [2, 3, 4, 5][k], [6, 8, 10, 12][k], [1.5, 2.0, 2.5, 3.0][k]
        kose = [[-110, KAN_Y, Z0], [CAD_X, KAN_Y, Z0], [CAD_X, 145.0, Z0]]
        T.append((f"D9_kavsak_L{k+1}", "D9", k + 1, f"Kavsakta 90 derece saga donus {v} m/s, yay {r} m (yanal ivme <= {ay}).",
                  lambda kose=kose, v=v, r=r, ay=ay: geometrik(kose, r, v, ay), 0.0, {}))
    # D9O kosede ortulme (gozetimli): kanyon guney -> x=-126 bati, hedef ic koseye 4 m
    for k in range(2):
        v, bos = [3.0, 4.0][k], [20.0, 24.0][k]; o = 4.0
        kose = [[-40, KAN_Y - o, Z0], [GUN_X + o, KAN_Y - o, Z0], [GUN_X + o, 10, Z0]]
        T.append((f"D9O_kose_ortulme_L{k+1}", "D9O", k + 1, f"GOZETIMLI: takipci {bos:.0f} m geriden; hedef {v} m/s ile bina kosesine 4 m kalarak doner -> kisa sureli ortulme.",
                  lambda kose=kose, v=v: geometrik(kose, 4.0, v, 2.0), 180.0, {"baslangic_boslugu": bos, "gozetimli": True, "hedef_pay": 4.0}))
    # D10 kombine
    for k in range(4):
        vp, vl, vz, a = [5, 7, 9, 11][k], [2, 3, 4, 5][k], [1.5, 2.5, 3.5, 4.5][k], A[k]
        prog = [(6, (3, 0, 0)), (4, (vp, 0, 0)), (4, (2, 0, 0)), (6.0 / vl, (2, vl, 0)), (3, (2, 0, 0)), (5.0 / vz, (2, 0, -vz)), (6, (0, 0, 0)),
                (4, (vp * 0.6, 0, 0)), (6.0 / vl, (2, -vl, 0)), (5.0 / vz, (2, 0, vz)), (5, (0, 0, 0))]
        T.append((f"D10_kombine_L{k+1}", "D10", k + 1, f"Kombine L{k+1}: hiz patlamasi ({vp} m/s), yanal adim ({vl} m/s), tirmanis ({vz} m/s), asili kalma, kalkis, ters adimlar.",
                  lambda prog=prog, a=a: nokta_kutle(bas_K, 0.0, prog, a), 0.0, {}))
    return T


# ---------------------------------------------------------------- denetim
def kiris_denetim(ac, P, gb=(4.0, 8.0, 12.0, 16.0)):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    mn, engel = np.inf, 0.0
    for g in gb:
        j = np.searchsorted(s, s - g)
        for i in range(0, len(P), 3):
            if s[i] < g:
                continue
            seg = np.linspace(P[j[i]], P[i], max(2, int(g / 0.5))); c = ac.deger(seg).min(); mn = min(mn, c)
            if c <= 0.01:
                engel += s[min(i + 3, len(s) - 1)] - s[i]
    return mn, engel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekrar", type=int, default=5); ap.add_argument("--tohum", type=int, default=20261202)
    ap.add_argument("--hedef-pay", type=float, default=5.0); ap.add_argument("--takipci-pay", type=float, default=3.5)
    ap.add_argument("--dedektor", default="cs_yolo26l_p2_hbb"); ap.add_argument("--imgsz", type=int, default=832)
    a = ap.parse_args()
    od = os.path.join(PROJE, "parkur_sonuclari", "cs_parkur_v2"); os.makedirs(od, exist_ok=True)
    ac = Aciklik(HARITA, 2.0); rng = np.random.default_rng(a.tohum)
    parkurlar, rapor = {}, {}
    im = cv2.applyColorMap((np.clip(ac.dt(12) / 15, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS); im[ac.dt(12) == 0] = (40, 40, 40)
    for ad, aile, duzey, ack, uret, yaw0, ozel in tanimlar():
        T, P = uret(); Tn, Q = ornekle(T, P)
        v = np.linalg.norm(np.gradient(Q, Tn, axis=0), axis=1); acc = np.linalg.norm(np.gradient(np.gradient(Q, Tn, axis=0), Tn, axis=0), axis=1)
        hp = ozel.get("hedef_pay", a.hedef_pay)
        h = ac.deger(Q); kmin, kengel = kiris_denetim(ac, Q, (4.0, 8.0, 12.0, 16.0, 20.0, 24.0) if ozel.get("gozetimli") else (4.0, 8.0, 12.0, 16.0))
        d0 = Q[min(len(Q) - 1, 5)] - Q[0]; ileri = d0 / max(1e-6, np.linalg.norm(d0)) if np.linalg.norm(d0[:2]) > 0.2 else np.array([math.cos(math.radians(yaw0)), math.sin(math.radians(yaw0)), 0])
        ileri[2] = 0; ileri /= max(1e-9, np.linalg.norm(ileri)); sag = np.array([-ileri[1], ileri[0], 0.0])
        geri_m = ozel.get("geri_cekilme_m", 10.0); bos0 = ozel.get("baslangic_boslugu", 8.0)
        f_nom = Q[0] - ileri * bos0 + np.array([0, 0, -1.0])
        geri_bolge = ac.deger(np.linspace(f_nom, f_nom - ileri * geri_m, 40)).min()
        ok = bool(h.min() >= hp and (ozel.get("gozetimli") or kmin >= a.takipci_pay) and geri_bolge >= a.takipci_pay and ac.deger(f_nom)[0] >= a.takipci_pay)
        rapor[ad] = dict(aile=aile, duzey=duzey, sure_s=round(float(Tn[-1]), 1), yol_m=round(float(np.sum(np.linalg.norm(np.diff(Q, axis=0), axis=1))), 1),
                         maks_hiz=round(float(v.max()), 2), ivme_p99=round(float(np.percentile(acc, 99)), 2), irtifa_aralik=[round(float(-Q[:, 2].max()), 1), round(float(-Q[:, 2].min()), 1)],
                         hedef_min_aciklik=round(float(h.min()), 2), hedef_pay=hp, kiris_min_aciklik=round(float(kmin), 2), kiris_engelli_yol_m=round(float(kengel), 1),
                         geri_bolge_min_aciklik=round(float(geri_bolge), 2), gozetimli=bool(ozel.get("gozetimli", False)), ok=ok)
        renk = tuple(int(c) for c in cv2.applyColorMap(np.uint8([[int(255 * (int(aile[1:].rstrip('O')) - 1) / 9)]]), cv2.COLORMAP_HSV)[0, 0])
        for x, y, _ in Q[::5]:
            i = int((x - ac.x0) / ac.c); j = int((y - ac.y0) / ac.c)
            if 0 <= i < im.shape[0] and 0 <= j < im.shape[1]:
                im[max(0, i - 1):i + 2, max(0, j - 1):j + 2] = renk
        for t_no in range(1, a.tekrar + 1):
            bos = bos0 + float(rng.uniform(-1, 1)); yan = float(rng.uniform(-1, 1)); dik = -1.0 + float(rng.uniform(-0.5, 0.5))
            f0 = Q[0] - ileri * bos + sag * yan + np.array([0, 0, dik])
            yaw_bas = math.degrees(math.atan2(ileri[1], ileri[0]))
            parkurlar[f"cs2_{ad}_t{t_no}"] = {
                "description": f"[City Sample v2] {ack} Tekrar {t_no}/{a.tekrar}.", "ortam": "city_sample", "set": "v2",
                "aile": aile, "duzey": duzey, "tekrar": t_no, "gozetimli": bool(ozel.get("gozetimli", False)),
                "status": "tasarim_cati_haritasi_denetimli" if ok else "TASARIM_DENETIMI_GECMEDI",
                "dedektor": a.dedektor, "yolo_imgsz": a.imgsz, "route_type": "timed_path", "camera_calibration": "simulator_projection",
                "yaw_follows_velocity": True, "runtime_parameters": {"DETECTION_TIMEOUT": 0.8, "TRACK_TIMEOUT_SEC": 1.2},
                "coordinate_frame": "drone1 spawn NED; all positions share this one map origin",
                "duration_s": round(float(Tn[-1]), 3), "safe_distance_m": 6.0, "speed_limit_mps": round(float(v.max()) * 1.3 + 1.0, 2),
                "max_path_error_m": round(max(4.0, min(8.0, float(h.min()) - 6.0)), 2),   # hedef denetleyicisi sert ivmede 3-4 m geride kalir; binaya >= 6 m pay
                "target_yaw_deg": round(yaw_bas, 2), "follower_yaw_deg": round(yaw_bas, 2),
                "follower_start": [round(float(x), 3) for x in f0], "tekrar_bozulmasi": {"bosluk_m": round(bos, 3), "yanal_m": round(yan, 3), "dikey_m": round(dik, 3)},
                "aciklik_denetimi": rapor[ad], "nodes": [{"t_s": round(float(tt), 3), "position": [round(float(x), 3) for x in q]} for tt, q in zip(Tn, Q)]}
    cv2.imwrite(os.path.join(od, "harita.png"), cv2.resize(im[::-1].copy(), (920, 920), interpolation=cv2.INTER_NEAREST))
    json.dump({"schema_version": 1, "uretici": "parkur_sistemi/cs_parkur_v2.py", "tohum": a.tohum, "tekrar": a.tekrar, "parkurlar": parkurlar},
              open(os.path.join(PROJE, "cs_parkurlar_v2.json"), "w"))
    json.dump(rapor, open(os.path.join(od, "denetim.json"), "w"), indent=1)
    for ad, d in rapor.items():
        print(f"{ad:24s} {d['sure_s']:6.1f} s {d['yol_m']:6.1f} m vmax {d['maks_hiz']:5.2f} a99 {d['ivme_p99']:4.2f} irtifa {d['irtifa_aralik']} "
              f"hedef {d['hedef_min_aciklik']:5.2f} kiris {d['kiris_min_aciklik']:5.2f} (engel {d['kiris_engelli_yol_m']} m) geri {d['geri_bolge_min_aciklik']:5.2f} "
              f"{'OK' if d['ok'] else 'GECMEDI'}{' GOZETIMLI' if d['gozetimli'] else ''}")
    print(len(rapor), "parkur,", len(parkurlar), "tekrar varyanti -> cs_parkurlar_v2.json")


if __name__ == "__main__":
    main()
