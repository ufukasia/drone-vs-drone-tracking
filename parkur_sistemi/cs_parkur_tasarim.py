# -*- coding: utf-8 -*-
"""City Sample takip parkurlari: geometri uretimi + cati haritasiyla carpisma acikligi denetimi (simulatorsuz).

Her parkur: duzgun (koseleri yay ile yuvarlatilmis) 3B yol, sabit hiz (ivmelenme rampali), yogun `timed_path` dugumleri.
Denetim (cati haritasi `cati_haritasi.npz`, drone1 dogus NED, 0.5 m hucre):
  - HEDEF tupu: her ornek noktada yatay aciklik >= --hedef-pay (yuzey, ucus yuksekliginin en az --dikey-pay altinda olmali).
  - TAKIPCI kirisleri: takipci hedefi kose keserek izler; t anindaki hedef ile yol boyunca g metre gerideki hedef arasindaki
    dogru parcasi (g in --kiris-boylari) boyunca aciklik >= --takipci-pay. Bu ayni zamanda takipci -> hedef gorus hattidir.
  - Baslangic: takipci, hedefin --baslangic-boslugu m arkasinda ve 1 m yukarida (ayni yol uzerinde, geriye uzatilmis giris).
Cikti: <proje>/cs_parkurlar.json (run_parkur.py bunu otomatik yukler), <cikti-dizin>/cs_parkurlar_harita.png, denetim raporu.
Sinir: cati haritasi yalniz yuklu World Partition hucrelerini ve ustten gorunen yuzeyleri icerir; trafik/yaya yok.
Simulatorde isin tupu (simTestLineOfSightBetweenPoints) ve --survey ucusu AYRICA yapilir (cs_parkur_sim_dogrula.py).
"""
import argparse, json, math, os
import numpy as np
import cv2

PROJE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARITA = os.path.join(os.environ.get("DVD_DATA", "data"), "cati_haritasi.npz")


class Aciklik:
    """Irtifa duzeyine gore yatay aciklik (m) haritalari; tembel hesap, 1 m irtifa adimi."""
    def __init__(self, yol, dikey_pay):
        d = np.load(yol); z = d["z_ust"]
        self.h = np.where(np.isnan(z), 1e3, -z).astype(np.float32)        # yuzey yuksekligi (m, yukari +)
        self.x0, self.y0, self.c = float(d["x0"]), float(d["y0"]), float(d["hucre"])
        self.dp = dikey_pay; self._dt = {}

    def dt(self, irtifa):
        k = int(math.floor(irtifa))                                         # muhafazakar: asagi yuvarla
        if k not in self._dt:
            serbest = (self.h < (k - self.dp)).astype(np.uint8)
            serbest[0, :] = serbest[-1, :] = serbest[:, 0] = serbest[:, -1] = 0   # harita disi = engel
            self._dt[k] = cv2.distanceTransform(serbest, cv2.DIST_L2, 5) * self.c
        return self._dt[k]

    def deger(self, P):
        """P: (N,3) NED. Donus: her nokta icin yatay aciklik (m); harita disi 0."""
        P = np.atleast_2d(P); out = np.zeros(len(P))
        for n, (x, y, z) in enumerate(P):
            i = int(round((x - self.x0) / self.c)); j = int(round((y - self.y0) / self.c))
            if 0 <= i < self.h.shape[0] and 0 <= j < self.h.shape[1]:
                out[n] = self.dt(-z)[i, j]
        return out


def yuvarlat(noktalar, r, ds=0.25):
    """Kose noktalarini r yaricapli yaylarla birlestirip ds aralikli yogun 3B yol dondurur (z dogrusal)."""
    P = [np.array(p, float) for p in noktalar]; out = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u = b[:2] - a[:2]; w = c[:2] - b[:2]; lu, lw = np.linalg.norm(u), np.linalg.norm(w); u, w = u / lu, w / lw
        aci = math.acos(max(-1, min(1, float(u @ w))))
        if aci < 1e-3:
            out.append(b); continue
        t = min(r * math.tan(aci / 2), 0.45 * lu, 0.45 * lw); rr = t / math.tan(aci / 2)
        p1 = b[:2] - u * t; p2 = b[:2] + w * t
        sol = np.array([-u[1], u[0]]) * (1 if (u[0] * w[1] - u[1] * w[0]) > 0 else -1)
        mrk = p1 + sol * rr; a1 = math.atan2(*(p1 - mrk)[::-1]); a2 = math.atan2(*(p2 - mrk)[::-1])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        za, zb = b[2] - (b[2] - a[2]) * t / lu, b[2] + (c[2] - b[2]) * t / lw
        n = max(2, int(abs(da) * rr / ds))
        out.append(np.array([p1[0], p1[1], za]))
        for k in range(1, n):
            f = k / n; q = mrk + rr * np.array([math.cos(a1 + da * f), math.sin(a1 + da * f)])
            out.append(np.array([q[0], q[1], za + (zb - za) * f]))
        out.append(np.array([p2[0], p2[1], zb]))
    out.append(P[-1])
    # yeniden orneklendir (sabit ds)
    Q = np.array(out); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    s = np.arange(0, L[-1], ds)
    return np.stack([np.interp(s, L, Q[:, k]) for k in range(3)], 1), s


def zaman_profili(s, v, ivme=1.0):
    """Sabit hiz v, baslangicta ve sonda ivme rampasi. Donus: her s icin t."""
    L = s[-1]; sr = min(v * v / (2 * ivme), L / 2); t = np.zeros_like(s)
    for n, x in enumerate(s):
        if x < sr:
            t[n] = math.sqrt(2 * x / ivme)
        elif x > L - sr:
            tt = math.sqrt(2 * sr / ivme) + (L - 2 * sr) / v; t[n] = tt + (v - math.sqrt(max(0.0, v * v - 2 * ivme * (x - (L - sr))))) / ivme
        else:
            t[n] = math.sqrt(2 * sr / ivme) + (x - sr) / v
    return t


def hiz_profili(P, s, v, a_uzun=2.0, a_yan=2.5, duraklar=(), bekle_s=0.0):
    """Genel zaman parametrelemesi: v_maks(s) = min(v, sqrt(a_yan/egrilik)); duraklarda v=0 ve bekle_s kadar havada bekleme;
    ileri/geri gecisle |ivme| <= a_uzun. Donus: (t, s) dizileri (bekleme icin s sabit kalan ek nokta)."""
    ds = np.diff(s, prepend=s[0]); ds[0] = ds[1] if len(ds) > 1 else 1.0
    d1 = np.gradient(P[:, :2], s, axis=0); d2 = np.gradient(d1, s, axis=0)
    egr = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(1e-9, np.linalg.norm(d1, axis=1) ** 3)
    vm = np.minimum(v, np.sqrt(a_yan / np.maximum(egr, 1e-9)))
    dur = [int(np.argmin(np.abs(s - x))) for x in duraklar]
    vm[0] = vm[-1] = 0.0
    for i in dur:
        vm[i] = 0.0
    for i in range(1, len(s)):
        vm[i] = min(vm[i], math.sqrt(vm[i - 1] ** 2 + 2 * a_uzun * (s[i] - s[i - 1])))
    for i in range(len(s) - 2, -1, -1):
        vm[i] = min(vm[i], math.sqrt(vm[i + 1] ** 2 + 2 * a_uzun * (s[i + 1] - s[i])))
    t = [0.0]; ss = [s[0]]
    for i in range(1, len(s)):
        t.append(t[-1] + 2 * (s[i] - s[i - 1]) / max(1e-6, vm[i] + vm[i - 1])); ss.append(s[i])
        if i in dur and bekle_s > 0:
            t.append(t[-1] + bekle_s); ss.append(s[i])
    return np.array(t), np.array(ss)


def dalga(baslangic, bitis, genlik, periyot, eksen="yanal", ds=1.0):
    """Duz hat boyunca yanal (zikzak) ya da dikey sinus."""
    a, b = np.array(baslangic, float), np.array(bitis, float); L = np.linalg.norm(b[:2] - a[:2])
    u = (b - a) / np.linalg.norm(b - a); sag = np.array([-u[1], u[0], 0.0]) / max(1e-9, np.linalg.norm(u[:2]))
    pts = []
    for x in np.arange(0, L + 1e-6, ds):
        p = a + u * x; f = genlik * math.sin(2 * math.pi * x / periyot) * min(1.0, x / periyot, (L - x) / periyot)
        pts.append(p + (sag * f if eksen == "yanal" else np.array([0, 0, -f])))
    return pts


Z = -12.0     # ucus irtifasi (NED); yer ~ +1 m -> ~11 m AGL. Sokak lambasi/agac (< 10 m) altta kalir.
BULVAR_Y, KANYON_Y, CAD_X, GUNEY_X = 155.0, 74.0, 4.0, -126.0


def tanimlar():
    """(ad, aciklama, kose_noktalari, kose_yaricapi, hizlar, aile). Koordinatlar drone1 dogus NED (x kuzey, y dogu)."""
    T = []
    T.append(("B1_bulvar_duz", "Genis bulvar (aciklik ~18 m) boyunca duz ucus; acik arka plan + bina cepheleri.",
              [[-160, BULVAR_Y, Z], [160, BULVAR_Y, Z]], 0, (1.5, 3.0, 5.0), "duz"))
    T.append(("B2_bulvar_zikzak", "Bulvarda +-6 m yanal zikzak (periyot 60 m; 5 m/s'de yanal ivme ~1.6 m/s2): yanal manevra, gorus alani kenari.",
              dalga([-150, BULVAR_Y, Z], [150, BULVAR_Y, Z], 6.0, 60.0), 0, (1.5, 3.0, 5.0), "zikzak"))
    T.append(("B3_bulvar_irtifa", "Bulvarda +-4 m dikey dalga (periyot 40 m): dikey manevra, arka planin gokyuzu/bina arasinda degismesi.",
              dalga([-150, BULVAR_Y, Z - 2], [150, BULVAR_Y, Z - 2], 4.0, 40.0, "dikey"), 0, (1.5, 3.0), "irtifa"))
    T.append(("B4_bulvar_u_donus", "Bulvarda 120 m ileri, 9 m yaricapli U donusu, geri: hedefin yonu 180 derece degisir.",
              [[-120, BULVAR_Y - 8, Z], [20, BULVAR_Y - 8, Z], [20, BULVAR_Y + 8, Z], [-120, BULVAR_Y + 8, Z]], 8.0, (1.5, 3.0), "u_donus"))
    T.append(("K1_kanyon_duz", "Dar cadde kanyonu (aciklik ~7.5 m) boyunca duz: bina cephesi arka plani, dar koridor.",
              [[-150, KANYON_Y, Z], [150, KANYON_Y, Z]], 0, (1.5, 3.0), "kanyon"))
    T.append(("T1_kavsak_sag", "Kanyondan kuzeye, kavsakta saga (doguya) 90 derece donus, cadde boyunca: kose binasi gorusu kapatabilir.",
              [[-110, KANYON_Y, Z], [CAD_X, KANYON_Y, Z], [CAD_X, 145.0, Z]], 7.0, (1.5, 3.0), "kavsak"))
    T.append(("T2_blok_dongu", "Blok cevresinde dortgen dongu (4 x 90 derece donus, ~420 m): uzun sureli kesintisiz takip.",
              [[-100, KANYON_Y, Z], [CAD_X, KANYON_Y, Z], [CAD_X, BULVAR_Y, Z], [GUNEY_X, BULVAR_Y, Z], [GUNEY_X, KANYON_Y, Z], [-110, KANYON_Y, Z]],
              7.0, (1.5, 3.0), "dongu"))
    # --- ZOR aile (2 Aralik 2026): ayni carpisma paylari; genel hiz profili (a_uzun 2 m/s2, a_yan 2.5 m/s2)
    G = dict(a_uzun=2.0, a_yan=2.5)
    T.append(("Z1_kavsak_hizli", "Kavsakta 90 derece donus 5 m/s (yay yaricapi 12 m; donuste yanal ivme sinirli hiz).",
              [[-110, KANYON_Y, Z], [CAD_X, KANYON_Y, Z], [CAD_X, 145.0, Z]], 12.0, (5.0,), "zor_kavsak", G))
    T.append(("Z2_dongu_hizli", "Blok cevresi dongu 5 m/s (4 x 90 derece, yay yaricapi 12 m).",
              [[-100, KANYON_Y, Z], [CAD_X, KANYON_Y, Z], [CAD_X, BULVAR_Y, Z], [GUNEY_X, BULVAR_Y, Z], [GUNEY_X, KANYON_Y, Z], [-118, KANYON_Y, Z]],
              12.0, (5.0,), "zor_dongu", G))   # bitis takipci baslangicinin (-108) 10 m gerisinde: survey'de park halindeki takipciye carpmasin
    T.append(("Z3_dur_kalk", "Bulvarda dur-kalk: 5 m/s'ye 2 m/s2 ile hizlanip her 50 m'de tam durus ve 2 s havada bekleme.",
              [[-150, BULVAR_Y, Z], [150, BULVAR_Y, Z]], 0, (5.0,), "zor_dur_kalk", dict(G, duraklar=[50, 100, 150, 200, 250], bekle_s=2.0)))
    T.append(("Z4_zikzak_sert", "Bulvarda sert zikzak +-8 m, periyot 40 m (3 m/s'de yanal ivme ~1.8 m/s2).",
              dalga([-150, BULVAR_Y, Z], [150, BULVAR_Y, Z], 8.0, 40.0), 0, (3.0,), "zor_zikzak", G))
    T.append(("Z5_irtifa_sert", "Bulvarda 12 -> 22 -> 12 m irtifa degisimleri (her biri 30 m yolda) 3 m/s: arka plan bina/gokyuzu arasinda.",
              [[-150, BULVAR_Y, Z], [-100, BULVAR_Y, Z], [-70, BULVAR_Y, Z - 10], [-20, BULVAR_Y, Z - 10], [10, BULVAR_Y, Z], [60, BULVAR_Y, Z],
               [90, BULVAR_Y, Z - 10], [140, BULVAR_Y, Z - 10]], 0, (3.0,), "zor_irtifa", G))
    return T


def kirisler(P, s, boylar):
    """Her ornek i icin, yol boyunca g gerideki nokta ile P[i] arasindaki dogru parcalari (takipci kose keserse)."""
    out = []
    for g in boylar:
        j = np.searchsorted(s, s - g)
        for i in range(len(P)):
            if s[i] >= g:
                out.append((P[j[i]], P[i]))
    return out


def denetle(ac, P, s, a):
    hedef = ac.deger(P)
    km = []
    for p, q in kirisler(P[::4], s[::4], a.kiris_boylari):
        n = max(2, int(np.linalg.norm(q - p) / 0.5)); km.append(ac.deger(np.linspace(p, q, n)).min())
    km = np.array(km) if km else np.array([np.inf])
    return dict(hedef_min_aciklik_m=round(float(hedef.min()), 2), hedef_p05_m=round(float(np.percentile(hedef, 5)), 2),
                kiris_min_aciklik_m=round(float(km.min()), 2), kiris_p05_m=round(float(np.percentile(km, 5)), 2),
                hedef_ok=bool(hedef.min() >= a.hedef_pay), kiris_ok=bool(km.min() >= a.takipci_pay))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harita", default=HARITA); ap.add_argument("--cikti-dizin", default=os.path.join(PROJE, "parkur_sonuclari", "cs_parkur_tasarim"))
    ap.add_argument("--hedef-pay", type=float, default=5.0); ap.add_argument("--takipci-pay", type=float, default=3.5)
    ap.add_argument("--dikey-pay", type=float, default=2.0); ap.add_argument("--kiris-boylari", type=float, nargs="+", default=[4.0, 8.0, 12.0, 16.0])
    ap.add_argument("--baslangic-boslugu", type=float, default=8.0); ap.add_argument("--dedektor", default="cs_yolo26l_p2_hbb"); ap.add_argument("--imgsz", type=int, default=832); ap.add_argument("--dt", type=float, default=0.5)
    a = ap.parse_args(); os.makedirs(a.cikti_dizin, exist_ok=True)
    ac = Aciklik(a.harita, a.dikey_pay)
    parkurlar, rapor = {}, {}
    im = cv2.applyColorMap((np.clip(ac.dt(-Z) / 15, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    im[ac.dt(-Z) == 0] = (40, 40, 40)
    renk = [(0, 0, 255), (0, 128, 255), (255, 0, 255), (255, 255, 0), (0, 255, 0), (255, 0, 0), (255, 255, 255)]
    for k, tanim in enumerate(tanimlar()):
        ad, acik, kose, r, hizlar, aile = tanim[:6]; profil = tanim[6] if len(tanim) > 6 else None
        kose = [list(map(float, p)) for p in kose]
        # takipci baslangici icin giris: ilk dogrultu boyunca geriye a.baslangic_boslugu + 2 m uzat
        u = np.array(kose[1]) - np.array(kose[0]); u = u / np.linalg.norm(u)
        P, s = yuvarlat(kose, r) if r > 0 else yuvarlat(kose, 1.0)
        d = denetle(ac, P, s, a)
        f0 = np.array(kose[0]) - u * a.baslangic_boslugu + np.array([0, 0, -1.0])
        d["takipci_baslangic_aciklik_m"] = round(float(ac.deger(f0)[0]), 2)
        d["takipci_baslangic_ok"] = bool(d["takipci_baslangic_aciklik_m"] >= a.takipci_pay)
        d["uzunluk_m"] = round(float(s[-1]), 1)
        rapor[ad] = d
        for x, y, _ in P[::4]:
            i = int((x - ac.x0) / ac.c); j = int((y - ac.y0) / ac.c); cv2.circle(im, (j, i), 1, renk[k % len(renk)], -1)
        i = int((kose[0][0] - ac.x0) / ac.c); j = int((kose[0][1] - ac.y0) / ac.c); cv2.circle(im, (j, i), 4, renk[k % len(renk)], 2)
        for v in hizlar:
            if profil:
                t, sp = hiz_profili(P, s, v, **profil); T = np.arange(0, t[-1], a.dt); T = np.r_[T, t[-1]]
                sT = np.interp(T, t, sp); Q = np.stack([np.interp(sT, s, P[:, m]) for m in range(3)], 1)
            else:
                t = zaman_profili(s, v); T = np.arange(0, t[-1], a.dt); T = np.r_[T, t[-1]]
                Q = np.stack([np.interp(T, t, P[:, m]) for m in range(3)], 1)
            yaw0 = math.degrees(math.atan2(u[1], u[0]))
            pid = f"cs_{ad}_v{str(v).replace('.', '')}"
            parkurlar[pid] = {
                "description": f"[City Sample] {acik} Hedef hizi {v} m/s.",
                "status": "tasarim_cati_haritasi_denetimli" if (d["hedef_ok"] and d["kiris_ok"] and d["takipci_baslangic_ok"]) else "TASARIM_DENETIMI_GECMEDI",
                "ortam": "city_sample", "aile": aile, "hedef_hizi_mps": v, "zorluk": ("zor" if profil else "temel"), "hiz_profili": profil,
                "dedektor": a.dedektor, "yolo_imgsz": a.imgsz,
                "route_type": "timed_path", "camera_calibration": "simulator_projection", "yaw_follows_velocity": True,
                "runtime_parameters": {"DETECTION_TIMEOUT": 0.8, "TRACK_TIMEOUT_SEC": 1.2},
                "coordinate_frame": "drone1 spawn NED; all positions share this one map origin",
                "duration_s": round(float(T[-1]), 3), "safe_distance_m": 6.0, "speed_limit_mps": round(v * 1.3 + 0.5, 2),
                "max_path_error_m": 3.0, "target_yaw_deg": round(yaw0, 2), "follower_yaw_deg": round(yaw0, 2),
                "follower_start": [round(float(x), 3) for x in f0],
                "aciklik_denetimi": d,
                "nodes": [{"t_s": round(float(tt), 3), "position": [round(float(x), 3) for x in q]} for tt, q in zip(T, Q)],
            }
    im = cv2.resize(im[::-1].copy(), (920, 920), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(a.cikti_dizin, "cs_parkurlar_harita.png"), im)
    json.dump({"schema_version": 1, "uretici": "parkur_sistemi/cs_parkur_tasarim.py", "harita": a.harita,
               "paylar": dict(hedef=a.hedef_pay, takipci=a.takipci_pay, dikey=a.dikey_pay, kiris_boylari=a.kiris_boylari),
               "parkurlar": parkurlar}, open(os.path.join(PROJE, "cs_parkurlar.json"), "w"), indent=1)
    json.dump(rapor, open(os.path.join(a.cikti_dizin, "aciklik_raporu.json"), "w"), indent=1)
    for ad, d in rapor.items():
        print(f"{ad:22s} L={d['uzunluk_m']:6.1f} m  hedef min {d['hedef_min_aciklik_m']:5.2f} (p05 {d['hedef_p05_m']:5.2f})  "
              f"kiris min {d['kiris_min_aciklik_m']:5.2f}  takipci bas {d['takipci_baslangic_aciklik_m']:5.2f}  "
              f"{'OK' if d['hedef_ok'] and d['kiris_ok'] and d['takipci_baslangic_ok'] else 'GECMEDI'}")
    print(f"{len(parkurlar)} parkur -> cs_parkurlar.json")


if __name__ == "__main__":
    main()
