# -*- coding: utf-8 -*-
"""IKINCI HARITA (Big_City_LVL, 07.12.2026): City Sample v2 setinin 40 hedef rotasi HIC DEGISTIRILMEDEN (ayni dugumler: hiz, ivme,
sure, takipci baslangic bozulmasi) kati donusumle (yatay donme + oteleme + sabit irtifa kaymasi) Big City'ye tasinir.
Yerlesim sonuclara bakilmadan, yalniz cati haritasindan secilir: her geometri icin (yon, konum) izgarasinda v2 denetiminin
AYNI esikleri (hedef >= 5 m, takipci kirisi >= 3.5 m, geri cekilme bolgesi >= 3.5 m) saglanir ve en buyuk pay secilir.
Irtifa: Small City'de rota tabani 12 m (zemin ~1 m); Big City'de genis koridor yukseltilmis otoyolun ustu (tabliye ~10 m),
bu yuzden tum rotalar --z-kayma (varsayilan -10 m) ile tabliyenin ~12 m ustune alinir.
Cikti: <proje>/cs_parkurlar_bc.json (kimlik bc2_...; run_parkur.py yukler), parkur_sonuclari/cs_parkur_bc/{denetim.json, harita.png}
Kullanim: .venv/bin/python parkur_sistemi/cs_parkur_bc.py
"""
import argparse, json, math, os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cs_parkur_tasarim import Aciklik, PROJE  # noqa: E402
from cs_parkur_v2 import kiris_denetim  # noqa: E402

HARITA_BC = os.path.join(os.environ.get("DVD_DATA", "data"), "cati_haritasi_bigcity.npz")


def donustur(P, piv, th, t, dz):
    c, s = math.cos(th), math.sin(th); R = np.array([[c, -s], [s, c]])
    Q = np.array(P, float).copy(); Q[:, :2] = (Q[:, :2] - piv) @ R.T + t; Q[:, 2] += dz
    return Q


def denetle(ac, Q, F, yaw, ozel_geri, hp, tp, gozetimli=False):
    """v2 main() ile ayni olcutler. Q: hedef dugumleri, F: takipci baslangici (t1..t5), yaw: baslangic yonu (rad)."""
    h = ac.deger(Q); kmin, kengel = kiris_denetim(ac, Q)
    ileri = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    f_nom = Q[0] - ileri * 8.0 + np.array([0, 0, -1.0])
    geri = ac.deger(np.linspace(f_nom, f_nom - ileri * ozel_geri, 40)).min()
    fmin = min(ac.deger(np.vstack([f, f - ileri * ozel_geri])).min() for f in F)
    pay = min(h.min() - hp, kmin - tp, geri - tp, fmin - tp)
    return pay, dict(hedef_min_aciklik=round(float(h.min()), 2), kiris_min_aciklik=round(float(kmin), 2), kiris_engelli_yol_m=round(float(kengel), 1),
                     geri_bolge_min_aciklik=round(float(geri), 2), takipci_baslangic_min_aciklik=round(float(fmin), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z-kayma", type=float, default=-10.0); ap.add_argument("--hedef-pay", type=float, default=5.0); ap.add_argument("--takipci-pay", type=float, default=3.5)
    ap.add_argument("--dikey-pay", type=float, default=10.0, help="rota altindaki yuzeye en az dusey bosluk (Small City: ~11 m)"); ap.add_argument("--d4-uzunluk", type=float, default=160.0); ap.add_argument("--izgara", type=float, default=6.0); ap.add_argument("--aci-adim", type=float, default=2.0)
    a = ap.parse_args()
    V2 = json.load(open(os.path.join(PROJE, "cs_parkurlar_v2.json")))["parkurlar"]
    ac = Aciklik(HARITA_BC, a.dikey_pay); od = os.path.join(PROJE, "parkur_sonuclari", "cs_parkur_bc"); os.makedirs(od, exist_ok=True)
    geo = sorted({k.rsplit("_t", 1)[0] for k, r in V2.items() if not r.get("gozetimli")}, key=lambda g: (int(g.split("_")[1][1:]), g))
    lim = abs(ac.x0) - 5
    parkurlar, rapor = {}, {}; ACLAR = {a.dikey_pay: ac}
    im = cv2.applyColorMap((np.clip(ac.dt(22) / 15, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS); im[ac.dt(22) == 0] = (40, 40, 40)
    for g in geo:
        T = [V2[f"{g}_t{i}"] for i in range(1, 6)]; r0 = T[0]
        P = np.array([n["position"] for n in r0["nodes"]], float); F = np.array([t["follower_start"] for t in T], float); Tn = [n["t_s"] for n in r0["nodes"]]
        if r0["aile"] == "D4" and a.d4_uzunluk > 0:        # zikzak: ayni tanim (5 m/s, +-6 m, yanal ivme A[k]); yalniz yol uzunlugu 340 -> d4_uzunluk (koridor boyu)
            from cs_parkur_v2 import zikzak, ornekle, A as A_V2
            Tz, Pz = zikzak(P[0].tolist(), 0.0, 5.0, 6.0, A_V2[r0["duzey"] - 1], a.d4_uzunluk); Tn, P = ornekle(Tz, Pz); Tn = [round(float(x), 3) for x in Tn]
            assert np.linalg.norm(P[:40] - np.array([n["position"] for n in r0["nodes"]][:40])) < 0.05, "D4 yeniden uretimi v2 ile ayni baslamiyor"
        yaw0 = math.radians(r0["follower_yaw_deg"]); piv = P[0, :2].copy(); geri_m = 40.0 if r0["aile"] == "D7" else 10.0
        # kaba arama: seyrek dugumler, rotanin en dusuk irtifasindaki aciklik haritasi (muhafazakar)
        alt_min = -(P[:, 2].max() + a.z_kayma) - (1.0 if r0["aile"] == "D7" else 0.0)
        Ps = P[::4, :2] - piv; en_iyi = None; dp_kul = a.dikey_pay
        for dp_kul in [a.dikey_pay] + [d_ for d_ in (8.0, 6.0) if d_ < a.dikey_pay]:      # sigmayan geometri icin dusey pay kademeli dusurulur (raporlanir)
            ac = ACLAR.setdefault(dp_kul, Aciklik(HARITA_BC, dp_kul)); dt = ac.dt(alt_min)
            ileri0 = np.array([math.cos(yaw0), math.sin(yaw0)]); ek = np.array([-(9.0 + geri_m) * ileri0, -9.0 * ileri0])      # takipci + geri bolge
            adaylar = []
            for th in np.radians(np.arange(0, 360, a.aci_adim)):
                c, s = math.cos(th), math.sin(th); R = np.array([[c, -s], [s, c]]); L = np.vstack([Ps, ek]) @ R.T
                mn, mx = L.min(0), L.max(0)
                tx = np.arange(-lim - mn[0], lim - mx[0], a.izgara); ty = np.arange(-lim - mn[1], lim - mx[1], a.izgara)
                if not len(tx) or not len(ty):
                    continue
                TX, TY = np.meshgrid(tx, ty, indexing="ij"); en = np.full(TX.shape, np.inf)
                for (lx, ly) in L:
                    i = np.round((TX + lx - ac.x0) / ac.c).astype(int); j = np.round((TY + ly - ac.y0) / ac.c).astype(int)
                    en = np.minimum(en, dt[i, j])
                    if en.max() < a.hedef_pay:
                        break
                for k in np.argsort(en.ravel())[::-1][:6]:
                    if en.ravel()[k] >= a.hedef_pay:
                        adaylar.append((float(en.ravel()[k]), float(th), float(TX.ravel()[k]), float(TY.ravel()[k])))
            adaylar.sort(reverse=True)
            for kaba, th, tx, ty in adaylar[:60]:                                   # tam denetim (v2 olcutleri, tum irtifalar)
                Q = donustur(P, piv, th, np.array([tx, ty]), a.z_kayma); Fq = donustur(F, piv, th, np.array([tx, ty]), a.z_kayma)
                pay, d = denetle(ac, Q, Fq, yaw0 + th, geri_m, a.hedef_pay, a.takipci_pay)
                if en_iyi is None or pay > en_iyi[0]:
                    en_iyi = (pay, th, tx, ty, Q, Fq, d)
            if en_iyi is not None and en_iyi[0] >= 0:
                break
        if en_iyi is None:
            print(f"{g:24s} YERLESTIRILEMEDI (aday yok)"); rapor[g] = dict(ok=False); continue
        pay, th, tx, ty, Q, Fq, d = en_iyi; ok = bool(pay >= 0)
        yaw_bas = (math.degrees(yaw0 + th) + 180) % 360 - 180
        rapor[g] = dict(aile=r0["aile"], duzey=r0["duzey"], sure_s=Tn[-1], donme_derece=round(math.degrees(th), 1), oteleme=[round(tx, 1), round(ty, 1)],
                        z_kayma=a.z_kayma, dikey_pay=dp_kul, irtifa_aralik=[round(float(-Q[:, 2].max()), 1), round(float(-Q[:, 2].min()), 1)], pay_m=round(float(pay), 2), ok=ok, **d,
                        v2=dict(hedef=r0["aciklik_denetimi"]["hedef_min_aciklik"], kiris=r0["aciklik_denetimi"]["kiris_min_aciklik"]))
        for x, y, _ in Q[::5]:
            i = int((x - ac.x0) / ac.c); j = int((y - ac.y0) / ac.c); im[max(0, i - 2):i + 3, max(0, j - 2):j + 3] = (0, 0, 255) if not ok else (255, 255, 255)
        i = int((Q[0, 0] - ac.x0) / ac.c); j = int((Q[0, 1] - ac.y0) / ac.c); cv2.putText(im, g.split("_")[0] + g[-2:], (j, i), 0, 0.5, (0, 255, 255), 1)
        for n, t in enumerate(T):
            y = dict(t); y["description"] = t["description"].replace("[City Sample v2]", "[Big City; v2 rotasinin kati donusumu]")
            y["set"] = "bc2"; y["harita"] = "Big_City_LVL"; y["v2_kaynak"] = f"{g}_t{n+1}"
            y["status"] = "tasarim_cati_haritasi_denetimli" if ok else "TASARIM_DENETIMI_GECMEDI"
            y["target_yaw_deg"] = y["follower_yaw_deg"] = round(yaw_bas, 2)
            y["follower_start"] = [round(float(v), 3) for v in Fq[n]]
            y["max_path_error_m"] = round(min(float(t["max_path_error_m"]), max(4.0, min(8.0, d["hedef_min_aciklik"] - 6.0))), 2)   # v2 degeri; yalniz aciklik gerektirirse daralir
            y["aciklik_denetimi"] = rapor[g]
            y["nodes"] = [{"t_s": tt, "position": [round(float(v), 3) for v in q]} for tt, q in zip(Tn, Q)]; y["duration_s"] = Tn[-1]
            if r0["aile"] == "D4" and a.d4_uzunluk > 0: y["description"] += f" (Big City: yol uzunlugu 340 -> {a.d4_uzunluk:g} m)"
            parkurlar[f"bc2_{g[4:]}_t{n+1}"] = y
        print(f"{g[4:]:22s} donme {math.degrees(th):6.1f} bas [{Q[0,0]:7.1f},{Q[0,1]:7.1f}] irtifa {rapor[g]['irtifa_aralik']} hedef {d['hedef_min_aciklik']:5.2f} (v2 {rapor[g]['v2']['hedef']}) "
              f"dp {dp_kul:g} kiris {d['kiris_min_aciklik']:5.2f} geri {d['geri_bolge_min_aciklik']:5.2f} takipci {d['takipci_baslangic_min_aciklik']:5.2f} pay {pay:5.2f} {'OK' if ok else 'GECMEDI'}", flush=True)
    cv2.imwrite(os.path.join(od, "harita.png"), im[::-1].copy())
    json.dump({"schema_version": 1, "uretici": "parkur_sistemi/cs_parkur_bc.py", "harita": "Big_City_LVL", "z_kayma": a.z_kayma, "parkurlar": parkurlar},
              open(os.path.join(PROJE, "cs_parkurlar_bc.json"), "w"))
    json.dump(rapor, open(os.path.join(od, "denetim.json"), "w"), indent=1)
    print(len(rapor), "geometri,", len(parkurlar), "varyant; gecmeyen:", [g for g, d in rapor.items() if not d.get("ok")])


if __name__ == "__main__":
    main()
