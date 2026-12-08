# -*- coding: utf-8 -*-
"""Kapali dongu takip olcutleri (literaturdeki ortak set) — bir ya da cok parkur kosusu dizininden.

Kaynak ve tanim (her biri rakip makalenin tablosuna karsilik gelir; uyarlamalar acikca yazildi):
  basari            : kosu tamamlandi (status completed) ve carpisma yok                         [A2/A3/A4: basari orani]
  carpisma          : cevreyle / hedefle carpisma (summary.json "carpisma")                       [A2/A3: hata nedeni]
  takip_orani_rt    : |mesafe - d_r| <= bant VE hedef gorus alaninda VE gorus hatti acik olan sure orani
                      [A1 Fast-Tracker r_t: hedefe 3 m icinde gecen sure; burada istenen mesafeye gore bant, gorunurluk sarti eklendi]
  takip_orani_aralik: mesafe --aralik icinde (vars. 3-12 m) VE gorunur sure orani (hiza bagli istenen mesafe kullanan
                      denetleyicileri sabit d_r ile cezalandirmamak icin; A2/A3 gorunurluk araligi d_min..d_max kurgusu)
  gorus_alani_orani : hedefin kamera gorus alaninda (GT acilarla) oldugu sure orani             [A2/A3/A7 gorunurluk]
  ortulme_orani     : gorus alanindayken gorus hattinin bina/agacla kesildigi sure orani (simTestLineOfSight) [A2/A3 occlusion]
  tespit_orani      : dedektorun hedefi buldugu ornek orani; en_uzun_kayip_s: ardisik tespitsiz en uzun sure
  mesafe_rmse_m     : istenen takip mesafesine (d_r) gore mesafe hatasi RMSE                      [A1/A2/A6 mesafe hatasi]
  hata_nedenleri    : >= --olay-s suren olay sayilari: gorus_disi, ortulu, cok_yakin (< --yakin-m), carpisma [A2 Sekil 8-9, A3]
  dvat_Pc           : D-VAT (A7) Pc = ort(P_rho, P_theta, P_phi); P_rho = max(0, 1-|rho-d_r|/d_r) (A7'de 1-2|rho-d_r|, d_r=0.5 m;
                      bizim d_r olcegine normalize edildi), P_theta/P_phi = max(0, 1-2|aci|/FOV)  [UYARLAMA — makalede FOV normlamasi
                      farkli olabilir; karsilastirma yalniz ayni tanimla kosulan kollar arasinda yapilir]
  kestirim_rmse_m   : takip kodunun kendi 3B konum RMSE'si (summary.json rmse_m)                [A1/A4/A6 kestirim hatasi]
Kullanim: python cs_takip_olcut.py KOSU_DIZINI [KOSU_DIZINI ...] [--d-r 6 --bant 3 --cikti ozet.csv]
"""
import argparse, csv, json, math, os, sys
import numpy as np


def dizi(rows, k, tip=float, vars=np.nan):
    out = []
    for r in rows:
        v = r.get(k, "")
        if v in ("", None):
            out.append(vars)
        elif tip is bool:
            out.append(1.0 if str(v).lower() in ("true", "1") else 0.0)
        else:
            out.append(tip(v))
    return np.array(out, float)


def olaylar(maske, t, en_az):
    """maske True olan ardisik parcalardan en az `en_az` s surenlerin sayisi ve en uzun sure."""
    n, en, bas = 0, 0.0, None
    for i, m in enumerate(maske):
        if m and bas is None:
            bas = t[i]
        if (not m or i == len(maske) - 1) and bas is not None:
            son = t[i]; sure = son - bas; bas = None
            en = max(en, sure); n += sure >= en_az
    return n, en


def olc(d, a):
    s = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}
    tp = os.path.join(d, "telemetry.csv")
    if not os.path.exists(tp):
        return dict(kosu=os.path.basename(d), parkur=s.get("route"), durum=s.get("status"), hata="telemetri yok", hatalar=s.get("errors"))
    rows = list(csv.DictReader(open(tp)))
    from cs_takip_kaybi import telemetriden      # 02.12: takip kaybi etiketi; eski tam kosular ayni kuralla kayip aninda kesilir
    kay = s.get("takip_kaybi") or telemetriden(rows)
    son_t = float(rows[-1]["t"]) if rows else 0.0
    if kay:
        rows = [r for r in rows if float(r["t"]) <= kay["t_s"] + 1e-6] or rows[:1]
    pj = os.path.join(d, "parkur.json")
    plan = float((json.load(open(pj)) if os.path.exists(pj) else {}).get("duration_s") or son_t) or 1.0
    t = dizi(rows, "t"); gap = dizi(rows, "gap_m")
    fov = dizi(rows, "gt_in_fov", bool); los = dizi(rows, "gorus_acik", bool) if "gorus_acik" in rows[0] else np.ones(len(rows))
    det = dizi(rows, "detected", bool) if "detected" in rows[0] else np.full(len(rows), np.nan)
    az = dizi(rows, "gt_azimuth_deg"); el = dizi(rows, "gt_elevation_deg")
    kal = s.get("camera_calibration", {}) or {}
    hfov = float(kal.get("fov_deg", 79.0)); W, H = (s.get("camera_resolution") or [752, 480])
    vfov = math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * H / W))
    bantta = np.abs(gap - a.d_r) <= a.bant
    gorunur = (fov > 0) & (los > 0)
    car = s.get("carpisma")
    car_sonra = bool(car and kay and float(car.get("t_s", 0)) > kay["t_s"])   # kayiptan SONRAKI carpisma: canli erken bitirmede olusmazdi; ayri alan
    if car_sonra:
        car = None
    tamam = s.get("status") == "completed" and not car and not kay
    kp = min(1.0, float(t[-1]) / plan) if len(t) else 0.0   # planlanan surenin tamamlanan orani
    P_rho = np.clip(1 - np.abs(gap - a.d_r) / a.d_r, 0, 1); P_th = np.clip(1 - 2 * np.abs(az) / hfov, 0, 1); P_ph = np.clip(1 - 2 * np.abs(el) / vfov, 0, 1)
    gd_n, gd_en = olaylar(fov == 0, t, a.olay_s)
    or_n, or_en = olaylar((fov > 0) & (los == 0), t, a.olay_s)
    ky_n, _ = olaylar(gap < a.yakin_m, t, 0.0)
    kayip_n, kayip_en = olaylar(det == 0, t, a.olay_s) if np.isfinite(det).all() else (None, None)
    kol = "elastic" if s.get("harici_takipci") else ((s.get("dedektor_kolu") or {}).get("kol") or "hbb")
    ts = s.get("tracking_stats") or {}
    fps = round(ts["cam_loop_n"] / ts["cam_loop_s"], 2) if ts.get("cam_loop_s") else None
    tespit_ms = None
    ds = os.path.join(d, "dedektor_sure.csv")                 # Elastic-Tracker kosusu: ana makine dedektor dongusu
    if os.path.exists(ds):
        rr = list(csv.DictReader(open(ds)))
        if len(rr) > 2:
            fps = round(len(rr) / max(1e-6, float(rr[-1]["t"]) - float(rr[0]["t"])), 2)
            tespit_ms = round(float(np.median([float(x["tespit_ms"]) for x in rr])), 2)
    return dict(kosu=os.path.basename(d), parkur=s.get("route"), kol=kol, canli_fps=fps, tespit_ms_medyan=tespit_ms, durum=s.get("status"), basari=bool(tamam),
                carpisma=(f"{car['arac']}/{car['nesne']}@{car['t_s']}s" if car else ""), carpisma_hedefle=bool(car and car.get("hedefle")),
                sure_s=round(float(t[-1]), 1) if len(t) else 0, n=len(rows),
                takip_orani_rt=round(float(np.mean(bantta & gorunur)), 4),
                takip_orani_aralik=round(float(np.mean((gap >= a.aralik[0]) & (gap <= a.aralik[1]) & gorunur)), 4), gorus_alani_orani=round(float(np.mean(fov)), 4),
                ortulme_orani=round(float(np.sum((fov > 0) & (los == 0)) / max(1, np.sum(fov > 0))), 4),
                tespit_orani=round(float(np.nanmean(det)), 4) if np.isfinite(det).all() else None, en_uzun_kayip_s=kayip_en,
                mesafe_rmse_m=round(float(np.sqrt(np.mean((gap - a.d_r) ** 2))), 3), mesafe_ort_m=round(float(np.mean(gap)), 2),
                mesafe_min_m=round(float(np.min(gap)), 2),
                hata_gorus_disi=gd_n, hata_ortulu=or_n, hata_cok_yakin=ky_n, en_uzun_gorus_disi_s=round(gd_en, 2), en_uzun_ortulu_s=round(or_en, 2),
                dvat_Pc=round(float(np.mean((P_rho + P_th + P_ph) / 3)), 4),
                kestirim_rmse_m=s.get("rmse_m"),
                carpisma_kayip_sonrasi=car_sonra, takip_kaybi=bool(kay), takip_kaybi_neden=(kay or {}).get("neden", ""), takip_kaybi_t_s=(kay or {}).get("t_s"), plan_s=round(plan, 1), tamamlanan_oran=round(kp, 4),
                takip_orani_rt_plan=round(float(np.mean(bantta & gorunur)) * kp, 4), takip_orani_aralik_plan=round(float(np.mean((gap >= a.aralik[0]) & (gap <= a.aralik[1]) & gorunur)) * kp, 4),
                gorus_alani_plan=round(float(np.mean(fov)) * kp, 4),
                gecersiz_hedef=bool(any(("Hedef rota disina" in e) or ("Hedef koridordan" in e) for e in s.get("errors", [])) and not car))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kosular", nargs="+"); ap.add_argument("--d-r", type=float, default=6.0, help="istenen takip mesafesi (m); takip kodunun SAFE_DISTANCE'i")
    ap.add_argument("--bant", type=float, default=3.0); ap.add_argument("--olay-s", type=float, default=1.0); ap.add_argument("--yakin-m", type=float, default=1.5)
    ap.add_argument("--aralik", type=float, nargs=2, default=[3.0, 12.0], help="kabul edilebilir takip mesafesi araligi (m): takip_orani_aralik")
    ap.add_argument("--cikti", default=None)
    a = ap.parse_args()
    sat = [olc(d, a) for d in a.kosular]
    for r in sat:
        print(json.dumps(r, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if a.cikti:
        with open(a.cikti, "w", newline="") as f:
            alan = list(dict.fromkeys(k for r in sat for k in r)); w = csv.DictWriter(f, fieldnames=alan); w.writeheader(); w.writerows(sat)


if __name__ == "__main__":
    main()
