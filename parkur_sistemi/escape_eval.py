# -*- coding: utf-8 -*-
"""Kacis parkurlari (E-serisi) icin TAKIP BASARISI degerlendirmesi.

Basari olcutu (onceden tanimli, kullanici: "takip ediyor ya da edemiyor"):
  tespit orani >= %80  VE  en uzun kesintisiz kayip <= 3 s  VE  carpisma yok
Ek olcutler: kayip suresi, en buyuk mesafe, RMSE, FOV disi sure.
Kullanim: python parkur_sistemi/escape_eval.py <kosu_dizini> [...]   (ozet tablo yazar)
"""
import csv
import json
import os
import sys

import numpy as np

DET_MIN, LOSS_MAX_S = 0.80, 3.0
# GECERLILIK (tekrarlanabilirlik): zamanlama takilmasi (CPU acligi -> duvar saati ilerler, rota referansi
# kayar) ya da gorev basi durum esik disi -> kosu GECERSIZ; aramaya/karsilastirmaya girmez.
STALL_MAX_S = 1.0

# ---------------- AMAC FONKSIYONU J (dusuk = iyi) ----------------
# Kullanici: "hedefi devamli merkezde tutmak; ama yalniz merkezleme amac olursa hic takip etmeyen 0 alir
# -> takibin kacirildigi sure POZITIF ceza olmali; amac fonksiyonu cok iyi tanimlanmali."
#  c(t) = min(e,E_CAP)^2 + W_LOST*[tespit yok] + W_RANGE*menzil(t)
#   e(t) = sqrt((az/HFOV2)^2 + (el/VFOV2)^2)  (GT yonu; YALNIZ degerlendirme) -> merkez 0, kenar ~1, disarisi >1
#   gorus alaninda takip: c <= 1 ;  gorus alaninda ama tespit yok: c >= W_LOST (4) ;  disarida + kayip: ~8
#   -> kaybetmek HER ZAMAN takipten pahali (yozlasmis "hic takip etme" cozumu kapali).
#  Erken biten gorev (carpisma/cokme/iptal): kalan planlanan sure EN KOTU maliyetle (C_WORST) doldurulur.
#  Carpisma: J = C_WORST.  J = zamana gore agirlikli ortalama c(t) (planlanan sure boyunca).
HFOV2, VFOV2 = 39.3446, 27.6           # derece (EuRoC 752x480, f=458.654 px)
E_CAP, W_LOST, W_RANGE = 2.0, 4.0, 1.0
R_FAR, R_FAR_SPAN, R_NEAR = 15.0, 10.0, 3.0
C_WORST = E_CAP ** 2 + W_LOST            # 8


def range_penalty(gap):
    far = np.clip((gap - R_FAR) / R_FAR_SPAN, 0.0, 1.0) ** 2
    near = np.clip((R_NEAR - gap) / R_NEAR, 0.0, 1.0) ** 2
    return far + near


def objective(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "telemetry.csv"), encoding="utf-8")))
    route = json.load(open(os.path.join(run_dir, "parkur.json"), encoding="utf-8"))
    planned = float(route.get("duration_s") or 0.0)
    log = open(os.path.join(run_dir, "run.log"), encoding="utf-8", errors="replace").read()
    if "CARPISMA" in log or not rows:
        return {"J": C_WORST, "J_center": None, "J_lost": None, "J_range": None, "filled_s": planned, "collided": "CARPISMA" in log}
    t = np.array([float(r["t"]) for r in rows]); dt = np.diff(t, append=t[-1])
    dt[-1] = dt[-2] if len(dt) > 1 else 0.0
    az = np.array([float(r["gt_azimuth_deg"]) for r in rows]); el = np.array([float(r["gt_elevation_deg"]) for r in rows])
    det = np.array([str(r.get("detected")) in ("True", "1") for r in rows])
    gap = np.array([float(r["gap_m"]) for r in rows])
    e = np.minimum(np.sqrt((az / HFOV2) ** 2 + (el / VFOV2) ** 2), E_CAP)
    c_center, c_lost, c_range = e ** 2, W_LOST * (~det), W_RANGE * range_penalty(gap)
    flown = float(dt.sum())
    filled = max(0.0, planned - flown) if planned > 0 else 0.0
    T = flown + filled
    J = (float(np.sum((c_center + c_lost + c_range) * dt)) + C_WORST * filled) / max(T, 1e-6)
    return {"J": J, "J_center": float(np.sum(c_center * dt) / max(flown, 1e-6)),
            "J_lost": float(np.sum(c_lost * dt) / max(flown, 1e-6)), "J_range": float(np.sum(c_range * dt) / max(flown, 1e-6)),
            "filled_s": filled, "collided": False}


def diagnose(run_dir):
    """Maliyet NEREDEN geliyor? (kullanici: "agir sonuclarin neden bedel odedigi anlasilmali")
    (1) Parkur evresine (parkur.json dugum etiketleri) gore J terimleri: evre suresi, merkez/kayip/menzil katkisi
        (J'ye katki = evre icindeki maliyet integrali / planlanan sure).
    (2) Her kayip bolumunun nedeni: 'yatay FOV disi' (yaw yetismedi), 'dikey FOV disi' (yukseklik),
        'FOV icinde tespit yok: uzak/yakin/arka plan' (algilayici), bolum basindaki mesafe ve evre.
    (3) Carpisma: son mesafe < 2.5 m ise 'hedefle', degilse 'cevreyle'."""
    rows = list(csv.DictReader(open(os.path.join(run_dir, "telemetry.csv"), encoding="utf-8")))
    route = json.load(open(os.path.join(run_dir, "parkur.json"), encoding="utf-8"))
    planned = float(route.get("duration_s") or 0.0)
    log = open(os.path.join(run_dir, "run.log"), encoding="utf-8", errors="replace").read()
    if not rows:
        return {"phases": [], "episodes": [], "collision": "CARPISMA" in log}
    nt = [n["t_s"] for n in route["nodes"]]; nl = [n.get("label", "") for n in route["nodes"]]
    t = np.array([float(r["t"]) for r in rows]); dt = np.diff(t, append=t[-1])
    if len(dt) > 1:
        dt[-1] = dt[-2]
    az = np.array([float(r["gt_azimuth_deg"]) for r in rows]); el = np.array([float(r["gt_elevation_deg"]) for r in rows])
    det = np.array([str(r.get("detected")) in ("True", "1") for r in rows]); gap = np.array([float(r["gap_m"]) for r in rows])
    e = np.minimum(np.sqrt((az / HFOV2) ** 2 + (el / VFOV2) ** 2), E_CAP)
    cc, cl, cr = e ** 2, W_LOST * (~det), W_RANGE * range_penalty(gap)
    lab = [nl[max(0, min(len(nl) - 1, int(np.searchsorted(nt, ti, side="right")) - 1))] for ti in t]
    T = max(planned, float(dt.sum()))
    phases, order = {}, []
    for i, L in enumerate(lab):
        if L not in phases:
            phases[L] = np.zeros(5); order.append(L)
        phases[L] += [dt[i], cc[i] * dt[i], cl[i] * dt[i], cr[i] * dt[i], gap[i] * dt[i]]
    ph = [{"evre": L, "sure_s": v[0], "J_merkez": v[1] / T, "J_kayip": v[2] / T, "J_menzil": v[3] / T,
           "mesafe_ort": v[4] / max(v[0], 1e-9)} for L, v in ((L, phases[L]) for L in order)]
    eps, i = [], 0
    while i < len(det):
        if det[i]:
            i += 1; continue
        j = i
        while j < len(det) and not det[j]:
            j += 1
        dur = float(dt[i:j].sum())
        if dur >= 0.3:
            hout = np.abs(az[i:j]) > HFOV2; vout = np.abs(el[i:j]) > VFOV2
            if hout.mean() >= 0.5:
                why = "yatay FOV disi (yaw yetismedi)"
            elif vout.mean() >= 0.5:
                why = "dikey FOV disi (yukseklik)"
            elif np.median(gap[i:j]) > 20:
                why = "FOV icinde tespit yok: UZAK (>20 m)"
            elif np.median(gap[i:j]) < 3:
                why = "FOV icinde tespit yok: COK YAKIN (<3 m)"
            else:
                why = "FOV icinde tespit yok: algilayici (arka plan/ortu)"
            eps.append({"t0": float(t[i]), "sure_s": dur, "evre": lab[i], "neden": why, "mesafe_bas": float(gap[i]),
                        "maks_az": float(np.abs(az[i:j]).max()), "maks_el": float(np.abs(el[i:j]).max())})
        i = j
    col = None
    if "CARPISMA" in log:
        col = "hedefle (son mesafe %.1f m)" % gap[-1] if gap[-1] < 2.5 else "cevreyle (son mesafe %.1f m)" % gap[-1]
    return {"phases": ph, "episodes": eps, "collision": col, "end_phase": lab[-1], "end_t": float(t[-1]), "planned_s": planned}


def print_diagnosis(run_dir):
    D = diagnose(run_dir)
    print(f"  -- {os.path.basename(run_dir)}: evre katkilari (J = merkez + kayip + menzil)")
    for p in D["phases"]:
        tot = p["J_merkez"] + p["J_kayip"] + p["J_menzil"]
        print(f"     {p['evre'][:22]:22s} {p['sure_s']:5.1f} s | J katkisi {tot:5.2f} = {p['J_merkez']:.2f} + {p['J_kayip']:.2f} + {p['J_menzil']:.2f} | mesafe ort {p['mesafe_ort']:5.1f} m")
    for e in D["episodes"]:
        print(f"     KAYIP t={e['t0']:5.1f} s {e['sure_s']:4.1f} s [{e['evre'][:16]}] {e['neden']} | bas mesafe {e['mesafe_bas']:.1f} m, maks |az| {e['maks_az']:.0f} |el| {e['maks_el']:.0f} der")
    if D.get("collision"):
        print(f"     CARPISMA {D['collision']} @ t={D['end_t']:.1f} s [{D['end_phase']}]")
    elif D.get("planned_s") and D["end_t"] < D["planned_s"] - 1.0:
        print(f"     ERKEN BITIS t={D['end_t']:.1f}/{D['planned_s']:.1f} s [{D['end_phase']}] -> kalan sure C_WORST={C_WORST:.0f} ile dolduruldu")


def evaluate(run_dir):
    s = json.load(open(os.path.join(run_dir, "summary.json"), encoding="utf-8"))
    rows = list(csv.DictReader(open(os.path.join(run_dir, "telemetry.csv"), encoding="utf-8")))
    t = np.array([float(r["t"]) for r in rows]); dt = np.diff(t, prepend=t[0])
    det = np.array([str(r.get("detected")) in ("True", "1") for r in rows])
    fov = np.array([str(r.get("gt_in_fov")) in ("True", "1") for r in rows])
    gap = np.array([float(r["gap_m"]) for r in rows])
    longest, cur = 0.0, 0.0
    for d_, h in zip(det, dt):
        cur = 0.0 if d_ else cur + h
        longest = max(longest, cur)
    collided = "CARPISMA" in open(os.path.join(run_dir, "run.log"), encoding="utf-8", errors="replace").read()
    det_frac = float(det.mean()) if len(det) else 0.0
    ok = (s.get("status") == "completed") and det_frac >= DET_MIN and longest <= LOSS_MAX_S and not collided
    invalid = []
    if (s.get("timing_stall_max_s") or 0.0) > STALL_MAX_S:
        invalid.append(f"zamanlama takilmasi {s['timing_stall_max_s']:.1f} s")
    if s.get("start_state_ok") is False:
        invalid.append(f"baslangic durumu esik disi {s.get('start_state')}")
    return {**objective(run_dir), "route": s.get("route"), "status": s.get("status"), "success": bool(ok), "det_frac": det_frac,
            "invalid": invalid, "start_state": s.get("start_state"), "stall_max_s": s.get("timing_stall_max_s"),
            "longest_loss_s": longest, "lost_s": float(dt[~det].sum()), "fov_out_s": float(dt[~fov].sum()),
            "gap_max": float(gap.max()), "gap_mean": float(gap.mean()), "rmse": s.get("rmse_m"), "collided": collided}


if __name__ == "__main__":
    print(f"{'parkur':24s} basari | tespit | en uzun kayip | FOV disi | mesafe ort/max | RMSE | J (merkez + kayip + menzil, doldurulan s)")
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    for d in [a for a in sys.argv[1:] if not a.startswith("--")]:
        try:
            e = evaluate(d)
        except Exception as ex:
            print(f"{os.path.basename(d)[16:]:24s} okunamadi: {ex}"); continue
        print(f"{(e['route'] or '')[6:30]:24s} {'EVET ' if e['success'] else 'HAYIR'}  | %{100*e['det_frac']:4.0f} | {e['longest_loss_s']:5.1f} s | "
              f"{e['fov_out_s']:5.1f} s | {e['gap_mean']:5.1f}/{e['gap_max']:5.1f} m | {e['rmse'] if e['rmse'] is None else round(e['rmse'], 2)} | "
              f"J {e['J']:.2f} ({e['J_center'] if e['J_center'] is None else round(e['J_center'], 2)} + "
              f"{e['J_lost'] if e['J_lost'] is None else round(e['J_lost'], 2)} + {e['J_range'] if e['J_range'] is None else round(e['J_range'], 2)}, {e['filled_s']:.1f} s)"
              f"{'  CARPISMA' if e['collided'] else ''} {e['status'] if e['status'] != 'completed' else ''}"
              f"{'  GECERSIZ: ' + '; '.join(e['invalid']) if e['invalid'] else ''}")
        if "--diag" in flags or not e["success"] and "--diag-fail" in flags:
            try:
                print_diagnosis(d)
            except Exception as ex:
                print(f"  (tani yapilamadi: {ex})")
