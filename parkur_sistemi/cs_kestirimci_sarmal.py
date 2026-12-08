# -*- coding: utf-8 -*-
"""E2 CAPRAZ ZINCIR (hakem istegi, 08.12.2026): Elastic-Tracker planlayicisina BIZIM algi + kestirim zincirimizin hedef durumu.

Tez sinamasi: "fark planlayicidan degil, dedektor kutusunu hedef durumuna ceviren zincirden gelir". Bu kolda planlayici = Elastic-Tracker
(kopru.py --hedef bizim, ekf:=false), hedef durumu = bizim zincir (YOLO kutusu -> stereo/mono olcum -> FusionWorldEstimator; Y7 ayarlari).

Nasil (takip kodu 'drone vs drone.py' DEGISMEZ; bu dosya parkur_runtime.execute'u calisma aninda sarar):
  * Kosu, ana yontemimizin (Y7, cs_kapali_dongu.sh) KAPALI DONGU yoluyla AYNI bicimde kurulur: ayni execute(), ayni dedektor kolu (hbb),
    ayni canli kamera kalibrasyonu, ayni "algi hazir" ve stereo oz-kalibrasyon beklemesi, ayni telemetri/takip kaybi kurallari.
  * Takipci is parcacigi (follower_drone_behaviour) AYNEN calisir -> kestirim, kayip/coast/sifirlama mantigi birebir Y7'dir; ancak ona verilen
    AirSim istemcisi KomutsuzIstemci'dir: hareket/kalkis/arm/konum-yazma cagrilari (adi *Async, move*, rotate*, enableApiControl, armDisarm,
    simSetVehiclePose ...) simulatore HIC GITMEZ, sayilir. Okuma cagrilari (getMultirotorState) gecer.
    -> CTRL_SET'teki denetleyici ayarlari (GAP_D0_SLOW_M, VEL_SLEW_RATE) bu kolda ETKISIZDIR (komut hesaplanir ama gonderilmez);
       algi ayarlari (MONO_PLAUSIBILITY_GATE, FUSION_NIS_GATE) ETKILIDIR.
  * Her kontrol turunun sonunda (Y7'nin drone1'e komut gonderecegi an, ~20 Hz) hedef durumu ortak NED'de (drone1 dogus cercevesi) UDP ile
    kopruye gider:  p_hedef = p_takipci + r,  v_hedef = v_t   (FusionWorldEstimator: x = [r (NED goreli), v_t (NED mutlak), k, ...]).
    Yayin kosulu = Y7'nin "takip etkin" kosulu: kestirim ilklendirilmis VE (son 10 tur icinde olcum VAR ya da coast). Kayip -> yayin durur
    (yazarlarin target_ekf'i de 2 s guncellemesizlikte yayini keser; planlayici son hedefi kullanir).
  * Gorev baslangicinda <kosu>/GOREV_BASLADI yazilir (kopru /triger yayinlar ve drone1'i surmeye baslar). Kosu dizini adi '..._harici'
    (kopru ve zincir betikleri bu soneki arar). summary.json sonradan: route = parkur, harici_takipci = true, e2_capraz_zincir = ozet.
Kayitlar (<kosu>/): bizim_kestirim.csv (her tur: yayin/neden, hedef p/v, takipci p), bizim_kestirimci_ozet.json (engellenen/gecen cagri sayilari,
  yayin sayisi ve hizi, ayarlar).

Kullanim (cs_et_bizim_kos.sh cagirir; Y7 ortami: FUSION_NIS_GATE=0 CTRL_SET="MONO_PLAUSIBILITY_GATE=0,GAP_D0_SLOW_M=10,VEL_SLEW_RATE=8"
  CS_DEDEKTOR_KOLU=hbb CS_ZNCC_BASLANGIC=0.60):
    .venv-msgpack/bin/python parkur_sistemi/cs_kestirimci_sarmal.py --parkur <id> --no-plot-show --fast-msgpack [--port 47800]
Cevrimdisi denetim (simulator gerekmez):
    python3 parkur_sistemi/cs_kestirimci_sarmal.py --dogrula <kosu_dizini> [...]
      bizim_kestirim.csv varsa: yayin hizi, kestirim-GT farki (telemetri hedefine gore), takipci konum tutarliligi.
      yoksa (Y7 kosusu): control_log.csv'deki kestirimden ayni yayin buyuklugu yeniden kurulur -> cerceve donusumu dogrulamasi.
"""
import argparse
import csv
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

VARSAYILAN_PORT = 47800          # kopru.py --port varsayilani (dis kipi de bunu kullanir; iki kip ayni anda kosmaz)
KAYIP_SAYAC_ESIGI = 10           # follower_drone_behaviour: no_detection_counter > 10 ve coast yok -> kayip (kod icinde sabit)
KOMUT_ADLARI = frozenset({"enableApiControl", "armDisarm", "simSetVehiclePose", "simSetKinematics", "cancelLastTask",
                          "setAngleRateControllerGains", "setAngleLevelControllerGains", "setVelocityControllerGains",
                          "setPositionControllerGains", "setTrajectoryTrackerGains", "simSetObjectPose", "reset"})


def komut_mu(ad):
    """drone1'i hareket ettirebilecek / durumunu degistirebilecek her cagri."""
    return (ad in KOMUT_ADLARI or ad.endswith("Async")
            or ad.startswith(("move", "rotate", "takeoff", "land", "hover", "goHome")))


class KomutsuzIstemci:
    """Takipci is parcacigina verilen istemci. Komut cagrilari simulatore gitmez (sayilir); okuma cagrilari gecer.
    moveByVelocityBodyFrameAsync = kontrol turunun sonu -> tur_sonu kancasi (kestirim yayini) cagrilir."""

    def __init__(self, ic, tur_sonu=None, ego_arac="drone1"):
        self._ic, self._tur_sonu, self._ego_arac = ic, tur_sonu, ego_arac
        self.engellenen, self.gecen = {}, {}
        self.ego = None                  # (t, p_ned[3]) son getMultirotorState(drone1) -- tur basinda okunur (set_ego ile ayni an)

    def __getattr__(self, ad):
        if ad.startswith("_"):
            raise AttributeError(ad)
        if komut_mu(ad):
            def engel(*a, **kw):
                self.engellenen[ad] = self.engellenen.get(ad, 0) + 1
                if ad == "moveByVelocityBodyFrameAsync" and self._tur_sonu is not None:
                    self._tur_sonu()
                return None
            return engel
        yontem = getattr(self._ic, ad)

        def gec(*a, **kw):
            self.gecen[ad] = self.gecen.get(ad, 0) + 1
            sonuc = yontem(*a, **kw)
            if ad == "getMultirotorState" and kw.get("vehicle_name", a[0] if a else "") == self._ego_arac:
                p = sonuc.kinematics_estimated.position
                self.ego = (time.time(), (float(p.x_val), float(p.y_val), float(p.z_val)))
            return sonuc
        return gec


class KestirimYayinci:
    """Her kontrol turu sonunda takipcinin kestirimini ortak NED'de UDP ile kopruye gonderir ve CSV'ye yazar."""

    def __init__(self, teacher, port=VARSAYILAN_PORT, host="127.0.0.1"):
        self.teacher, self.adres = teacher, (host, int(port))
        self.so = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.kestirimci = None           # FusionWorldEstimator ornegi (alt sinif kurucusu doldurur)
        self.istemci = None              # KomutsuzIstemci
        self.ofs1 = (0.0, 0.0, 0.0)      # drone1 API -> ortak NED (tanim geregi 0; prepare'den okunur)
        self.kosu = None; self.f = None; self.son_satir = 0; self.seq = 0
        self.tur = 0; self.yayin = 0; self.neden = {}; self.hata = 0; self.t_ilk = self.t_son = None
        self.kilit = threading.Lock()

    def ac(self, kosu):
        self.kosu = Path(kosu)
        self.f = open(self.kosu / "bizim_kestirim.csv", "w", buffering=1 << 16)
        self.f.write("t,yayin,neden,px,py,pz,vx,vy,vz,fx,fy,fz,no_det,coast,k\n")
        self.son_satir = len(self.teacher.control_log_rows)

    def tur_sonu(self):
        try:
            self._tur_sonu()
        except Exception as e:                        # kanca hatasi takipci dongusunu asla durdurmasin
            self.hata += 1
            if self.hata <= 3:
                print(f"[E2] yayin kancasi hatasi: {e!r}", flush=True)

    def _tur_sonu(self):
        with self.kilit:
            if self.f is None:
                return
            t = time.time(); self.tur += 1
            satirlar = self.teacher.control_log_rows
            n = len(satirlar); yeni = n > self.son_satir; self.son_satir = n
            satir = satirlar[-1] if yeni else None
            est, ego = self.kestirimci, (self.istemci.ego if self.istemci else None)
            no_det = int(satir["no_det"]) if satir else -1
            coast = int(satir["coasting"]) if satir else 0
            if satir is None:
                neden = "satir_yok"
            elif est is None or not getattr(est, "initialized", False):
                neden = "kestirim_yok"
            elif ego is None or t - ego[0] > 0.5:
                neden = "ego_yok"
            elif no_det > KAYIP_SAYAC_ESIGI and not coast:
                neden = "kayip"
            else:
                neden = ""
            if neden:
                self.neden[neden] = self.neden.get(neden, 0) + 1
                self.f.write(f"{t:.4f},0,{neden},,,,,,,,,,{no_det},{coast},\n")
                return
            r = [float(v) for v in est.x[:3, 0]]; vt = [float(v) for v in est.x[3:6, 0]]
            pf = [e + o for e, o in zip(ego[1], self.ofs1)]
            p = [a + b for a, b in zip(pf, r)]
            if not all(math.isfinite(v) for v in p + vt):
                self.neden["sonlu_degil"] = self.neden.get("sonlu_degil", 0) + 1
                return
            self.seq += 1
            self.so.sendto(json.dumps({"tur": "bizim_kestirim", "n": self.seq, "t": t, "p": p, "v": vt, "pf": pf,
                                       "no_det": no_det, "coast": coast}).encode(), self.adres)
            self.yayin += 1; self.t_ilk = self.t_ilk or t; self.t_son = t
            k = float(est.x[6, 0]) if est.x.shape[0] > 6 else float("nan")
            self.f.write(f"{t:.4f},1,,{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},{vt[0]:.4f},{vt[1]:.4f},{vt[2]:.4f},"
                         f"{pf[0]:.4f},{pf[1]:.4f},{pf[2]:.4f},{no_det},{coast},{k:.5f}\n")

    def kapat(self):
        with self.kilit:
            if self.f is not None:
                self.f.close(); self.f = None

    def ozet(self):
        sure = (self.t_son - self.t_ilk) if (self.t_ilk and self.t_son and self.t_son > self.t_ilk) else None
        return {"port": self.adres[1], "tur": self.tur, "yayin": self.yayin,
                "yayin_hz": round((self.yayin - 1) / sure, 2) if sure else None,
                "yayinlanmayan_nedenleri": self.neden, "kanca_hatasi": self.hata,
                "engellenen_komutlar": dict(self.istemci.engellenen) if self.istemci else {},
                "gecen_cagrilar": dict(self.istemci.gecen) if self.istemci else {},
                "drone1_ofset": list(self.ofs1)}


def kur(teacher, yayinci, kayit=None):
    """Teacher modulune E2 yamalarini uygular (cagri: dedektor kolu uygulandiktan hemen sonra, takipci baslamadan once)."""
    if getattr(teacher, "FUSION_MODE", None) != "loose_k" or getattr(teacher, "FUSION_FRAME", None) != "world":
        raise RuntimeError(f"E2 yalniz FUSION_MODE=loose_k + FUSION_FRAME=world ile tanimli "
                           f"(bulunan {getattr(teacher, 'FUSION_MODE', None)}/{getattr(teacher, 'FUSION_FRAME', None)})")
    taban = teacher.FusionWorldEstimator

    class KayitliFusionWorldEstimator(taban):     # davranis AYNI; yalniz ornegi yayinciya tanitir
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            yayinci.kestirimci = self

    teacher.FusionWorldEstimator = KayitliFusionWorldEstimator
    asil_takipci = teacher.follower_drone_behaviour

    def pasif_takipci(client, follower_name="drone1"):
        kosu = Path(teacher.FRAME_LOG_PATH).parent
        ist = KomutsuzIstemci(client, yayinci.tur_sonu, ego_arac=follower_name)
        yayinci.istemci = ist
        yayinci.ac(kosu)
        (kosu / "GOREV_BASLADI").write_text(str(time.time()), encoding="utf-8")
        print(f"[E2] GOREV_BASLADI yazildi; takipci KOMUTSUZ (yalniz algi+kestirim), kestirim UDP {yayinci.adres}", flush=True)
        try:
            return asil_takipci(ist, follower_name)
        finally:
            yayinci.kapat()
            oz = yayinci.ozet()
            if kayit is not None:
                kayit.update(oz)
            with open(kosu / "bizim_kestirimci_ozet.json", "w", encoding="utf-8") as f:
                json.dump({**oz, **(kayit or {})}, f, indent=2, ensure_ascii=False)
            print(f"[E2] takipci bitti: {oz['yayin']} yayin / {oz['tur']} tur, {oz['yayin_hz']} Hz; "
                  f"engellenen={oz['engellenen_komutlar']} gecen={oz['gecen_cagrilar']}", flush=True)

    teacher.follower_drone_behaviour = pasif_takipci


def _reexec_fast_msgpack():
    """run_parkur --fast-msgpack ile ayni: .venv-msgpack + msgpack_fast.py uzerinden kendini yeniden calistirir."""
    if "--fast-msgpack" not in sys.argv or os.environ.get("_FAST_MSGPACK_ACTIVE") == "1":
        return
    import run_parkur
    run_parkur.ensure_fast_msgpack_venv()
    args = [a for a in sys.argv[1:] if a != "--fast-msgpack"]
    proc = subprocess.run([str(run_parkur.FAST_MSGPACK_VENV_PYTHON), str(SCRIPT_DIR / "msgpack_fast.py"), str(Path(__file__).resolve())] + args,
                          env=dict(os.environ, _FAST_MSGPACK_ACTIVE="1"))
    raise SystemExit(proc.returncode)


def kos(a):
    import run_parkur
    import parkur_runtime
    import cs_dedektor_kollari as kollar
    routes = run_parkur.load_routes()
    if a.parkur not in routes:
        raise SystemExit(f"Bilinmeyen parkur: {a.parkur}")
    kol = kollar.kol_secimi()
    if kol != "hbb":
        raise SystemExit(f"E2: CS_DEDEKTOR_KOLU=hbb olmali (Y7 ana kol; dizin soneki '_harici' buna bagli), bulunan {kol!r}")
    ayar = {"hedef_kaynagi": "bizim", "planlayici": "elastic_tracker", "parkur": a.parkur,
            "ortam": {k: os.environ.get(k) for k in ("FUSION_NIS_GATE", "CTRL_SET", "CS_DEDEKTOR_KOLU", "CS_ZNCC_BASLANGIC", "FUSION_SENSORS",
                                                     "FUSION_FRAME", "CONTROL_LIMITS", "CS_HESAP_HZ")}}
    durum = {"teacher": None, "kuruldu": False}
    yayinci_kutusu = {}
    asil_uygula = kollar.uygula

    def uygula_ve_kur(teacher, kol_adi):
        oz = asil_uygula(teacher, kol_adi)
        y = KestirimYayinci(teacher, port=a.port)
        ayar["ayarlar"] = {k: getattr(teacher, k, None) for k in (
            "FUSION_NIS_GATE", "MONO_PLAUSIBILITY_GATE", "GAP_D0_SLOW_M", "VEL_SLEW_RATE", "FUSION_FRAME", "FUSION_MODE", "FUSION_SENSORS",
            "CONTROL_FRAME", "CONTROL_DT", "TRACK_COAST_MAX_S", "DEDEKTOR")}
        ayar["denetleyici_ayarlari_etkisiz"] = ["GAP_D0_SLOW_M", "VEL_SLEW_RATE"]
        kur(teacher, y, kayit=ayar)
        durum.update(teacher=teacher, kuruldu=True); yayinci_kutusu["y"] = y
        print(f"[E2] kestirimci sarmal kuruldu: ayarlar={ayar['ayarlar']}", flush=True)
        return oz

    kollar.uygula = uygula_ve_kur                  # execute bunu 'from cs_dedektor_kollari import uygula' ile cagri aninda alir
    asil_prepare = parkur_runtime.prepare

    def prepare_ofsetli(client, route):
        sonuc = asil_prepare(client, route)
        ofs = sonuc[0]
        ayar["koordinat_ofsetleri"] = ofs
        if "y" in yayinci_kutusu:
            yayinci_kutusu["y"].ofs1 = tuple(float(v) for v in ofs["drone1"])
        return sonuc

    parkur_runtime.prepare = prepare_ofsetli
    os.environ.setdefault("PARKUR_KEEP_RUNS", "1000000")   # execute() basindaki temizlik eski kosulari SILMESIN (betik de verir)
    os.chdir(ROOT)
    # route_id soneki '_harici': kosu dizini <zaman>_<parkur>_harici olur (kopru gozcusu ve zincir betikleri bu adi arar)
    kod = parkur_runtime.execute(ROOT, f"{a.parkur}_harici", routes[a.parkur], survey=False, harici=False,
                                 no_plot_show=a.no_plot_show, profile=False, asl=not a.no_asl)
    if not durum["kuruldu"]:
        print("[E2] UYARI: sarmal KURULMADI (dedektor kolu uygulanmadi?)", flush=True)
    fl = getattr(durum["teacher"], "FRAME_LOG_PATH", None) if durum["teacher"] is not None else None
    if fl and Path(fl).parent.name.endswith(f"_{a.parkur}_harici"):
        sp = Path(fl).parent / "summary.json"
        if sp.exists():
            s = json.loads(sp.read_text(encoding="utf-8"))
            s["route"] = a.parkur; s["harici_takipci"] = True
            s["e2_capraz_zincir"] = {**ayar, **(yayinci_kutusu["y"].ozet() if "y" in yayinci_kutusu else {}),
                                     "sarmal_kuruldu": durum["kuruldu"]}
            tmp = sp.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(s, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            os.replace(tmp, sp)
            print(f"[E2] summary.json guncellendi: {sp}", flush=True)
    return kod


# ----------------------------------------------------------------------------------------------- cevrimdisi denetim
def _oku_csv(yol):
    with open(yol, newline="") as f:
        return list(csv.DictReader(f))


def dogrula(d, ilk_s=5.0):
    import numpy as np
    d = Path(d)
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    t0 = float(s["mission_start_epoch"])
    tel = _oku_csv(d / "telemetry.csv")
    tt = np.array([float(r["t"]) for r in tel])
    G = np.array([[float(r[f"target_{q}"]) for q in "xyz"] for r in tel])
    Fp = np.array([[float(r[f"follower_{q}"]) for q in "xyz"] for r in tel])
    yaw = np.unwrap(np.radians([float(r.get("follower_yaw_deg") or "nan") for r in tel])) if "follower_yaw_deg" in tel[0] else None
    Gv = np.gradient(G, tt, axis=0)

    def ara(x, Y):
        return np.stack([np.interp(x, tt, Y[:, i]) for i in range(Y.shape[1])], axis=1)

    sonuc = {"kosu": d.name, "mission_start_epoch": t0, "ofsetler": s.get("coordinate_offsets")}
    bk = d / "bizim_kestirim.csv"
    if bk.exists():
        R = _oku_csv(bk)
        y = [r for r in R if r["yayin"] == "1"]
        sonuc["kaynak"] = "bizim_kestirim.csv (E2 yayini)"
        sonuc["tur"] = len(R); sonuc["yayin"] = len(y)
        nd = {}
        for r in R:
            if r["yayin"] != "1":
                nd[r["neden"]] = nd.get(r["neden"], 0) + 1
        sonuc["yayinlanmayan"] = nd
        if not y:
            return sonuc
        te = np.array([float(r["t"]) for r in y]) - t0
        P = np.array([[float(r[f"p{q}"]) for q in "xyz"] for r in y])
        V = np.array([[float(r[f"v{q}"]) for q in "xyz"] for r in y])
        PF = np.array([[float(r[f"f{q}"]) for q in "xyz"] for r in y])
        sonuc["takipci_konum_farki_m_medyan"] = round(float(np.median(np.linalg.norm(PF - ara(te, Fp), axis=1))), 4)
    else:
        cl = _oku_csv(d / "control_log.csv")
        if yaw is None:
            raise SystemExit("telemetride follower_yaw_deg yok")
        sonuc["kaynak"] = "control_log.csv yeniden kurulum (Y7: CONTROL_FRAME=level, p = p_f + Rz(psi) e_level)"
        te_all = np.array([float(r["t"]) for r in cl]) - t0
        E = np.array([[float(r[f"est_{q}"]) for q in "xyz"] for r in cl])
        nd = np.array([int(r["no_det"]) for r in cl]); co = np.array([int(r["coasting"]) for r in cl])
        m = (te_all >= tt[0]) & (te_all <= tt[-1]) & ((nd <= KAYIP_SAYAC_ESIGI) | (co > 0)) & (np.abs(E).sum(axis=1) > 0)
        sonuc["tur"] = int(len(cl)); sonuc["yayin"] = int(m.sum())
        te, E = te_all[m], E[m]
        ps = np.interp(te, tt, yaw)
        c, s_ = np.cos(ps), np.sin(ps)
        r_ned = np.stack([c * E[:, 0] - s_ * E[:, 1], s_ * E[:, 0] + c * E[:, 1], E[:, 2]], axis=1)
        P = ara(te, Fp) + r_ned
        vt_fwd = np.array([float(r["vt_fwd_ekf"]) for r in cl])[m]
        gv = ara(te, Gv)
        sonuc["hedef_ileri_hiz_farki_mps_medyan"] = round(float(np.median(np.abs(vt_fwd - (c * gv[:, 0] + s_ * gv[:, 1])))), 3)
        V = None
    sure = te[-1] - te[0] if len(te) > 1 else float("nan")
    sonuc["yayin_hz"] = round(float((len(te) - 1) / sure), 2) if sure and sure > 0 else None
    sonuc["yayin_orani"] = round(sonuc["yayin"] / max(1, sonuc["tur"]), 4)
    hata = np.linalg.norm(P - ara(te, G), axis=1)
    ilk = te <= te[0] + ilk_s
    sonuc.update(
        konum_farki_m={"medyan": round(float(np.median(hata)), 3), "rmse": round(float(np.sqrt(np.mean(hata ** 2))), 3),
                       "p95": round(float(np.percentile(hata, 95)), 3), "n": int(len(hata))},
        ilk_saniyeler={"s": ilk_s, "medyan": round(float(np.median(hata[ilk])), 3), "en_buyuk": round(float(np.max(hata[ilk])), 3),
                       "n": int(ilk.sum())},
        eksen_ortalama_fark_m=[round(float(v), 3) for v in np.mean(P - ara(te, G), axis=0)])
    if V is not None:
        sonuc["hiz_farki_mps_medyan"] = round(float(np.median(np.linalg.norm(V - ara(te, Gv), axis=1))), 3)
    return sonuc


def main():
    _reexec_fast_msgpack()
    ap = argparse.ArgumentParser(description="E2 capraz zincir: bizim algi+kestirim -> Elastic-Tracker (kopru --hedef bizim)")
    ap.add_argument("--parkur"); ap.add_argument("--port", type=int, default=VARSAYILAN_PORT)
    ap.add_argument("--no-plot-show", action="store_true"); ap.add_argument("--no-asl", action="store_true")
    ap.add_argument("--fast-msgpack", action="store_true")
    ap.add_argument("--dogrula", nargs="+", metavar="KOSU_DIZINI", help="cevrimdisi: yayin hizi + kestirim-GT farki")
    ap.add_argument("--ilk-s", type=float, default=5.0)
    a = ap.parse_args()
    if a.dogrula:
        for d in a.dogrula:
            print(json.dumps(dogrula(d, a.ilk_s), ensure_ascii=False))
        return 0
    if not a.parkur:
        ap.error("--parkur gerekli")
    return kos(a)


if __name__ == "__main__":
    raise SystemExit(main())
