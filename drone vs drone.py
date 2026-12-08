import airsim
import time
import numpy as np
from threading import Thread, Event, Lock, Condition
import os
# Kütüphane çakışması hatasını (OMP Error #15) önlemek için:
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ============================== CALISTIRMA AYARLARI ==============================
# Argumansiz calistirmada asagidaki VARSAYILAN_* degerleri kullanilir; komut satiri ile secilebilir:
#   python "drone vs drone.py" --yontem sparse10 --parkur kacis_E2_zikzak_L2 --kontrol envelope
#   python "drone vs drone.py" --liste          (parkurlari listeler)
# Oncelik: komut satiri > ortam degiskeni (parkur/SHA araclari) > VARSAYILAN_*.
#
# 1) EKF / OLCUM YONTEMI (gevsek bagli fuzyon EKF, dunya cercevesi; makaledeki karsilastirma kollari)
#    both      : mono + stereo HER KARE (varsayilan)
#    sparse10  : her kare mono, stereo ~10 karede bir (1.0 s; 10 FPS'te)
#    sparse20  : her kare mono, stereo ~20 karede bir (2.0 s)
#    stereo    : yalniz stereo olcumu
#    mono_init : ilklendirici stereo (W ogrenilene kadar), sonra yalniz mono
VARSAYILAN_YONTEM = "both"       # en dogru: canli RMSE 0.228 m (sparse10 0.435, sparse20 0.506, mono_init 0.767, stereo 0.233)
# 2) PARKUR: None -> serbest takip (dosyanin kendi hedef ucusu); bir ad (TIRNAK icinde) -> o parkur.
#    Tam liste ve aciklamalar: python "drone vs drone.py" --liste
#    Yavas test rotalari (1-2 m/s, gercek sokaklar):
#      "test_01_dogu_referans" ... "test_21_45derece_saf_dalga"  (duz, aci, tirmanis, kavsak, zikzak, dalga)
#      "test_16_kombine_tum_davranislar" (hepsi tek rotada), "test_17_guney_ters_donus" (hedef geri doner)
#      (test_18 dongusel: GOZETIMSIZ kosmayin, carpisma kaydi var)
#    Cevik rotalar (3-6 m/s):
#      "cevik_C1_hiz_kademesi", "cevik_C2_s_donus", "cevik_C3_keskin_kavsak", "cevik_C4_dikey_dalga", "cevik_C5_kombine"
#    Kacis rotalari (platform sinirinda, L1 kolay -> L4 zor):
#      "kacis_E1_hiz_L1..L4"      hiz patlamasi 6/8/10/12 m/s
#      "kacis_E2_zikzak_L1..L4"   6 m/s zikzak, yanal ivme 2-5 m/s^2
#      "kacis_E3_dalis_L1..L4"    dikey dalga, v_z 2-4.5 m/s
#      "kacis_E4_kose_L1..L3"     90 der kose 4/5/6 m/s
#      "kacis_E5_geri_L1..L4"     hedef durup takipciye geri gelir (L4: altindan gecer)
#      "kacis_E6_dik_L1..L3"      kavsakta durup yana ani kacis 4/6/8 m/s
#      "kacis_E7_tirmanis_L1..L4" dikey tirmanis 2-5 m/s
#      "kacis_E8_fren_L1..L3"     6/8/10 m/s'den tam durus
#    Ornek: VARSAYILAN_PARKUR = "kacis_E2_zikzak_L2"
VARSAYILAN_PARKUR = "kacis_E2_zikzak_L4"   # en iyi takip ornegi: J 0.05, %100 tespit (None = serbest takip)
# 3) KONTROL: envelope (kalibre: olculen platform zarfi, RSS mesafe, kenar korumasi, kamera t_d, coast ...)
#             legacy   (kalibrasyon oncesi sinirlar; ablasyon kolu)
VARSAYILAN_KONTROL = "envelope"
# 4) DEDEKTOR (drone_detection/<ad>/weights/best.pt): HBB = eksen hizali kutu, OBB = yonlu kutu
#    yolo26l_v2 (YOLO26-L HBB, varsayilan) | yolo26l_hbb_tiny_drone | yolo26l_p2_hbb_tiny_drone (P2 kafa)
#    yolo11l_v2 (YOLO11-L HBB) | yolo11l_hbb_tiny_drone | yolo11l_obb_tiny_drone (YOLO11-L OBB)
#    yolo11_egitimi (YOLO11 P2 kucuk) | yolo11_tiny_uav (YOLO11-X P2) | rtdetr_egitimi (RT-DETR-L)
VARSAYILAN_DEDEKTOR = "yolo26l_v2"
DEDEKTORLER = ["yolo26l_v2", "yolo26l_hbb_tiny_drone", "yolo26l_p2_hbb_tiny_drone", "yolo11l_v2",
               "yolo11l_hbb_tiny_drone", "yolo11l_obb_tiny_drone", "yolo11_egitimi", "yolo11_tiny_uav", "rtdetr_egitimi"]

YONTEM_ORTAMI = {
    "both": {"FUSION_SENSORS": "both", "STEREO_DUTY_CYCLE": "0"},
    "sparse10": {"FUSION_SENSORS": "both", "STEREO_DUTY_CYCLE": "1", "STEREO_REFRESH_S": "1.0",
                 "STEREO_BURST_FRAMES": "1", "STEREO_ASPECT_TRIGGER": "9"},
    "sparse20": {"FUSION_SENSORS": "both", "STEREO_DUTY_CYCLE": "1", "STEREO_REFRESH_S": "2.0",
                 "STEREO_BURST_FRAMES": "1", "STEREO_ASPECT_TRIGGER": "9"},
    "stereo": {"FUSION_SENSORS": "stereo", "STEREO_DUTY_CYCLE": "0"},
    "mono_init": {"FUSION_SENSORS": "mono_init", "STEREO_DUTY_CYCLE": "0"},
}
CALISTIRMA = {"parkur": VARSAYILAN_PARKUR, "liste": False, "parkur_args": []}


def _calistirma_ayarlari():
    """Yalniz dogrudan calistirmada: argumanlari ortam degiskenlerine yazar (asagidaki sabitler ortamdan okunur)."""
    import argparse
    ap = argparse.ArgumentParser(description="Drone-drone gorsel takip (gevsek bagli fuzyon EKF)")
    ap.add_argument("--yontem", choices=list(YONTEM_ORTAMI), help=f"EKF/olcum yontemi (varsayilan {VARSAYILAN_YONTEM})")
    ap.add_argument("--parkur", help="parkur adi; verilmezse VARSAYILAN_PARKUR (None = serbest takip)")
    ap.add_argument("--kontrol", choices=["envelope", "legacy"], help=f"kontrol ayari (varsayilan {VARSAYILAN_KONTROL})")
    ap.add_argument("--dedektor", choices=DEDEKTORLER, help=f"dedektor modeli (varsayilan {VARSAYILAN_DEDEKTOR})")
    ap.add_argument("--ctrl-set", help='tek tek sabit gecersiz kilma, or. "SAFE_DISTANCE=8,GAP_MAX_M=14"')
    ap.add_argument("--liste", action="store_true", help="parkurlari listele ve cik")
    a, rest = ap.parse_known_args()
    if a.yontem:
        os.environ.update(YONTEM_ORTAMI[a.yontem])
    elif not any(k in os.environ for k in ("FUSION_SENSORS", "STEREO_DUTY_CYCLE")):
        os.environ.update(YONTEM_ORTAMI[VARSAYILAN_YONTEM])
    if a.kontrol:
        os.environ["CONTROL_LIMITS"] = a.kontrol
    if a.ctrl_set is not None:
        os.environ["CTRL_SET"] = a.ctrl_set
    if a.dedektor:
        os.environ["DEDEKTOR"] = a.dedektor
    CALISTIRMA.update(parkur=a.parkur or VARSAYILAN_PARKUR, liste=a.liste, parkur_args=rest)


if __name__ == "__main__":
    _calistirma_ayarlari()
    if CALISTIRMA["liste"] or CALISTIRMA["parkur"]:
        # Parkur kosusu: agir kutuphaneler (cv2/torch/matplotlib-Tk) BU modulde yuklenmeden dogrudan
        # parkur_sistemi/run_parkur.py'ye gecilir; o, bu dosyayi TEK KEZ modul olarak yukler.
        # (Iki kez yuklemek iki ayri Tk durumu yaratip "Tcl_AsyncDelete ... wrong thread" ile cokertiyordu.)
        import runpy
        import sys
        _rp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parkur_sistemi", "run_parkur.py")
        sys.path.insert(0, os.path.dirname(_rp))   # run_parkur kendi klasorunden parkur_runtime'i ice aktarir
        os.environ["PARKUR_ADI"] = CALISTIRMA["parkur"] or ""
        sys.argv = [_rp, "--list"] if CALISTIRMA["liste"] else (
            [_rp, "--parkur", CALISTIRMA["parkur"]] + list(CALISTIRMA["parkur_args"]))
        runpy.run_path(_rp, run_name="__main__")
        sys.exit(0)

import cv2
import torch
from models.matching import Matching
from models.utils import frame2tensor

# Otomatik uçuş için math kütüphanesi
import math

# RMSE karşılaştırma grafiği için matplotlib
import matplotlib
try:
    matplotlib.use('TkAgg')
    
except:
    pass
import matplotlib.pyplot as plt

# YOLO Entegrasyonu için
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
    # Ultralytics analitigi (settings sync=True) ilk predict'te arka planda
    # HTTPS istegi atar; DNS takilinca Windows'ta ayni anda yapilan
    # getaddrinfo cagrilarini (ornegin yeni AirSim baglantisi) saniyelerce
    # bekletiyordu. Yalniz bu surec icin kapatilir; global ayara dokunulmaz.
    try:
        from ultralytics.utils.events import events as _ultralytics_events
        _ultralytics_events.enabled = False
    except Exception:
        pass
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    print("UYARI: 'ultralytics' kütüphanesi bulunamadı!")
    print("Drone tespiti için: pip install ultralytics")

# ==================== PARAMETRELER ====================
# Hedef Drone (Target) Parametreleri - Manuel Kontrol
TARGET_ALTITUDE = -25.0      # Başlangıç yüksekliği (negatif = yukarı) - ağaçların üzerinde kal
MANUAL_SPEED = 8.0            # Manuel kontrol hızı (m/s)
MANUAL_VERTICAL_SPEED = 3.0   # Dikey hareket hızı (m/s)

# Takip Edici Drone Parametreleri
FOLLOW_HEIGHT_OFFSET = 1.0    # Takipçinin hedeften ne kadar yukarıda olacağı (metre, pozitif değer = daha yüksek)
FOLLOWER_ALTITUDE = TARGET_ALTITUDE - FOLLOW_HEIGHT_OFFSET     # Takip edici başlangıç yüksekliği
FOLLOW_MAX_SPEED = 12.0       # Takip edicinin maksimum hızı (m/s)
SAFE_DISTANCE = 6.0          # Hedef ile takip edici arası istenen mesafe (m)
FOLLOW_DISTANCE_TOLERANCE = 0.5  # Mesafe toleransı (m)

# LQR (Linear Quadratic Regulator) Kontrol Parametreleri
# Durum-uzay modeli: x = [konum_hatasi, integral_hata], giris u = hiz komutu
# Surekli zaman CARE cozumu (yaklasim):
#   ki_eff = sqrt(Q_int / R)
#   kp_eff = sqrt((2*sqrt(R*Q_int) + Q_pos) / R)
# Asagidaki agirliklar eski PID kazançlarini (kp~0.25/ki~0.01 ve kp~1.0/ki~0.05)
# yaklasik olarak yeniden uretir; tracking davranisi degismeden kalir.
LQR_R           = 1.0         # Kontrol eforu cezasi (her eksen)
LQR_Q_POS_XY    = 0.0425      # XY pozisyon agirligi  (eski kp~0.25)
# INTEGRAL (tip-2 takip): hiz komutu -> konum bir integrator oldugundan PI ile
# rampa girdide kararli-durum hatasi SIFIRDIR. Eski q_int=1e-4 (ki=0.01) ve
# max_integral=5 ile integral katkisi en fazla 0.05 m/s idi; 1.5 m/s hedefte
# e = v/kp ~ 6 m hata kaliyor, takipci 6 m yerine ~12 m'de duruyordu.
# q_int=0.01 (ki~0.1) ve max_integral=15 (<=1.5 m/s) modular surumde dogrulandi.
LQR_Q_INT_XY    = 1.0e-2      # XY integral agirligi  (eski 1e-4, ki~0.01)
LQR_Q_POS_Z     = 1.2         # Z  pozisyon agirligi  — yukseltildi (hizli tepki)
LQR_Q_INT_Z     = 5.0e-4      # Z  integral agirligi  — DUSURULDU (windup azalt)
LQR_MAX_INTEGRAL = 15.0       # XY icin integral siniri (anti-windup; eski 5.0)
LQR_MAX_INTEGRAL_Z = 1.0      # Z icin daha sikı integral siniri (windup engelle)

# FIZIKSEL PARAMETRELER (Pinhole Camera Model)
REAL_TARGET_WIDTH = 0.98      # Ucus verisinden kalibre (bkz. CAMERA_FOV notu):
                              # f*W=756 (mono) ve f=772 (stereo) kesisiminden
                              # W=0.98 m — AirSim default quadrotor mesh
                              # genisligi ile uyumlu. Sistem stereo'dan W'yi
                              # ayrica OGRENIR (hibrit guven kapisi); bu deger
                              # guvenilir ornek toplanana kadar prior'dir.
# HIBRIT KATI MOD: hedefin gercek boyu BILINMEZ kabul edilir. Mono, stereo'dan
# ogrenilen W guven kapisini gecene kadar HIC olcum uretmez (REAL_TARGET_WIDTH
# bootstrap'i devre disi) ve sistem STEREO modda kalip W ogrenmeye calisir.
# False -> eski davranis (mono, kapı acilana kadar REAL_TARGET_WIDTH kullanir).
MONO_REQUIRES_STEREO_W = True
# Adaptif genislik guven kapisi: ogrenilen W ancak yeterli VE dusuk-varyansli
# ornekle (goreli std bu esigin altinda) mono'da kullanilir; aksi halde bootstrap.
ADAPTIVE_W_MAX_REL_STD = 0.15
FRAME_WIDTH = 1920            # Goruntu genisligi (piksel)
FRAME_HEIGHT = 1080           # Goruntu yuksekligi (piksel)
CENTER_X = FRAME_WIDTH / 2    # Goruntu merkezi X
CENTER_Y = FRAME_HEIGHT / 2   # Goruntu merkezi Y

# Stereo Kamera Parametreleri (settings.json ile uyumlu)
# left_cam Y: -0.125, right_cam Y: +0.125 => baseline 0.25 m
CAMERA_FOV = 102.43           # EFEKTIF (kalibre) yatay FOV — f ~= 772 px.
                              # settings.json nominal 90 der; ancak Unreal,
                              # SceneCapture'i aspect-ratio kisiti nedeniyle
                              # farkli efektif FOV ile render eder (bilinen
                              # AirSim davranisi). Deger, ucus verisinden IKI
                              # BAGIMSIZ kanalla kalibre edildi:
                              #   mono : meas=1.269xGT -> f*W = 756 (n=21)
                              #   stereo: meas=1.244xGT -> f*b/0.25 -> f=772 (n=7)
                              # Kesisim: f=772 px, W=0.98 m (AirSim default
                              # quadrotor genisligiyle uyumlu). Dogrulama:
                              # stereo_static_calibration.py (bearing testi
                              # f'i b ve W'den bagimsiz olcer).
STEREO_BASELINE_M = 0.25      # Kameralar arasi mesafe (metre)
# Kamera montaj ofseti (settings.json: left_cam X=0.4, Y=-0.125, Z=0).
# Vizyon olcumu KAMERA merkezinden, ground-truth ise GOVDE merkezleri
# arasindan olculur; lever-arm duzeltmesi yapilmazsa ~0.4 m sistematik
# bias olusur.
CAM_OFFSET_X_BODY = 0.4       # m, kamera govde merkezinin onunde
CAM_OFFSET_Y_BODY = -0.125    # m, sol kamera govde merkezinin solunda
MIN_DISPARITY_PX = 2.0        # Stereo derinlik icin minimum ayrisma (piksel)
CAMERA_UPDATE_RATE = 20.0     # Kamera guncelleme hizi (Hz)
GLUE_INTERVAL_FRAMES = 1      # LightGlue her STEREO frame'inde calissin.
# PARALEL CAPTURE: simGetImages (2x1080p ~115 ms, Unreal render+aktarim)
# ayri bir thread'de surekli calisir; isleme dongusu her zaman EN TAZE kareyi
# alir. Kare basina algoritma ve GT eslemesi aynidir (GT yine goruntuyle ayni
# anda, capture thread'inde orneklenir); yalnizca capture beklemesi gizlenir.
# False -> eski sirali dongu.
PIPELINED_CAPTURE = True
# AirSim es zamanli simGetImages isteklerini paralel isler (olcum: 1 thread
# 7.8, 2 thread 14.1, 3 thread 20.6 kare/s; gecikme ~122->139 ms). 2 thread
# isleme hizini (~7 stereo / ~14 mono FPS) karsilar ve en taze kareyi
# yaslandirmaz. Kareler sirasiz bitebilir; en gec BASLAYAN tutulur.
CAPTURE_THREADS = 1
# ASL (EuRoC MAV) KAYDI: dizin verilirse capture thread'i her stereo kareyi ve
# iki dronun GT pozunu <dizin>/mav0 altina EuRoC formatinda yazar (asl_recorder.py).
# Kayit acikken sag kamera her karede cekilir (cam0/cam1 senkron). Yalniz
# PIPELINED_CAPTURE=True ile calisir. None -> kayit yok.
ASL_RECORD_DIR = None
ASL_GRAYSCALE = False   # True: EuRoC gibi mono8 PNG; False: renkli (algoritmanin gordugu)
ASL_SUMMARY = None
# EKRAN THREAD'I: imshow + waitKey (~15 ms/kare) ayri thread'de; isleme dongusu
# yalnizca cizilmis kareyi teslim eder. Q tusu / pencere kapatma ayni calisir.
DISPLAY_IN_THREAD = True
                              # Onceki deger 3'tu: aradaki 2 frame mono
                              # fallback'e dusuyor, stereo/mono bias farki
                              # olcum dizisinde 3-frame periyotlu salinim
                              # (jitter) uretiyordu. Kamera dongusu zaten
                              # ~5 Hz (YOLO darbogazi); glue maliyeti tasinabilir.

# GORUNTU ISLEME VE TAKIP PARAMETRELERI
DETECTION_TIMEOUT = 0.4       # Tespitin ne kadar sure gecerli sayilacagi (saniye)
RMSE_OUTLIER_M = 8.0          # |est - gt| bu kadar metreyi gecerse RMSE'ye katma
rmse_outlier_count = [0]      # disarida birakilan olcum sayisi (raporlanmali)
POS_TOL_X = 0.3               # m, ileri/geri hata bandı (deadband)
POS_TOL_Y = 0.25              # m, yan hata bandı
POS_TOL_Z = 0.25              # m, yükseklik hata bandı
DEPTH_EMA_ALPHA = 0.25        # Derinlik için üstel ortalama katsayısı (0-1 arası, düşükse daha yumuşak)
DEPTH_MEDIAN_WINDOW = 5       # Derinlik medyan penceresi (ani sıçramaları yumuşatır)
DEPTH_RANGE_MIN = 0.5         # m, geçerli minimum menzil
DEPTH_RANGE_MAX = 40.0        # m, geçerli maksimum menzil

# YOLO dilimleme (sahi benzeri) parametreleri
USE_SLICE_INFERENCE = True    # 1080p yerine 4 slice ile tespit
SLICE_ROWS = 2
SLICE_COLS = 2
SLICE_OVERLAP = 0.25          # Dilimler arasi bindirme orani (0-1).
                              # 0.10 yetersizdi: 2x2 dilim siniri tam goruntu
                              # merkezinden gecer ve kontrolcu hedefi merkezde
                              # tutar; yakin mesafede kutu dilim kenarindan
                              # kirpilip w_px kuculuyor, mono derinlik ani
                              # sicriyordu.
YOLO_SLICE_IMG_SIZE = 640     # Dilim icin img size (performans/kalite)
YOLO_CONF_THRES = 0.25
YOLO_IOU_THRES = 0.5

# Basit takip (BoT-SORT yerine) parametreleri
MIN_CONSEC_FRAMES = 1
# TRACK_INIT_CONF: YENI iz baslatma (kayip sonrasi yeniden kilit) icin en dusuk YOLO guveni; iz SURDURME
#   YOLO_CONF_THRES (0.25) ile devam eder (histerezis; ByteTrack, Zhang vd. 2022). 0 = eski davranis.
#   Kanit (6 Eki, 320 kosu / 707 yeniden kilit): yarisi < 0.47 guvenle; kosudaki dusuk guvenli (<0.5) yeniden
#   kilit 0 / 1-2 / 3+ -> GT'den >3 m sapan olcum %0.49 / %1.54 / %3.51. MIN_CONSEC_FRAMES ile M-of-N dogrulama.
TRACK_INIT_CONF = 0.0
TRACK_IOU_THRESHOLD = 0.3
TRACK_TIMEOUT_SEC = 0.5
TRACK_STABLE_IOU = 0.1
MAX_JUMP_RATIO = 2.5
CANDIDATE_IOU_THRESHOLD = 0.1
# YALNIZ TAZE KUTUDAN OLCUM: tracker hedefi bu karede eslestiremezse son kilitli
# kutuyu (TRACK_TIMEOUT_SEC boyunca) geri dondurur. Bu kutu takip surekliligi ve
# goruntuleme icindir; olcum olarak kullanilirsa bayat mesafe her karede "yeni"
# sayilir. Gozlem (test_20): 2 s boyunca meas_x=9.20 m sabit, GT 5.8->5.6 m.
# Ayrica 0.1<=IoU<0.3 dalinda LAST_SEEN yenilenip kutu donduruluyordu (bayat kutu
# zaman asimina hic ugramiyordu); artik kutu en iyi eslesmeyle guncellenir.
TRACK_MEASURE_ONLY_FRESH = True
# ILISKILENDIRME: "iou" (eski) yalniz IoU>=0.3 ile eslestirir; dusuk kare hizinda /
# hizli harekette IoU coker ve tracker gercek tespiti reddedip eski kutuyu
# TRACK_TIMEOUT_SEC boyunca tutar (test_20 canli: tespit %60). "center": IoU>=0.3
# VEYA (merkez sicramasi <= TRACK_CENTER_GATE * kutu boyu VE alan orani
# [1/TRACK_AREA_RATIO_MAX, TRACK_AREA_RATIO_MAX]); adaylar merkez mesafesine gore.
TRACK_ASSOC_MODE = "center"
TRACK_CENTER_GATE = 1.0
TRACK_AREA_RATIO_MAX = 2.0
TARGET_BOX_FRESH = False
ROI_SCALE = 1.0
NMS_IOU_THRES = 0.4

# Stereo eslestirme - drone disi keypointleri ele (kontaminasyon temizligi)
# NOT: Aktif dedektor artik HBB (detect) — res.obb None doner, dolayisiyla bu
# bayrak fiilen ETKISIZDIR ve _build_target_mask her zaman erode'lu HBB yoluna
# duser. Arka plan temizligini tek basina STEREO_BOX_ERODE_RATIO saglar.
# Ileride tekrar bir OBB modeline gecilirse bayrak kendiliginden devreye girer.
STEREO_USE_OBB_MASK = True       # OBB varsa noktalari polygon mask ile sec
STEREO_BOX_ERODE_RATIO = 0.10    # HBB kenarlarindan %10 erode (arka plan azaltma)
STEREO_HIST_BIN_PX = 1.0         # Disparity histogram bin (px)
STEREO_PEAK_HALF_WIDTH_PX = 2.5  # Peak etrafindaki yarim sera (px)
STEREO_MIN_PEAK_POINTS = 4       # Peak cluster'inda min nokta sayisi
# DISPARITY TAHMINCISI: "nearest_cluster" (eski) en buyuk disparity'li gecerli
# kumeyi secer -> dronun kameraya en yakin parcasini (arka rotorlar) olcer,
# derinligi kucultur, W'yi dusuk ogretir. "mad_median": hedef maskesi +
# epipolar icindeki noktalarin MAD ile ayiklanmis medyani. GT etiketli EuRoC
# setinde (n~50, 4.7-14 m): Z bias -2.46% -> -1.27%, std 4.68% -> 3.73%,
# W/W_eff 0.975 -> 0.987; <6.5 m'de bias -5.9% -> -2.9%.
STEREO_DISPARITY_ESTIMATOR = "mad_median"  # canli test_04 baslangicinda: GT disp 15.3 px; eski 18.2-19.1 (Z -17%), MAD 15.7-17.0
STEREO_MAD_K = 2.5
# CAPRAZ-MODAL TUTARLILIK: W guvenilir olduktan sonra stereo derinligi mono
# derinliginden (Z = f*W/w) bu goreli farktan fazla saparsa stereo olcumu
# reddedilir (mono kullanilir, W ogrenimine de girmez). Stereo mono'yu kalibre
# eder, mono da stereo aykiri degerlerini yakalar. Gozlem (test_04): ham stereo
# rel. hata medyan 2.6%, p95 8.1%, ama %1.8'i >%25 (29.5 m'ye varan) ve EKF'yi
# bozuyordu (mono anlarinda EKF std 1.12 m, ham mono std 0.23 m). 0 -> kapali.
STEREO_MONO_CONSISTENCY = 0.25
# SEYREK + OLAY TETIKLEMELI STEREO: W guvenilir olduktan sonra stereo (karede
# ~110 ms SuperGlue, gecikme ~280 ms) her karede degil, STEREO_REFRESH_S'de bir
# STEREO_BURST_FRAMES kare calisir; ayrica kutunun en/boy orani son stereodan beri
# STEREO_ASPECT_TRIGGER kadar degistiyse (bakis acisi -> gorunur W degisimi)
# hemen tetiklenir. Gerekce: ogrenilmis W ile mono yakin mesafede stereo kadar
# dogru (6-7 m medyan |hata| mono 0.12-0.16 / stereo 0.14-0.17 m, bias ayni
# isarette ve yakin -> karisik olcumde testere disi beklenmez). False -> eski.
# Seyrek stereo: her karede mono + her STEREO_REFRESH_S'de STEREO_BURST_FRAMES kare stereo
# (10 FPS'te 1.0 s ~ 10 karede bir, 2.0 s ~ 20 karede bir). Ortam degiskeniyle ablasyon.
STEREO_DUTY_CYCLE = os.environ.get("STEREO_DUTY_CYCLE", "0") == "1"   # ZNCC ~2 ms; cevrimdisi RMSE'de her kare stereo en iyiydi (NEES bakilmamisti)
STEREO_REFRESH_S = float(os.environ.get("STEREO_REFRESH_S", "2.0"))
STEREO_BURST_FRAMES = int(os.environ.get("STEREO_BURST_FRAMES", "2"))
STEREO_ASPECT_TRIGGER = float(os.environ.get("STEREO_ASPECT_TRIGGER", "0.15"))   # >=9: tetik kapali
# Kutu yuksekligi 20-30 px; +-1 px titresim en/boy oraninda ~%4 oynama yapar.
# Ilk denemede (%10, ham oran) 188 patlamanin 186'si gurultuyle tetiklendi.
# Oran EMA ile yumusatilir ve iki tetik arasinda en az bu sure beklenir.
STEREO_ASPECT_EMA_ALPHA = 0.2
STEREO_ASPECT_MIN_GAP_S = 0.5
# Seyrek mod W YAKINSADIKTAN sonra baslar: guven kapisi (5 ornek) mono'yu acmak
# icin yeterli, stereoyu azaltmak icin degil. Gozlem (test_01): kapida hemen
# seyreklesince W ilk 5 ornekte donup kaldi (0.978), bias -0.19 -> -0.46 m.
STEREO_DUTY_MIN_W_SAMPLES = 20
# FIZIKSEL TUTARLILIK + YENILIK TETIKLI STEREO: seyrek modda mono hatalari
# (orn. YOLO kutusu hedefin bir kismini kapsar -> test_20: 6.0 m yerine 9.7 m)
# stereo ile ortulmez. Mono derinligi son kabul edilen derinlikten (EMA) bu
# goreli farktan fazla saparsa olcum reddedilir ve hemen stereo istenir
# (100 ms'de 6 -> 9.7 m = 37 m/s goreli hiz, fiziksel olarak imkansiz).
# Ust uste MONO_REJECT_MAX_STREAK red sonrasi (gercek sicrama / yeniden kilit)
# olcum kabul edilir ve referans sifirlanir. 0 -> kapali.
MONO_PLAUSIBILITY_GATE = 0.15
# STEREO ESLESTIRICI: "zncc" alan tabanli (sol kutu ic bolge sablonu, sag epipolar
# seritte ZNCC + parabol alt-piksel). "superglue" eski nokta tabanli (ROI upscale +
# MAD-medyan ile). Ablasyon (akademik_notlar/2026-10-02): ZNCC 4.7-20 m'de %93-100
# basari, aykiri yok, ~2 ms; SuperGlue ~9 m otesinde cokuyor, ~110 ms.
STEREO_MATCHER = "zncc"
ZNCC_TEMPLATE_INNER = 0.5     # kutunun ic orani (arka plan pikselini azaltir)
ZNCC_MAX_DISP_PX = 120
ZNCC_MIN_SCORE = 0.75
ZNCC_UNIQUENESS = 0.97        # ikinci tepe / en iyi tepe ust siniri
ZNCC_DISP_SIGMA_PX = 0.3      # ucus kayitlarinda olculen hata ile uyumlu
# ZNCC icin STEREO/MONO mod esikleri. ESKI (22/18 m + genel olcek esikleri 0.025/0.035)
# SuperGlue'nun ~9 m'de coktugu doneme gore kalmisti: ASL yeniden oynatmada ZNCC 18-21 m'de
# %97, 21-30 m'de %100 eslesme (MAD 0.31 / 0.68 m) verirken, 18-21 m'de kutu olcegi
# (medyan 0.033) STEREO'ya donus esiginin (0.035) altinda kaldigi icin stereo ~16-22 m
# bandinda yapay olarak KILITLENIYORDU (C5: 38 karenin 10'unda stereo, kestirim +1.1 m).
# Yeni: esikler ZNCC kabiliyetine (dedektor ~25 m'de zaten kaybeder). Eski: ZNCC_MODE_LEGACY=1.
ZNCC_MODE_LEGACY = os.environ.get("ZNCC_MODE_LEGACY", "0") == "1"
ZNCC_FAR_Z_M = 22.0 if ZNCC_MODE_LEGACY else 35.0
ZNCC_NEAR_Z_M = 18.0 if ZNCC_MODE_LEGACY else 30.0
ZNCC_TINY_SCALE_TH = None if ZNCC_MODE_LEGACY else 0.015     # None: genel TINY_SCALE_TH
ZNCC_STEREO_SCALE_TH = None if ZNCC_MODE_LEGACY else 0.020
# FUZYON: "switch" (eski) her karede ya stereo ya mono 3D konum -> 6 durumlu KF, W
# filtre disinda. "loose_k": gevsek bagli fuzyon EKF, durum [p, v, k],
# k = W_gercek / W0; mono her kare h = (p - l)/k + l, stereo h = p (l: kamera
# kol mesafesi). Stereo FUSION_K_FREEZE_S'den uzun gelmezse k Schmidt ("consider")
# modunda dondurulur (stereosuz k ile Z ayristirilamaz; dondurulmazsa cevrimdisi
# testte RMSE 4 m'ye iraksadi).
# VARSAYILAN YAPILANDIRMA (3 Eki 2026, canli dogrulandi; 6 parkur, cevik RMSE 0.27-0.37 m,
# NEES 1.0-2.6): gecikme telafisi + dunya cercevesi + Gauss-Markov kutu-merkezi sapmasi +
# NIS kapisi (16.3) + CWNA (q_psd 1.0) + ZNCC mod esikleri 35/30 m. Her bilesen ortam
# degiskeniyle kapatilabilir (ablasyon): FUSION_DELAY_COMP=0, FUSION_FRAME=body,
# FUSION_GM_BIAS=0, FUSION_NIS_GATE=0, FUSION_Q_MODEL=dwna, ZNCC_MODE_LEGACY=1.
FUSION_MODE = "loose_k"
FUSION_K_RW_SIGMA = float(os.environ.get("FUSION_K_RW_SIGMA", "0.02"))  # k rastgele yuruyus (1/sqrt(s)); bakis acisiyla W degisimi; SHA adayi
# Karsilastirilan yontemler (makale): "both" = gevsek fuzyon (mono + stereo, her kare ya da
# STEREO_DUTY_CYCLE ile seyrek), "stereo" = yalniz stereo olcumu, "mono_init" = ilklendirici
# stereo (W ve k ogrenilene kadar, >= STEREO_DUTY_MIN_W_SAMPLES ornek) ardindan YALNIZ mono
# takip; sag kamera artik istenmez (FPS kazanci: tracking_stats cam_* alanlarinda kayitli).
FUSION_SENSORS = os.environ.get("FUSION_SENSORS", "both")
FUSION_K_INIT_SIGMA = 0.05
FUSION_K_FREEZE_S = 2.5
# Uyarlamali R (yenilik tabanli, Mohamed & Schwarz 1999): her sensor (mono/stereo) icin
# eksen-eksen C = EMA(y^2) tutulur; R = max(R_nominal, C - diag(H P- H^T)). Tek yonlu
# (yalniz sisirir), tek aykiri y^2 <= 9*S ile kirpilir. Donuslerde ham yan hata
# 0.04 -> 0.10-0.19 m buyurken sabit R (~0.05 m) filtreyi asiri guvenli yapiyordu.
FUSION_ADAPTIVE_R = os.environ.get("FUSION_ADAPTIVE_R", "0") == "1"   # ablasyon; KAPALI: canli A/B (2 Eki) yan hata std C2 0.16->0.40 m, filtreyi hantallastiriyor
FUSION_AR_ALPHA = 0.1            # EMA katsayisi (~10 olcum penceresi)
# Gecikmeli olcum telafisi: olcum ~90 ms once cekilmis kareden gelir, filtre ise
# EKF_EGO_YAW_COMPENSATION ile SIMDIKI govde cercevesindedir. Telafi: olcum ve R
# cekim->simdi yaw farki kadar dondurulur; olcum modeli h = p - tau*v (tau = gecikme).
FUSION_DELAY_COMP = os.environ.get("FUSION_DELAY_COMP", "1") == "1"
# Degerlendirme GT'si goruntu zaman damgasina geri tasinir (yalniz degerlendirme;
# ayrica takipcinin cekim anindaki ego yaw'ini verir).
GT_AT_IMAGE_TIME = os.environ.get("GT_AT_IMAGE_TIME", "1") == "1"
# Ayni karede mono+stereo: yan/dikey hatalar ortak kutu merkezinden -> mono yalniz ileri eksende.
FUSION_DECORR_MONO_LATERAL = os.environ.get("FUSION_DECORR_MONO_LATERAL", "0") == "1"
# Durum cercevesi: "body" (donen takipci govdesi, goreli hiz) | "world" (takipci merkezli NED,
# hedefin mutlak hizi, takipci hizi bilinen girdi; gecikme ve cekim tutumu modelde).
FUSION_FRAME = os.environ.get("FUSION_FRAME", "world")
# Gauss-Markov kutu-merkezi sapmasi (renkli, mono/stereo ortak olcum hatasi; durum genisletme).
# Canli olcum (C2): ham yan hata ~0.5 der (~4 px), hedefin goreli yaw'i ile korelasyon -0.72,
# otokorelasyon gecikme 10 karede 0.47, 20 karede 0.12 -> T ~ 1 s. SHA adaylari: T, sigma.
FUSION_GM_BIAS = os.environ.get("FUSION_GM_BIAS", "1") == "1"
FUSION_GM_TAU_S = float(os.environ.get("FUSION_GM_TAU_S", "1.0"))
FUSION_GM_SIGMA_DEG = float(os.environ.get("FUSION_GM_SIGMA_DEG", "0.5"))
# Sensor basina chi^2 yenilik (NIS) kapisi. Kisa kutu / arka plan yakalama (koyu govde koyu
# cephe onunde: kutu kismi, ZNCC sablonu bina dokusunu eslestirir -> +10 m) ani aykirilar
# uretir. test_20: her-kare stereoda kotu stereo NIS >= 57.7, iyi p99 3.3; mono kotu >= 36,
# iyi p99 7-14 -> 16.3 (chi2_3 %99.9). Ardisik FUSION_NIS_GATE_MAX_STREAK red sonra kabul
# (gercek manevrada kilitlenmeyi onler). 0 = kapali.
FUSION_NIS_GATE = float(os.environ.get("FUSION_NIS_GATE", "16.3"))
# Surec gurultusu modeli. "dwna" (eski): ayrik beyaz gurultu ivme, Q_v = dt^2 sigma_a^2 —
# ADIM BOYUNA BAGLI: kontrol dongusu kareler arasinda olcumsuz tahmin adimlari attigi icin
# toplam hiz difuzyonu ~ T*dt kuculuyor, filtre fiilen dusuk q ile calisiyordu (cevrimdisi:
# 12 Hz -> 20 Hz -> 50 Hz ile C5 RMSE 0.43 -> 0.54 -> 0.71; dongu suresi degistikce fiili q
# da degisiyordu). "cwna": surekli beyaz gurultu ivmenin TAM ayriklastirmasi,
# Q = q_psd [[dt^3/3, dt^2/2], [dt^2/2, dt]] -> adim bolunmesinden bagimsiz.
FUSION_Q_MODEL = os.environ.get("FUSION_Q_MODEL", "cwna")
FUSION_Q_PSD = float(os.environ.get("FUSION_Q_PSD", "1.0"))   # m^2/s^3; SHA adayi {0.5,1,2} (cevrimdisi: 1 ic deger, 1-2 duz)
FUSION_NIS_GATE_MAX_STREAK = int(os.environ.get("FUSION_NIS_GATE_MAX_STREAK", "5"))
# YONTEME OZGU AYAR (parametre aramasi + canli dogrulama, 5 Eki 2026; parkur_sistemi/method_presets.json,
# parkur_sonuclari/sha/RAPOR.md). Yalniz "stereo" yonteminde ayarli ic aday varsayilandan anlamli olcude
# saglam cikti (kontrol parkurlarinda RMSE -%10.1, %95 GA -19.5..-1.7; ayarlama parkurlarinda fark yok):
# yedek mono olcumu olmadigindan gecerli stereo olcumunu reddetmek daha pahali -> gevsek kapi (25).
# Diger yontemlerde fiziksel turetilmis varsayilanlar korundu. Ortam degiskeniyle acikca verilen deger onceliklidir.
METHOD_PRESETS = {"stereo": {"FUSION_GM_SIGMA_DEG": 0.25, "FUSION_NIS_GATE": 25.0, "FUSION_Q_PSD": 2.0}}
for _k, _v in METHOD_PRESETS.get(FUSION_SENSORS, {}).items():
    if _k not in os.environ:
        globals()[_k] = _v
MONO_REJECT_MAX_STREAK = 5
STEREO_DY_TOL_PX = 2.0           # Epipolar y-tolerans (px)
# STEREO ROI UPSCALE: EuRoC cozunurlugunde (752x480, f=458 px) 8 m'de hedef
# ~56 px; SuperPoint bu kadar kucuk ROI'de 0-2 nokta bulur ve stereo -> W
# ogrenimi (hibrit yapinin temeli) olur. Sol kutu bu genislikten darsa her iki
# ROI ayni oranda buyutulup eslestirilir, noktalar orijinal piksele geri
# donusturulur; disparity/epipolar/maske hesaplari orijinal koordinatta kalir.
# 0 -> kapali. Dogrulama: GT'den beklenen disparity (f*b/Z) ile karsilastirma.
STEREO_ROI_UPSCALE_BELOW_PX = 200   # EuRoC dogrulamasi: 7 m'de 11-12/12, Z hata ~%1-3
STEREO_ROI_UPSCALE_MAX = 4.0

# Yaw hiz kontrolu (hedefi gorus merkezinde tutmak icin)
# AirSim pozitif yaw'i sola (CCW) dondurur. Sadece buyuk sapmalarda yaw kullan.
YAW_RATE_KP = 1.5             # deg/s per metre (body Y sag pozitif) — yumusatildi
YAW_RATE_MAX_DEG = 15.0       # Mutlak yaw rate siniri — yumusatildi
YAW_DEADZONE_M = 1.0          # Merkezden bu mesafe icinde strafe; disinda yaw
# FRENLEMELI YAW (YAW_CONTROL_MODE="braking"): hedef aci theta=atan2(y,x) ile
#   omega = omega_LOS + sign(theta)*min(omega_max, sqrt(2*alpha*|theta|))
# sqrt terimi hedef merkeze geldiginde goreli acisal hizin SIFIR olacagi
# frenleme profilidir (asim yok -> hedef ekrandan cikmaz); omega_LOS = goruş
# hatti hizi (EKF hizindan) ileri-besleme. |theta|<lineer bolgede dogrusal
# (sifir civarinda chatter yok). Eski metre-tabanli yaw/strafe anahtarlamasi
# (|y|>1 m yaw, aksi strafe) "legacy" ile korunur.
YAW_CONTROL_MODE = "braking"
# GECIKMEYE DUYARLI FRENLEME: durma mesafesine algi gecikmesi tau eklenir,
#   w*tau + w^2/(2*alpha) <= |theta|  ->  w = alpha*(-tau + sqrt(tau^2 + 2|theta|/alpha))
# ve kazanc K_MAX*|theta| ile sinirlanir. Ilk surum (gecikmesiz sqrt, sifir
# civarinda k=7.7 1/s) canlida yaw'i -13..-73 der salindirdi. Kalibre edilmis
# simulasyonda (gecikme 0.3-0.5 s + AirSim yaw yanit gecikmesi 0.3 s canli
# salinimi yeniden uretiyor) 3 parkur x gecikme {0.4, 0.7} s en kotu durumda:
# legacy |aci| p95 19.8 der, gecikmesiz sqrt 40.0 der (5 s FOV disi), bu ayar 6.3 der.
YAW_BRAKE_ACCEL_DEG_S2 = 15.0
YAW_BRAKE_OMEGA_MAX_DEG = 20.0
YAW_BRAKE_DELAY_S = 0.5
YAW_BRAKE_K_MAX = 1.0           # 1/s
# omega_LOS ileri-beslemesi EKF hizina dayanir; canli testte EKF yanal hizi
# (hedef duragan iken v_y=+1.27 m/s) guvenilmez cikti ve ters yone donus
# urettti -> varsayilan KAPALI (yalniz frenlemeli geri besleme).
YAW_BRAKE_LOS_FF = False
# EGO-YAW TELAFISI: EKF govde cercevesinde; takipci donunce dunyada sabit hedef
# govdede R(-dpsi) kadar doner. Telafi edilmezse donus sirasinda tahmin hedefi
# yanlis yone kaydirir (ozellikle gorus disi takipte).
EKF_EGO_YAW_COMPENSATION = True
# GORUS DISI TAKIP: tespit kaybolunca EKF sifirlanmaz; bu sure boyunca tahmin
# edilen konuma donup ilerlemeye devam edilir. Tahmin yatay belirsizligi
# (sqrt(Pxx+Pyy)) esigi asarsa ya da sure dolarsa eski davranis (dur + sifirla).
# 0 -> eski davranis (~0.5 s sonra dur).
TRACK_COAST_MAX_S = 3.0
TRACK_COAST_MAX_POS_SIGMA_M = 4.0
# Gorus disi takipte EKF hizi guvenilmez (canli: duragan hedefte v_y=+1.27 m/s;
# test_20'de tahmin yaw'i -38 -> -62 der cevirip hedefi kacirdi). B-sinifi EKF
# ayari yapilana dek tahmin muhafazakar: hiz bu zaman sabitiyle sonumlenir,
# yaw hizi siniri dusuk tutulur.
TRACK_COAST_VEL_DECAY_S = 1.0
TRACK_COAST_YAW_MAX_DEG = 5.0
# FRENLEMELI DIKEY (Z_CONTROL_MODE="braking"): ayni ilke dikeyde
#   vz = sign(e)*min(VZ_MAX, sqrt(2*A*|e|)),  |e| < E_LIN -> k*e (k = sqrt(2A/E_LIN))
# Gozlem (test_04, stereo duzeltmesi sonrasi): LQR Z (kp~1.1/s) stereo karelerinin
# ~180 ms gecikmesiyle limit cevrimine girdi (dz tepe-tepe 3.25 m, 7 s periyot);
# EuRoC dikey FOV'u dar (yarim 27.7 der) -> hedef ekranin altindan cikti.
# Goreli dikey hiz ileri-beslemesi (sonumleme) korunur. "lqr" -> eski davranis.
Z_CONTROL_MODE = "braking"
# EKF OLCUM KAPISI: yeni olcumun tahmine Mahalanobis uzakligi^2 bu esigi asarsa
# (chi2, 3 sd, %99.9 = 16.27) olcum reddedilir ve takip tahminle surer.
# Gozlem (test_20): hedef kaybolunca YOLO baska bir nesneye kilitlendi
# (GT'ye gore hedef takipcinin ARKASINDA iken detected=True), takipci sahte
# hedefe ucup binaya carpti. Kapi yalniz son kabul edilen olcumden sonra
# EKF_GATE_MAX_AGE_S icinde uygulanir (uzun kayipta yeniden yakalama serbest).
EKF_GATE_CHI2 = 0.0   # KAPALI: tek basina test edilecek (canli: 17 olcum kabul, kopus)
EKF_GATE_MAX_AGE_S = 3.0
tracking_stats = {"gate_rejected": 0, "coast_episodes": 0, "coast_s": 0.0}
Z_BRAKE_ACCEL_MPS2 = 0.3
Z_BRAKE_LINEAR_M = 1.2
Z_BRAKE_VMAX_MPS = 1.5

# Yan strafe hiz siniri (yaw ile cakismayi engellemek icin dusuk)
CMD_VY_MAX = 1.5              # m/s

# Kontrol Parametreleri
CONTROL_DT = 0.05             # Kontrol döngüsü süresi (s) - daha yüksek frekans
VELOCITY_COMMAND_DURATION = 0.1  # Hız komutu süresi (s)
VEL_SLEW_RATE = 0.8           # m/s^2: XY komut değişim sınırlayıcı
VEL_SLEW_RATE_Z = 3.0         # m/s^2: Z icin daha cevik (hedef ani inerse yetissin)
YAW_SLEW_RATE = 60.0          # deg/s^2: yaw hız değişim sınırlayıcı

# Asimetrik dikey hiz limitleri (yer cekimi ile uyumlu agresif inis)
VERTICAL_SPEED_UP   = 3.0     # m/s: yukari cikis maks (body Z negatif)
VERTICAL_SPEED_DOWN = 5.0     # m/s: asagi inis  maks (body Z pozitif) — daha hizli

# EKF hedef hizini feedforward olarak kontrol komutuna ekle (lag azalt)
Z_VELOCITY_FF_GAIN = 1.0      # 1.0 = tam feedforward, 0 = kapali

# ==================== MESAFE-BAZLI ADAPTIF KONTROL (GAIN SCHEDULING) ====================
# Literatur: range-scheduled visual servoing. Hedef uzaktayken ayni metrik
# hareket goruntude kucuk acisal kayma yapar -> sahneden yavas cikar -> yumusak
# tepki yeterli. Yakinken buyuk acisal kayma -> hizli cikar -> agresif tepki.
# Bu faktor SADECE yaw / yan strafe / dikey eksene uygulanir; ileri-geri (X)
# mesafe senkronizasyonu DEGISMEZ.
ADAPT_NEAR_RANGE_M = 7.0      # Bu mesafenin altinda tam agresif (faktor=1.0)
ADAPT_FAR_RANGE_M  = 18.0     # Bu mesafenin ustunde tam yumusak (faktor=MIN)
ADAPT_MIN_FACTOR   = 0.30     # Uzakta minimum kazanc orani (takip kaybolmasin)

PAPER_FIGURE_MODE = True      # Makale figürü için özel overlay modu

# ==================== MODE SWITCH PARAMETRELERI ====================
# 1) Ölçek tabanlı: hedef tiny ise stereo anlamsız -> mono+highres
TINY_SCALE_TH = 0.025          # s = w_eff / W_img (tiny'e gir) - daha aşağı
STEREO_SCALE_TH = 0.035        # tiny'den çık (histerezis) - daha aşağı

# 2) Mesafe tabanlı: uzaksa stereo sayısal olarak kötü -> mono
FAR_Z_TH = 18.0                # m: mono'ya geç
NEAR_Z_TH = 14.0               # m: stereo'ya dön (histerezis)
# Esikler f*b = 960 px * 0.25 m kamerasinda (1920x1080 @ 90 der) metre olarak
# ayarlandi; stereo'nun calismasini belirleyen DISPARITY'dir (d = f*b/Z).
# Kamera degisince esikler ayni disparity'ye denk gelecek sekilde olceklenir:
# Z_esik = Z_ref * (f*b) / (f_ref*b_ref). 1080p/90 derecede olcek tam 1.0
# (davranis birebir ayni); EuRoC 752x480 (f=458.65) -> 18/14 m -> 8.6/6.7 m.
MODE_Z_REF_FOCAL_PX = 960.0
# TAKIPCI ILERI-BESLEME: "relative" (eski) EKF'in GORELI hizini ekler; kararli
# takipte goreli hiz ~0 oldugundan ileri-besleme fiilen sifirdir ve rampa
# girdide kararli-durum hatasi e = v_hedef / kp_eff (~1.5/0.25 = 6 m) kalir ->
# takipci 6 m yerine ~12 m'de durur (tum kosularda gozlendi). "target_abs":
# hedefin MUTLAK hizi = goreli hiz (EKF) + ego hiz (takipcinin kendi durum
# kestirimi, govde cercevesi). Hedef hakkinda GT bilgisi icermez.
# DENENDI VE REDDEDILDI (2 Eki 2026): "target_abs" bu kontrolcude kararsiz --
# EKF goreli hiz tahmini gecikmeli oldugundan ego hiz terimi pozitif geri
# besleme yaratti (takipci 6 m alcaldi, X'te 25->53 m firladi). Kok neden
# integral kanalinda cozuldu (LQR_Q_INT_XY / LQR_MAX_INTEGRAL notu).
FOLLOWER_FF_MODE = "relative"
MODE_Z_REF_BASELINE_M = 0.25

# ==================== MEKANIK KALIBRASYON (5 Eki 2026) ====================
# Ileri hiz kirpmasi (eskiden donguye gomulu: clip(|e_x|*0.6, 1.5, 5.0)).
VX_ERR_GAIN = 0.6             # 1/s: hataya bagli ileri hiz siniri egimi
VX_MIN = 1.5                  # m/s: hataya bagli sinirin tabani
VX_MAX = 5.0                  # m/s: ileri hiz ust siniri
# CONTROL_LIMITS="legacy"  : kalibrasyon oncesi sinirlar (ablasyon kolu; snapshots/ ile ayni).
# CONTROL_LIMITS="envelope": sinirlar OLCULEN platform zarfindan (platform_id.py,
#   akademik_notlar/figurler/platform_zarfi.json; secenek a: takipci = hedef platformu).
#   Zarf: yatay >=13.9 m/s, ivme 1.6-5.7 m/s^2, dikey 5.7 yukari / 4.5 asagi m/s.
#   Eski sinirlar zarfin yalniz %4-36'sini kullaniyordu; kacis parkurlarinda (E1-E4)
#   takip siniri = takipcinin hiz siniri cikti (taban cizgisi).
#   Kontrol yasasi hatasi: "relative" ileri-besleme GORELI hizi ekliyor, oysa
#   moveByVelocityBodyFrameAsync MUTLAK hiz komutu alir -> sabit hizda kacan hedefte
#   goreli hiz ~0 olunca ileri-besleme kaybolur, hizi yalniz hata uretir (10 m/s icin
#   16.7 m hata). Duzeltme: "target_abs" = dunya EKF'inin MUTLAK hedef hizi (v_t).
#   (2 Eki'deki red govde EKF'iyle idi: goreli hiz + ego hizi pozitif geri besleme;
#   dunya EKF'inde v_t ayri durum, ego hizi bilinen girdi -> o dongu yok.)
# CONTROL_FRAME: kontrol hatalari ve ileri-besleme hangi eksenlerde?
#   "body" : tam govde (egim/yuvarlanma dahil) -- eski. HATA: moveByVelocityBodyFrameAsync komutu
#            YALNIZ yaw ile dondurulmus (yatay) eksenlerde yorumlar; ivmelenmede govde one egilince
#            (taban cizgisi E1 L3/L4: ~13 der) hedefin govde z'si dunya yukseklik farkindan 3-4.9 m sapar
#            -> sahte yukseklik hatasi ve sahte dikey ileri-besleme (sin(egim)*v).
#   "level": yaw-yalniz (ufuk) eksenleri; dunya EKF'i gerekir.
CONTROL_FRAME = os.environ.get("CONTROL_FRAME", "body")
# LONG_GAP_MODE: uzunlamasina (ileri) mesafe yasasi.
#   "fixed": sabit SAFE_DISTANCE (eski). Kanit (5 Eki, envelope pilotu): hedef yavaslayinca / durunca /
#            geri gelince takipci ~1.5 s gec frenliyor (platform olu zamani 0.17-0.45 s + tau ~0.8 s + algi
#            gecikmesi); E1 L2'de mesafe 15 -> 4 m, E6 L1'de 3.2 m, E5 L2'de 2.6 m (hedef yanindan arkaya gecti),
#            yakinda frenleme egimi (~18 der) + geometri hedefi dikey FOV disina itti.
#   "rss"  : RSS guvenli mesafesi (Shalev-Shwartz vd. 2017; ayni platform, secenek a):
#            d_hedef = SAFE_DISTANCE + v_f*rho + max(0, v_f^2/(2 a_f) - v_t^2/(2 a_t)), <= GAP_MAX_M
#            + kapanma hizi frenleme egrisi (yaw yasasiyla ayni ilke):
#            v_f - v_t <= a_f * (-rho + sqrt(rho^2 + 2 max(0, mesafe - GAP_D_MIN_M) / a_f))
LONG_GAP_MODE = os.environ.get("LONG_GAP_MODE", "fixed")
GAP_RHO_S = 0.6        # s: tepki gecikmesi (olculen platform olu zamani 0.17-0.45 s + algi ~0.2 s)
GAP_BRAKE_A_F = 4.0    # m/s^2: takipci freni (= envelope VEL_SLEW_RATE)
GAP_BRAKE_A_T = 5.9    # m/s^2: hedefin en kotu freni (olculen platform zarfi)
GAP_D_MIN_M = 3.0      # m: en yakin izinli mesafe (J yakin cezasi esigi)
GAP_MAX_M = 16.0       # m: hedef mesafe ust siniri (dedektor menzili ~20 m eksi pay)
# GAP_D0_SLOW_M: hedef YAVASKEN (geri donebilir) durağan mesafe. Hedef ileri hizi v_t <= GAP_D0_VT_LO iken
#   GAP_D0_SLOW_M, v_t >= GAP_D0_VT_HI iken SAFE_DISTANCE, arada dogrusal. None = kapali (sabit SAFE_DISTANCE).
#   Gerekce (5 Eki D0 aramasi, 13 kademe x 2): sabit 8 m E5 L1'i kurtardi (6.28 -> 0.19, carpisma yok) ama
#   kacista uzak kayiplari artirdi (E1 L4 uzak kayip 25.6 -> 49 s). Uzaklasan hizli hedefin geri gelebilmesi icin
#   once v_t/a kadar yavaslamasi gerekir (bu sirada filtre/takipci gorur); yavas/duran hedef aninda donebilir.
GAP_D0_SLOW_M = None
GAP_D0_VT_LO = 1.0     # m/s
GAP_D0_VT_HI = 4.0     # m/s
# X_CONTROL_MODE: ileri mesafe geri beslemesi. "lqr": eski dogrusal (kp ~0.2 1/s; yavas parkurlara gore).
#   Kanit (E5 L2 kontrol kaydi): hedef 3.5 m fazla yakinken ham komut yalniz -0.8 m/s.
#   "braking": yaw ve Z ile AYNI gecikmeli frenleme yasasi, v_fb = sign(e) min(a(-rho+sqrt(rho^2+2|e|/a)), k|e|).
#   1B benzetim (olculen zincir): k 0.5-2 duz; 1.0 ic deger, salinim artmaz.
X_CONTROL_MODE = os.environ.get("X_CONTROL_MODE", "lqr")
X_BRAKE_K_MAX = 1.0    # 1/s
# BOX_EDGE_GUARD: kutu kare kenarina degiyorsa (kesik kutu) olcum modeli gecersiz.
#   Kanit (5 Eki, E5 L1 envelope): frenleme egimiyle hedef alt kenara kaydi; kesik kutuyla mono menzil
#   gercek 3.0-3.6 m iken 5.8-6.7 m (~2 kat), stereo +0.6-0.8 m; EKF hedefi "uzaklasiyor" sandi
#   (v +2 m/s, gercek -3.6), DOGRU stereo (3.43 m) NIS=90 ile kapidan reddedildi -> takipci hedefe bindi.
#   Duzeltme: mono dusurulur (boyuttan menzil tam kutu varsayar); stereo korunur, kesik eksende merkez
#   belirsizligi (yarim kutu boyu) ve derinlige %15 eklenir.
BOX_EDGE_GUARD = int(os.environ.get("BOX_EDGE_GUARD", "0"))
BOX_EDGE_MARGIN_PX = 2
BOX_EDGE_DEPTH_FRAC = 0.15
# RANGE_SCALE_LIMITS: mesafe kazanc carpani (range_f, uzakta 0.3) dikey/yanal SINIRLARA, Z ileri-beslemesine ve
#   Z slew'una uygulansin mi? (eski: evet; yavas parkurlarda gurultulu uzak kestirimde sarsintiyi onlemek icin).
#   Kanit (5 Eki tam seri, envelope): E3 L2'de dikey komutun %40'i olceklenmis sinira dayali (15 m'de 2.1 m/s,
#   hedef 3.2 m/s) -> dikey FOV kaybi. Kacan hedefte tam ters etki: hedef uzaklastikca takipci yavaslatiliyor.
RANGE_SCALE_LIMITS = os.environ.get("RANGE_SCALE_LIMITS", "1") not in ("0", "false", "False")
# CAM_TD_CORR: kamera-tutum zaman ofseti (VIO'daki kamera-IMU t_d kalibrasyonunun karsiligi).
#   Olcum (5 Eki, 1730 kare, 9 envelope kosusu): dikey aci hatasi = -63 ms x egim hizi (r=-0.32;
#   >17 der/s'de ort. 1.6 der -> 20 m'de ~0.6 m sahte dikey hata, frenlemede sahte dikey hiz ve tirmanma);
#   yatay (4597 kare): -15.5 ms x azimut hizi. Mevcut dt geri sarmasinin USTUNE kalan eksen bagimli gecikme
#   (muhtemelen render is parcacigi). Duzeltme: R_cap (ve degerlendirme GT'si) govde acisal hiziyla eksen
#   basina ek t_d kadar geri sarilir. J etkilenmez (runtime poz telemetrisinden).
CAM_TD_CORR = int(os.environ.get("CAM_TD_CORR", "0"))
CAM_TD_ROLLPITCH_S = 0.063
CAM_TD_YAW_S = 0.016
# FUSION_Q_PSD_V: dunya EKF'inde DIKEY eksen CWNA yogunlugu (None = FUSION_Q_PSD ile ayni, eski).
#   Cevrimdisi tam izgara (5 Eki; 8 manevrali + 13 yavas kayit, t_d duzeltmeli, E5 L2 takip kopuk -> disarida):
#   q_yatay x q_dikey {1..32} x {0.125..4}; saglam secim 4 / 0.5 (ic deger, 4 komsu iyi, NEES ucurumundan
#   iki adim uzak). Mevcut 1/1'e gore: manevrali ayrilmis -16%, yavas ayrilmis -7% (konum+hiz+NEES skoru).
#   CANLI A/B (13 kademe x 2): J'de fark yok -> varsayilan yapilandirmaya ALINMADI (ablasyon icin duruyor).
#   Fiziksel: sqrt(q T) (T=0.1 s) -> yatay ~6.3 m/s^2 (olculen platform 5.7), dikey ~2.2 m/s^2.
FUSION_Q_PSD_V = None
CONTROL_LIMITS = os.environ.get("CONTROL_LIMITS", VARSAYILAN_KONTROL)
CONTROL_LIMIT_SETS = {
    "legacy": {},
    "envelope": {"VX_MAX": 11.0, "VEL_SLEW_RATE": 4.0, "CMD_VY_MAX": 5.0,
                 "Z_BRAKE_VMAX_MPS": 3.5, "Z_BRAKE_ACCEL_MPS2": 2.0,
                 # Yukari 3.0 ilk secimde zarfin %53'u kalmisti: E7 L3'te komut 5 s boyunca -3.00'a dayali,
                 # hedef 4 m/s tirmaniyor -> 5.0 (zarf 5.68'in %88'i; asagi 4.4 = 4.49'un %98'i).
                 "VERTICAL_SPEED_UP": 5.0, "VERTICAL_SPEED_DOWN": 4.4, "RANGE_SCALE_LIMITS": False,
                 "FOLLOWER_FF_MODE": "target_abs", "CONTROL_FRAME": "level", "LONG_GAP_MODE": "rss",
                 "X_CONTROL_MODE": "braking", "BOX_EDGE_GUARD": 1, "CAM_TD_CORR": 1,
                 # Eksen basina q (4 / 0.5) cevrimdisi iyiydi (manevrali ayrilmis -16%) ama CANLI eslestirilmis
                 # A/B'de J farki yok: +0.02 [GA -0.35, +0.33], 5/13 kazanim, p=0.58; E5 L1'de 2 carpisma
                 # -> reddedildi (kural: canlida varsayilandan iyi olmayan aday alinmaz). q = 1 (SHA secimi) kalir.
                 # Kayip sonrasi tahminle takip (coast): eski esikler (sigma 4 m, 3 s, sonum 1 s, yaw 5 der/s) govde
                 # EKF'inin guvenilmez hizi icin konmustu; uzakta mono belirsizligiyle sigma 4 m hemen asiliyor ->
                 # coast medyan 0.6 s, kayip bolumlerinin %25'inde DURMA (113 s / 52 kosu). Donusumlu canli A/B
                 # (13 kademe x 4 tekrar): J 2.09 -> 1.86, iyilesme +0.23 (bootstrap %95 GA +0.04 .. +0.45), 10/13,
                 # durma %4 (28 s). Kazanc uzak kayipli kacislarda (E3 L3 4.32 -> 3.18, E3 L4 3.64 -> 2.66, E1 L4
                 # 2.61 -> 2.04). Yan etki: FOV disi tespit %1.18 -> %1.95, basari 27/51 -> 25/52 (sinirda).
                 "TRACK_COAST_MAX_POS_SIGMA_M": 8.0, "TRACK_COAST_MAX_S": 5.0, "TRACK_COAST_VEL_DECAY_S": 3.0,
                 "TRACK_COAST_YAW_MAX_DEG": 20.0,
                 # Yukseklik ofseti 0: dikey yari FOV 27.6 der dar; +1 m ofset 6 m'de hedefi merkezin 9.5 der altina
                 # koyuyor, frenleme egimi (~15-20 der) + frende kendiliginden yukselme hedefi alt kenardan
                 # cikariyordu. Ayni yukseklik simetrik pay verir. Kanit: E6 L1 J 3.60 -> 0.09 (%54 -> %100 tespit).
                 "FOLLOW_HEIGHT_OFFSET": 0.0,
                 # Yaw: E-parkurlarinda gecikmeli duzlemsel benzetimle (olculen zarf: olu zaman 0.2-0.45 s,
                 # yaw yanit 0.15-0.35 s) saglam izgara secimi; w_max 90-180 duz plato -> 90 (ic deger).
                 "YAW_BRAKE_ACCEL_DEG_S2": 60.0, "YAW_BRAKE_K_MAX": 1.5, "YAW_BRAKE_OMEGA_MAX_DEG": 90.0,
                 "YAW_BRAKE_DELAY_S": 0.5, "YAW_SLEW_RATE": 120.0},
}
if CONTROL_LIMITS not in CONTROL_LIMIT_SETS:
    raise ValueError(f"CONTROL_LIMITS bilinmiyor: {CONTROL_LIMITS}")
for _k, _v in CONTROL_LIMIT_SETS[CONTROL_LIMITS].items():
    if _k not in os.environ:
        globals()[_k] = _v
# CTRL_SET="AD=deger,AD=deger": deney/arama icin tek tek sabit gecersiz kilma (yalniz var olan BUYUK harfli adlar).
for _item in filter(None, (x.strip() for x in os.environ.get("CTRL_SET", "").split(","))):
    _k, _, _v = _item.partition("=")
    if not _k.isupper() or _k not in globals():
        raise ValueError(f"CTRL_SET: bilinmeyen sabit {_k}")
    _old = globals()[_k]
    if _old is None or _v.lower() == "none":   # varsayilani None olan sayisal sabitler (or. FUSION_Q_PSD_V)
        globals()[_k] = None if _v.lower() == "none" else float(_v)
        continue
    globals()[_k] = (type(_old)(float(_v)) if isinstance(_old, (int, float)) and not isinstance(_old, bool)
                     else (_v.lower() in ("1", "true") if isinstance(_old, bool) else _v))

# 3) Stereo kalite metriği
MIN_GLUE_INLIERS = 6           # Minimum inlier sayısı stereo için (düşürüldü)
MIN_DISP_MED_PX = 1.0          # Minimum median disparity (düşürüldü)
STEREO_FAIL_COUNT_TH = 10      # Üst üste bu kadar stereo fail -> mono'ya zorla (artırıldı)

# 4) YOLO çözünürlükleri (dinamik)
#
# ÖLÇEK EŞLEME (ölçüm sonucu, keyfi değil):
# Eğitim verisi ve çalışma anı FARKLI kamera konfigürasyonlarından geliyor:
#   egitim   : airsim_settings_euroc.json ->  752x480 @ FOV 79 der -> f = 456 px
#   calisma  : airsim_settings.json       -> 1920x1080 @ FOV 90 der -> f = 960 px
# Bir nesnenin görüntüdeki piksel boyutu odak uzunluğu f ile DOĞRU ORANTILI.
# Bu yüzden karşılaştırma piksel sayısıyla değil, ağın girişine düşen efektif
# f ile yapılmalı:
#   f_egitim(imgsz)          = 456 * imgsz/752
#   f_calisma_dilim(imgsz)   = 960 * imgsz/1200   (2x2 dilim, overlap 0.25 -> 1200 px)
#   f_calisma_tam(imgsz)     = 960 * imgsz/1920
# Model imgsz=800'de eğitildi -> f_egitim = 485 px. Ultralytics scale=0.5
# augmentasyonu eğitimde 0.5x-1.5x bandını gördürür, yani ağ 243-728 px
# arasındaki efektif f'lere dayanıklıdır. Aşağıdaki değerler bu bandın
# İÇİNDE kalacak şekilde seçildi:
#   BASE 640 -> f=512 (1.06x)   HIGH 800 -> f=640 (1.32x)   TAM 960 -> f=480 (0.99x)
# ESKİ DEĞERLER BANDIN DIŞINDAYDI: HIGH 960 -> 1.58x, tam kare 1920 -> 1.98x.
# Bu, hedefin ağa eğitimde hiç görmediği kadar BÜYÜK gelmesine ve özellikle
# tiny modda (asıl ihtiyaç duyulan anda) tespit kaybına yol açıyordu.
# Kullanilacak dedektor: drone_detection/<isim>/weights/best.pt sirayla aranir,
# ilk bulunan yuklenir. Yeni bir model egitince adini BASA ekle.
# NOT: YOLO26 uctan-uca (end2end / NMS-siz) calisir; predict()'e verilen `iou`
# argumani YOLO26'da yok sayilir (YOLO11'de gecerlidir). Dilimler arasi
# birlestirme zaten asagidaki _nms_boxes + NMS_IOU_THRES ile yapiliyor.
DETECTOR_CANDIDATES = [
    # SECIM GEREKCESI (102 goruntuluk val, imgsz=800, ayni veri/augmentasyon):
    #   yolo26l_v2 : P=0.9992  R=1.0000  mAP50=0.9950  mAP50-95=0.7318
    #   yolo11l_v2 : P=0.9965  R=0.9902  mAP50=0.9950  mAP50-95=0.7338
    # mAP50-95 farki (0.002) gurultu seviyesinde; belirleyici olan RECALL.
    # Takip uygulamasinda kacirilan tespit kilidi kirar ve EKF'i korlemesine
    # tahmine birakir; biraz gevsek kutu ise yalnizca derinlige kucuk hata
    # katar. R=1.0000 bu yuzden R=0.9902'ye tercih edildi.
    "yolo26l_v2",               # YOLO26 — HBB detect (AKTIF)
    "yolo11l_v2",               # YOLO11, ayni kosulda baseline — HBB detect
    "yolo11l_obb_tiny_drone",   # eski YOLO11-OBB (farkli veri seti) — yedek
]
# Secim (--dedektor / DEDEKTOR ortam degiskeni / VARSAYILAN_DEDEKTOR): YALNIZ o model denenir; yoksa hata
# (yanlis modelle sessizce kosulmus deney olmasin).
DEDEKTOR = os.environ.get("DEDEKTOR", VARSAYILAN_DEDEKTOR)
DETECTOR_CANDIDATES = [DEDEKTOR]

YOLO_IMG_SIZE_BASE = 640       # Normal mod   -> f_eff 512 px (egitimin 1.06 kati)
YOLO_IMG_SIZE_HIGH = 800       # Tiny mod     -> f_eff 640 px (egitimin 1.32 kati)
YOLO_IMG_SIZE_FULLFRAME = 960  # USE_SLICE_INFERENCE=False yolu -> f_eff 480 px (0.99x)
# EuRoC (752x480, f=458): dedektor TAM OLARAK bu kamerayla imgsz=800'de egitildi
# -> dilimsiz tam kare imgsz=800 egitim olcegiyle birebir (1.00x). Dogrulama
# (4.7-14 m, 96 kare): dilimli 640 ile ayni recall (12/12) ve kutu genisligi.
# Kare genisligi bu esigin altindaysa dilimleme yapilmaz.
YOLO_FULLFRAME_MAX_WIDTH = 1000
YOLO_IMG_SIZE_EUROC = 800

# 5) EKF adaptif ölçüm kovaryansı sigma değerleri (izotropik FALLBACK)
#    Anizotropik mesafe-adaptif sigma yoksa bu sabitler kullanilir.
MEAS_SIGMA_STEREO = 0.25       # Stereo ölçümü daha güvenilir
MEAS_SIGMA_MONO_TINY = 0.60    # Mono tiny belirsiz
MEAS_SIGMA_MONO_NORMAL = 0.40  # Mono normal

# 6) MESAFE-ADAPTIF ANIZOTROPIK OLCUM KOVARYANSI (madde 4)
# Stereo derinlik belirsizligi mesafenin KARESI ile buyur:
#   sigma_Z = Z^2 * sigma_disparity / (f * b)
# Mono icin (Z = f*W / w_px):
#   sigma_Z = Z^2 * sigma_wpx / (f * W)
# Goruntu-duzlemi (yanal) belirsizlik mesafeyle DOGRUSAL:
#   sigma_xy = Z * sigma_pixel / f
STEREO_DISP_SIGMA_PX = 0.5     # LightGlue disparity lokalizasyon gurultusu (px)
MONO_WPX_SIGMA_PX    = 2.5     # Mono kutu-genisligi olcum gurultusu (px)
PIXEL_LOC_SIGMA_PX   = 1.5     # X/Y goruntu lokalizasyon gurultusu (px)
MEAS_SIGMA_FLOOR     = 0.05    # Minimum olcum sigmasi (m) - sayisal taban
MEAS_SIGMA_CEIL      = 6.0     # Maksimum olcum sigmasi (m) - ust sinir

# Thread kontrolü
stop_event = Event()
mission_complete_event = Event()  # Görev tamamlandığında sinyal verir

# Görev süresi parametresi (saniye) - otomatik kapanma için
MISSION_DURATION_SEC = 130.0  # Hedef drone görev süresi (akademik ölçüm için uzun düz uçuş)

# NESNE TESPİTİ İÇİN PAYLAŞILAN VERİ
detection_lock = Lock()
latest_detection = {
    "left_box": None,     # (x1, y1, x2, y2)
    "right_box": None,    # (x1, y1, x2, y2)
    "timestamp": 0,       # time.time()
    "frame_shape": None,  # (height, width)
    "metric_coords": None, # Kamera eksenlerinde [X(sag), Y(asagi), Z(ileri)]
    # MODE SWITCH için ekstra alanlar
    "mode": "MONO",        # "MONO" veya "STEREO"
    "scale_s": None,       # hedef ölçeği (w_eff / W_img)
    "z_hint": None,        # ölçümden gelen Z (m) ham
    "glue_inliers": 0,     # LightGlue inlier sayısı
    "disp_med": None,      # Median disparity (px)
    "left_obb": None,      # OBB köşe noktaları (4,2)
    "meas_sigma_xyz": None,  # (sx,sy,sz) KAMERA-frame mesafe-adaptif EKF sigma
    # ZAMAN-SENKRON GT: goruntu yakalandigi ANDA orneklenen ground truth.
    # RMSE'de kontrol dongusunun kendi (0.1-0.5 s gec) GT okumasi yerine
    # bu kullanilir; aksi halde manevralarda sahte "tahmin hatasi" olusur.
    "gt_dist_3d": None,
    "gt_range_fwd": None,
    # Olcumun GERCEK kaynagi: "STEREO" (triangulasyon) / "MONO" (W-prior).
    # "mode" alani mode-state-machine durumudur; STEREO modda kalite
    # dususunde mono fallback calisirsa kaynak MONO'dur. Kalibrasyon
    # analizi bu alani kullanmali.
    "meas_src": None,
}

# HEDEF TAKİP KİMLİĞİ
TARGET_TRACK_ID = None
TARGET_TRACK_BOX = None
TARGET_LAST_SEEN = 0.0
TARGET_ID_COUNTER = 0
TARGET_CANDIDATE_BOX = None
TARGET_CANDIDATE_COUNT = 0

# RMSE KARŞILAŞTIRMA İÇİN VERİ DEPOLAMA
distance_data_lock = Lock()
estimated_distances = []     # Tahmin: 3D konum normu ‖[x,y,z]_body‖ (m)
ground_truth_distances = []  # GT: drone'lar arasi 3D Oklid mesafe (m)
distance_timestamps = []     # Zaman damgalari (s)
# Madde 6: 3D-norm ve range-only metriklerini AYRI tut.
estimated_ranges = []        # Tahmin: ileri menzil (body-X = vision derinligi) (m)
ground_truth_ranges = []     # GT: follower body-X cinsinden gercek ileri menzil (m)

# Akademik makale icin frame-by-frame ham veri (reproducibility / CSV)
import csv
FRAME_LOG_PATH = os.path.join("camera_images", "frame_log.csv")
frame_log_rows = []          # her satir: dict (asagidaki FRAME_LOG_FIELDS)
# KONTROL KAYDI (20 Hz): maliyet ayristirmasi icin komut zinciri -> "takipci neden gec frenledi?"
# (EKF hedef hizi mi gec, slew mi, platform mu). Yalniz degerlendirme; kontrolu etkilemez.
control_log_rows = []
CONTROL_LOG_FIELDS = ["t", "est_x", "est_y", "est_z", "gap_des", "vt_fwd_ekf", "vf_fwd", "cmd_vx_raw", "cmd_vx",
                      "cmd_vy", "cmd_vz", "yaw_rate_deg", "coasting", "no_det"]
FRAME_LOG_FIELDS = [
    "t", "mode", "scale",
    "est_x", "est_y", "est_z",
    "est_dist_3d", "gt_dist_3d",
    "est_range_fwd", "gt_range_fwd",
    "meas_range_fwd",   # EKF ONCESI ham vizyon olcumu (sensor dogrulugu icin)
    "sigma_x", "sigma_y", "sigma_z",
    # Eksen-eksen teshis (govde FRD): GT ve EKF oncesi ham olcum, gecikme
    "gt_x", "gt_y", "gt_z", "meas_x", "meas_y", "meas_z",
    "latency_s", "follower_yaw_deg",
    "fusion_k",          # FUSION_MODE="loose_k": mono olcek durumu k = W_gercek / W0
    "ar_mono_sy", "ar_stereo_sy",   # uyarlamali R yan eksen sisirme carpani
    "p_sig_x", "p_sig_y", "p_sig_z",   # FILTRE konum kovaryansi sqrt(diag P) -> NEES (sigma_* = olcum sigmasi!)
    "nis_mono", "nis_stereo",          # bu kare guncellemesinin NIS'i (3 sd)
    "gm_by_deg", "gm_bz_deg",          # Gauss-Markov kutu-merkezi sapma kestirimi (der)
    # YEREL-YATAY eksen (yercekimi hizali, yaw'a gore ileri/sag/asagi): makale degerlendirmesi
    "est_lx", "est_ly", "est_lz", "gt_lx", "gt_ly", "gt_lz", "meas_lx", "meas_ly", "meas_lz",
    "p_sig_lx", "p_sig_ly", "p_sig_lz", "cap_pitch_deg", "cap_roll_deg",
    "nees",   # tam NEES e^T P^-1 e (3 sd)
    "P_xx", "P_xy", "P_xz", "P_yy", "P_yz", "P_zz",   # tam konum kovaryansi (govde, cekim ani)
]

# ==================== ADAPTİF HEDEF GENİŞLİK TAHMİNİ ====================
class AdaptiveTargetWidth:
    """
    Stereo ölçümlerinden hedef genişliğini dinamik olarak tahmin eder.
    Stereo başarılı olduğunda: W_real = (box_width_px * Z_stereo) / focal_length
    Bu tahminler zamanla ortalaması alınarak mono derinlik hesabında kullanılır.
    """
    def __init__(self, initial_width=1.00, min_samples=5, max_samples=50, 
                 outlier_sigma=2.0, min_width=0.40, max_width=2.00):
        self.initial_width = initial_width  # Başlangıç tahmini (metre)
        self.min_samples = min_samples      # Güvenilir tahmin için minimum örnek
        self.max_samples = max_samples      # Tutulan maksimum örnek sayısı
        self.outlier_sigma = outlier_sigma  # Outlier filtresi için sigma
        self.min_width = min_width          # Minimum kabul edilebilir genişlik (m)
        self.max_width = max_width          # Maximum kabul edilebilir genişlik (m)
        
        self.width_samples = []             # Stereo'dan elde edilen genişlik örnekleri
        self.lock = Lock()
        self.calibrated = False             # Yeterli veri toplandı mı?
        
    def add_stereo_measurement(self, box_width_px, z_stereo, focal_length):
        """
        Stereo ölçümünden hedef genişliğini hesapla ve ekle.
        
        Args:
            box_width_px: Tespit edilen kutunun piksel genişliği
            z_stereo: Stereo triangülasyondan hesaplanan derinlik (m)
            focal_length: Odak uzunluğu (piksel)
        """
        if box_width_px <= 0 or z_stereo <= 0 or focal_length <= 0:
            return
        
        # Gerçek genişliği hesapla: W_real = (w_px * Z) / f
        estimated_width = (box_width_px * z_stereo) / focal_length
        
        # Geçerlilik kontrolü
        if not (self.min_width <= estimated_width <= self.max_width):
            return
        
        with self.lock:
            self.width_samples.append(estimated_width)
            
            # Maksimum örnek sayısını aşarsa en eskiyi sil
            if len(self.width_samples) > self.max_samples:
                self.width_samples.pop(0)
            
            # Outlier temizliği (her 10 örnekte bir)
            if len(self.width_samples) >= self.min_samples and len(self.width_samples) % 10 == 0:
                self._remove_outliers()
            
            # Kalibrasyon durumu
            if len(self.width_samples) >= self.min_samples:
                self.calibrated = True
    
    def _remove_outliers(self):
        """Sigma tabanlı outlier temizliği"""
        if len(self.width_samples) < 5:
            return
        
        arr = np.array(self.width_samples)
        mean = np.mean(arr)
        std = np.std(arr)
        
        if std < 0.01:  # Çok düşük varyans - outlier yok
            return
        
        # Sigma dışındakileri filtrele
        mask = np.abs(arr - mean) <= self.outlier_sigma * std
        self.width_samples = arr[mask].tolist()
    
    def get_estimated_width(self):
        """
        Tahmin edilen hedef genişliğini döndür.
        Yeterli veri yoksa başlangıç değerini kullan.
        """
        with self.lock:
            if len(self.width_samples) < self.min_samples:
                return self.initial_width

            # Medyan kullan (outlier'lara karşı robust)
            return float(np.median(self.width_samples))

    def is_reliable(self, max_rel_std=ADAPTIVE_W_MAX_REL_STD):
        """Güven kapısı: öğrenilen W mono'da kullanılacak kadar sağlam mı?

        Koşullar (hepsi): (a) kalibre (>= min_samples), (b) yeterli örnek,
        (c) göreli std (std/median) eşiğin altında — yani stereo öğrenimi
        tutarlı. Aksi halde mono BOOTSTRAP prior'a düşer; böylece kararsız/
        kontamine stereo asla mono derinligini bozmaz (madde 4 endişesi
        bu kapıyla giderilir, akademik olarak savunulur).
        """
        with self.lock:
            n = len(self.width_samples)
            if n < self.min_samples or not self.calibrated:
                return False
            arr = np.array(self.width_samples, dtype=np.float64)
            med = float(np.median(arr))
            if med <= 1e-6:
                return False
            rel_std = float(np.std(arr)) / med
            return rel_std <= max_rel_std
    
    def get_stats(self):
        """Debug için istatistikler"""
        with self.lock:
            if len(self.width_samples) == 0:
                return {"count": 0, "mean": self.initial_width, "std": 0, "calibrated": False}
            
            arr = np.array(self.width_samples)
            return {
                "count": len(arr),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "median": float(np.median(arr)),
                "calibrated": self.calibrated
            }
    
    def reset(self):
        """Tahmin verilerini sıfırla"""
        with self.lock:
            self.width_samples.clear()
            self.calibrated = False

# Global adaptif genişlik estimatörü
adaptive_target_width = AdaptiveTargetWidth(initial_width=REAL_TARGET_WIDTH)

# Klavye kontrolü kaldırıldı
airsim_lock = Lock() # AirSim API çağrıları için genel kilit

# ==================== 1D LQR KONTROL SINIFI ====================
class LQRController1D:
    """Tek boyutlu LQR (Linear Quadratic Regulator) kontrolcusu.

    Surekli-zaman dinamigi (her eksen icin ayri):
        x = [e, integral(e) dt]^T,  u = body-frame hiz komutu
        de/dt        = -u            (hiz hata oranini azaltir)
        d(int e)/dt = e
    Ayriklastirilmis (Forward-Euler, dt = CONTROL_DT) modelden DARE
    iteratif olarak cozulur ve optimum durum geri-besleme kazanci K elde
    edilir. Kontrol kanunu: u* = -K x, yani PI tarzi optimum bir kontrol.

    Tasarim notu: Eski PID'in turev (D) terimi yerine, EKF tabanli durum
    kestiricisinin yumusatmasi ve dis dongudeki slew-rate sinirlayici
    sonum sagliyor; boylece iki durumlu bu LQR yapisi tracking'i bozmadan
    PID yerine birebir gecerli oluyor.

    compute(error)/reset() arayuzu eski PIDController1D ile ayni tutuldugu
    icin cagri tarafinda yalnizca isimlendirme degisir.
    """

    def __init__(self, q_pos, q_int, r, dt=CONTROL_DT, max_integral=LQR_MAX_INTEGRAL):
        self.dt = float(dt)
        self.max_integral = float(max_integral)

        # Forward-Euler ayriklastirma:
        # x_{k+1} = A_d x_k + B_d u_k
        Ad = np.array([[1.0, 0.0],
                       [self.dt, 1.0]], dtype=np.float64)
        Bd = np.array([[-self.dt],
                       [0.0]],          dtype=np.float64)
        Q  = np.array([[float(q_pos), 0.0],
                       [0.0,          float(q_int)]], dtype=np.float64)
        R  = np.array([[float(r)]],                   dtype=np.float64)

        # DARE -> optimum durum geri-besleme kazanci (1x2)
        self.K = self._solve_dlqr(Ad, Bd, Q, R)

        self.integral = 0.0
        self.last_time = time.time()

    @staticmethod
    def _solve_dlqr(A, B, Q, R, max_iter=2000, tol=1e-12):
        """Discrete Algebraic Riccati Equation'i geriye iterasyonla cozer.
        P_{k} = A^T P_{k+1} A
              - A^T P_{k+1} B (R + B^T P_{k+1} B)^-1 B^T P_{k+1} A + Q
        """
        P = Q.copy()
        for _ in range(max_iter):
            BPB_R = B.T @ P @ B + R
            BPA   = B.T @ P @ A
            P_next = A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(BPB_R, BPA) + Q
            if np.max(np.abs(P_next - P)) < tol:
                P = P_next
                break
            P = P_next
        return np.linalg.solve(B.T @ P @ B + R, B.T @ P @ A)

    def compute(self, error):
        """Optimum LQR cikisini (hiz komutu) hesapla."""
        current_time = time.time()
        dt = current_time - self.last_time
        if dt <= 0:
            dt = self.dt

        # Integral durumu (anti-windup)
        self.integral += error * dt
        self.integral = max(-self.max_integral, min(self.max_integral, self.integral))

        x = np.array([[error], [self.integral]], dtype=np.float64)
        # u* = -K x ; B = [-dt, 0]^T oldugundan -K[0]>0 olur ve cikis
        # error ile ayni isarette (eski PID konvansiyonu korunur).
        u = float(-(self.K @ x)[0, 0])

        self.last_time = current_time
        return u

    def reset(self):
        """LQR durumunu sifirla."""
        self.integral = 0.0
        self.last_time = time.time()

# ==================== GENIŞLETILMIŞ KALMAN FILTRESI (DURUM KESTIRIMI) ====================
class DroneStateEstimator:
    """
    Hedef konumunu/hizini sabit-hiz modeli ile EKF kullanarak kestirir.
    Hedef kaybolsa da sürekli tahmin üreterek follower'i yumuşatır.
    """
    def __init__(self, process_sigma=1.5, meas_sigma=0.3):
        # Durum: [x, y, z, vx, vy, vz]^T (body frame)
        self.x = np.zeros((6, 1), dtype=np.float32)
        self.P = np.eye(6, dtype=np.float32) * 1.0

        # Ölçüm matrisi (h(x) = Hx, konum ölçülüyor)
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ], dtype=np.float32)

        # Gecikme limitleri
        self.min_dt = 0.01
        self.max_dt = 0.5

        # Kovaryans ayarları
        self.process_sigma = float(process_sigma)
        self.meas_sigma = float(meas_sigma)
        self.R = np.eye(3, dtype=np.float32) * (self.meas_sigma ** 2)

        self.last_time = time.time()
        self.initialized = False

    def _state_transition(self, dt):
        """Sabit hız modeli için geçiş matrisi."""
        F = np.eye(6, dtype=np.float32)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        return F

    def _process_noise(self, dt):
        # Basit ivme gürültüsü modeli (discrete white noise)
        q = self.process_sigma ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        Q_pos = 0.25 * dt4 * q
        Q_cross = 0.5 * dt3 * q
        Q_vel = dt2 * q

        Q = np.array([
            [Q_pos, 0, 0, Q_cross, 0, 0],
            [0, Q_pos, 0, 0, Q_cross, 0],
            [0, 0, Q_pos, 0, 0, Q_cross],
            [Q_cross, 0, 0, Q_vel, 0, 0],
            [0, Q_cross, 0, 0, Q_vel, 0],
            [0, 0, Q_cross, 0, 0, Q_vel],
        ], dtype=np.float32)
        return Q

    def predict(self, dt):
        F = self._state_transition(dt)
        Q = self._process_noise(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def correct(self, measurement, R_override=None):
        z = np.array(measurement, dtype=np.float32).reshape(3, 1)
        y = z - self.H @ self.x
        R = R_override if R_override is not None else self.R
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(6, dtype=np.float32)
        self.P = (I - K @ self.H) @ self.P

    def update(self, measurement, meas_sigma=None, meas_sigma_xyz=None):
        """
        EKF tahmin/düzeltme döngüsü.
        Args:
            measurement: [x, y, z] body-frame konum veya None
            meas_sigma: Izotropik fallback sigma (eski davranis)
            meas_sigma_xyz: (sx, sy, sz) ANIZOTROPIK body-frame sigma. Verilirse
                meas_sigma yerine bu kullanilir. Stereo'da derinlik ekseni
                (X_body) mesafenin karesiyle buyuyen belirsizlik tasir;
                kose-yon yanal eksenler daha guvenilirdir.
        Returns:
            Tahmin edilen [x, y, z]
        """
        now = time.time()
        dt = np.clip(now - self.last_time, self.min_dt, self.max_dt)
        self.last_time = now

        if measurement is not None and not self.initialized:
            # İlk ölçümle konumu oturt, hızları sıfırla
            self.x[:3, 0] = np.array(measurement, dtype=np.float32)
            self.P = np.eye(6, dtype=np.float32) * 0.5
            self.initialized = True

        self.predict(dt)

        if measurement is not None:
            # Adaptif R matrisi: oncelik anizotropik (mesafe-adaptif).
            R_override = None
            if meas_sigma_xyz is not None:
                sx, sy, sz = [float(v) for v in meas_sigma_xyz]
                R_override = np.diag([sx * sx, sy * sy, sz * sz]).astype(np.float32)
            elif meas_sigma is not None:
                R_override = np.eye(3, dtype=np.float32) * (float(meas_sigma) ** 2)
            self.correct(measurement, R_override)

        return self.x[:3, 0].copy()

    def rotate_yaw(self, dpsi_rad):
        """Takipci govdesi +dpsi donunce dunyada sabit vektorler govdede
        R(-dpsi) kadar doner; konum, hiz ve kovaryans buna gore donusturulur."""
        if not self.initialized or abs(dpsi_rad) < 1e-6:
            return
        c, s_ = float(np.cos(dpsi_rad)), float(np.sin(dpsi_rad))
        T = np.eye(6, dtype=np.float32)
        T[0, 0], T[0, 1], T[1, 0], T[1, 1] = c, s_, -s_, c
        T[3, 3], T[3, 4], T[4, 3], T[4, 4] = c, s_, -s_, c
        self.x = T @ self.x
        self.P = T @ self.P @ T.T

    def mahalanobis2(self, measurement, R):
        """Olcumun su anki (zaman ilerletilmis) tahmine Mahalanobis uzakligi^2."""
        dt = float(np.clip(time.time() - self.last_time, self.min_dt, self.max_dt))
        F = self._state_transition(dt)
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + self._process_noise(dt)
        z = np.array(measurement, dtype=np.float32).reshape(3, 1)
        y = z - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + R
        return float((y.T @ np.linalg.inv(S) @ y)[0, 0])

    def horizontal_sigma(self):
        return float(np.sqrt(max(0.0, self.P[0, 0] + self.P[1, 1])))

    def get_velocity(self):
        """Tahmini hız vektörü [vx, vy, vz]"""
        return self.x[3:, 0].copy()

    def reset(self):
        """Filtreyi sıfırla"""
        self.x[:] = 0.0
        self.P = np.eye(6, dtype=np.float32) * 1.0
        self.initialized = False
        self.last_time = time.time()


class FusionStateEstimator(DroneStateEstimator):
    """Gevsek bagli mono+stereo fuzyon EKF (govde cercevesi).

    Durum x = [px, py, pz, vx, vy, vz, k (, b_y, b_z)]; k = W_gercek / W0 (mono olcek).
    Mono (her kare): h_m(x) = (q - l) / k + l   (l: kamera kol mesafesi, govde)
    Stereo (varsa):  h_s(x) = q
      q = cekim anindaki hedef MERKEZI (gecikme telafisinde p - tau*v).
    k rastgele yuruyus (FUSION_K_RW_SIGMA). Stereo FUSION_K_FREEZE_S'den uzun
    gelmezse mono guncellemesi Schmidt ("consider") bicimindedir: k ve P_kk
    degismez, k'nin belirsizligi konum guncellemesine yansir.

    FUSION_GM_BIAS: tespit kutusu merkezi ile govde merkezi arasindaki ACISAL sapma
    b = (b_y, b_z) [rad] birinci derece Gauss-Markov sureci olarak duruma eklenir
    (renkli olcum gurultusu icin durum genisletme, Bryson & Henrikson 1968):
        b_k+1 = phi b_k + w,  phi = exp(-dt/T),  Var(w) = sigma_b^2 (1 - phi^2)
    Sapma mono ve stereo icin ORTAKTIR (ayni kutu): q_b = q + d [0, b_y, b_z],
    d = q_x - l_x (kameradan ileri mesafe). Boylece (i) zamanda iliskili hata beyaz
    sayilmaz, (ii) mono/stereo yan hatalari bagimsiz sayilmaz (cift sayim yok).
    Kestirim ciktisi q degil p'dir (govde merkezi); sapma ayri durumda tutulur.
    """

    I_K = 6
    I_B = 7

    def __init__(self, process_sigma=1.5, meas_sigma=0.3):
        super().__init__(process_sigma=process_sigma, meas_sigma=meas_sigma)
        self.gm = bool(FUSION_GM_BIAS)
        self.n = 9 if self.gm else 7
        self.x = np.zeros((self.n, 1), dtype=np.float64)
        self.x[self.I_K, 0] = 1.0
        self.P = self._initial_P(1.0)
        self.H = np.zeros((3, self.n)); self.H[:, :3] = np.eye(3)
        self.lever = np.array([CAM_OFFSET_X_BODY, CAM_OFFSET_Y_BODY, 0.0]).reshape(3, 1)
        self.last_stereo_time = None
        self.innov_ema = {}       # uyarlamali R: sensor -> EMA(y^2)
        self.last_nis = {}        # sensor -> son NIS = y^T S^-1 y (GT gerektirmeyen tutarlilik testi)
        self.R_scale_log = {}     # sensor -> sqrt(R_uyarlanmis / R_nominal) (teshis)
        self.gate_streak = {}     # sensor -> ardisik NIS kapisi reddi

    @staticmethod
    def _gm_sigma():
        return math.radians(FUSION_GM_SIGMA_DEG)

    def _initial_P(self, pv_var):
        P = np.eye(self.n) * pv_var
        P[self.I_K, self.I_K] = FUSION_K_INIT_SIGMA ** 2
        if self.gm:
            P[self.I_B:self.I_B + 2, self.I_B:self.I_B + 2] = np.eye(2) * self._gm_sigma() ** 2
        return P

    def _state_transition(self, dt):
        F = np.eye(self.n)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        if self.gm:
            phi = math.exp(-float(dt) / max(1e-3, FUSION_GM_TAU_S))
            F[self.I_B, self.I_B] = F[self.I_B + 1, self.I_B + 1] = phi
        return F

    def _process_noise(self, dt):
        Q = np.zeros((self.n, self.n))
        if FUSION_Q_MODEL == "cwna":
            for i in range(3):
                # eksen basina: dunya cercevesinde z (i=2) dikey; govde cercevesinde ayrim anlamsiz
                q = (FUSION_Q_PSD_V if (FUSION_Q_PSD_V is not None and i == 2 and isinstance(self, FusionWorldEstimator))
                     else FUSION_Q_PSD)
                Q[i, i] = q * dt ** 3 / 3.0
                Q[i, i + 3] = Q[i + 3, i] = q * dt ** 2 / 2.0
                Q[i + 3, i + 3] = q * dt
        else:
            Q[:6, :6] = super()._process_noise(dt).astype(np.float64)
        Q[self.I_K, self.I_K] = FUSION_K_RW_SIGMA ** 2 * dt
        if self.gm:
            phi = math.exp(-float(dt) / max(1e-3, FUSION_GM_TAU_S))
            q = self._gm_sigma() ** 2 * (1.0 - phi * phi)
            Q[self.I_B, self.I_B] = Q[self.I_B + 1, self.I_B + 1] = q
        return Q

    def _adapt_R(self, sensor, y, H, R):
        """Yenilik tabanli diyagonal R kestirimi (tek yonlu sisirme)."""
        R = np.asarray(R, dtype=np.float64)
        HPH = np.diag(H @ self.P @ H.T)
        y2 = np.minimum(y[:, 0] ** 2, 9.0 * (HPH + np.diag(R)))   # aykiri kirpma
        C = self.innov_ema.get(sensor)
        C = y2 if C is None else (1.0 - FUSION_AR_ALPHA) * C + FUSION_AR_ALPHA * y2
        self.innov_ema[sensor] = C
        r = np.maximum(np.diag(R), C - HPH)
        self.R_scale_log[sensor] = np.sqrt(r / np.diag(R))
        return np.diag(r)

    def _kalman(self, z, h, H, R, freeze_k=False, sensor=None):
        z = np.asarray(z, dtype=np.float64).reshape(3, 1)
        y = z - h
        if FUSION_ADAPTIVE_R and sensor is not None:
            R = self._adapt_R(sensor, y, H, R)
        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        if sensor is not None:
            nis = float((y.T @ S_inv @ y)[0, 0])
            self.last_nis[sensor] = nis
            if FUSION_NIS_GATE > 0:
                streak = self.gate_streak.get(sensor, 0)
                if nis > FUSION_NIS_GATE and streak < FUSION_NIS_GATE_MAX_STREAK:
                    self.gate_streak[sensor] = streak + 1
                    tracking_stats[f"nis_gate_rejected_{sensor}"] = tracking_stats.get(f"nis_gate_rejected_{sensor}", 0) + 1
                    return False
                if nis > FUSION_NIS_GATE:
                    tracking_stats[f"nis_gate_forced_{sensor}"] = tracking_stats.get(f"nis_gate_forced_{sensor}", 0) + 1
                self.gate_streak[sensor] = 0
        K = self.P @ H.T @ S_inv
        if freeze_k:
            K[self.I_K, :] = 0.0
        self.x = self.x + K @ y
        I_KH = np.eye(self.n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T   # Joseph formu (Schmidt'te de gecerli)
        return True

    def _biased_point(self, q, Aq):
        """Merkez noktasi q (3x1) ve Jacobian'i Aq (3xn) -> kutu merkezi noktasi
        q_b = q + d [0, b_y, b_z] (FUSION_GM_BIAS) ve Jacobian'i."""
        if not self.gm:
            return q, Aq
        by, bz = float(self.x[self.I_B, 0]), float(self.x[self.I_B + 1, 0])
        d = float(q[0, 0] - self.lever[0, 0])
        qb = q + np.array([[0.0], [d * by], [d * bz]])
        J = Aq.copy()
        J[1, :] += by * Aq[0, :]
        J[2, :] += bz * Aq[0, :]
        J[1, self.I_B] += d
        J[2, self.I_B + 1] += d
        return qb, J

    def _apply_measurements(self, q, mono, R_mono, stereo, R_stereo, now):
        """Ortak olcum adimi. q(): merkez noktasi ve Jacobian'ini dondurur; her guncelleme
        oncesi yeniden cagrilir, boylece ardisik stereo->mono dogru dogrusallasir."""
        R_mono = _decorrelate_mono(R_mono, stereo is not None)
        if stereo is not None:
            qq, Aqq = q()
            qb, J = self._biased_point(qq, Aqq)
            if self._kalman(stereo, qb, J, R_stereo, sensor="stereo"):
                self.last_stereo_time = now
        if mono is not None:
            qq, Aqq = q()
            qb, J = self._biased_point(qq, Aqq)
            k = float(self.x[self.I_K, 0])
            Hm = J / k
            Hm[:, self.I_K:self.I_K + 1] += -(qb - self.lever) / k ** 2
            hm = (qb - self.lever) / k + self.lever
            stale = self.last_stereo_time is None or now - self.last_stereo_time > FUSION_K_FREEZE_S
            self._kalman(mono, hm, Hm, R_mono, freeze_k=stale, sensor="mono")
            tracking_stats["fusion_mono_k_frozen"] = tracking_stats.get("fusion_mono_k_frozen", 0) + int(stale)

    def state_at(self, delay_s=0.0, dpsi_rad=0.0):
        """Kestirimi gecmis bir ana (delay_s once, govde o zamandan beri dpsi donmus)
        geri yansitir: p_c = T(dpsi)^T (p - tau v); kovaryansi da ayni dogrusal
        donusumle. Degerlendirme (GT cekim anindadir) icin."""
        G = np.zeros((3, self.n)); G[:, :3] = np.eye(3); G[:, 3:6] = -float(delay_s) * np.eye(3)
        c, s_ = math.cos(dpsi_rad), math.sin(dpsi_rad)
        Tz = np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]])
        A = Tz.T @ G
        return (A @ self.x)[:, 0].copy(), A @ self.P @ A.T

    def _reinit(self, p0, v0):
        self.x = np.zeros((self.n, 1))
        self.x[:3, 0] = np.asarray(p0, dtype=np.float64)
        self.x[3:6, 0] = np.asarray(v0, dtype=np.float64)
        self.x[self.I_K, 0] = 1.0
        self.P = self._initial_P(0.5)
        self.initialized = True

    def update_fusion(self, mono=None, R_mono=None, stereo=None, R_stereo=None, delay_s=0.0):
        """delay_s > 0: olcum delay_s once alinmistir (cercevesi cagiran tarafindan
        simdiki govdeye dondurulmus olmali). Model h = p - tau*v (sabit hiz)."""
        now = time.time()
        dt = np.clip(now - self.last_time, self.min_dt, self.max_dt)
        self.last_time = now
        first = stereo if stereo is not None else mono
        if first is not None and not self.initialized:
            self._reinit(first, np.zeros(3))
        self.predict(dt)
        if not self.initialized:
            return self.x[:3, 0].copy()
        tau = float(delay_s or 0.0)

        def point():
            A = np.zeros((3, self.n)); A[:, :3] = np.eye(3); A[:, 3:6] = -tau * np.eye(3)
            return A @ self.x, A

        self._apply_measurements(point, mono, R_mono, stereo, R_stereo, now)
        return self.x[:3, 0].copy()

    def update(self, measurement, meas_sigma=None, meas_sigma_xyz=None):
        """Uyumluluk: tek konum olcumu (stereo gibi) ile guncelle."""
        R = None
        if measurement is not None:
            if meas_sigma_xyz is not None:
                R = np.diag([float(v) ** 2 for v in meas_sigma_xyz])
            else:
                R = np.eye(3) * float(meas_sigma if meas_sigma is not None else self.meas_sigma) ** 2
        return self.update_fusion(stereo=measurement, R_stereo=R)

    def rotate_yaw(self, dpsi_rad):
        # Aci sapmasi b goruntu duzleminde tanimli -> govde donusunden etkilenmez.
        if not self.initialized or abs(dpsi_rad) < 1e-6:
            return
        c, s_ = float(np.cos(dpsi_rad)), float(np.sin(dpsi_rad))
        T = np.eye(self.n)
        T[0, 0], T[0, 1], T[1, 0], T[1, 1] = c, s_, -s_, c
        T[3, 3], T[3, 4], T[4, 3], T[4, 4] = c, s_, -s_, c
        self.x = T @ self.x
        self.P = T @ self.P @ T.T

    def mahalanobis2(self, measurement, R):
        dt = float(np.clip(time.time() - self.last_time, self.min_dt, self.max_dt))
        F = self._state_transition(dt)
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + self._process_noise(dt)
        y = np.asarray(measurement, dtype=np.float64).reshape(3, 1) - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + np.asarray(R, dtype=np.float64)
        return float((y.T @ np.linalg.inv(S) @ y)[0, 0])

    def get_k(self):
        return float(self.x[self.I_K, 0])

    def get_gm_bias_deg(self):
        if not self.gm:
            return None, None
        return math.degrees(float(self.x[self.I_B, 0])), math.degrees(float(self.x[self.I_B + 1, 0]))

    def get_velocity(self):
        return self.x[3:6, 0].copy()

    def reset(self):
        self.x = np.zeros((self.n, 1)); self.x[self.I_K, 0] = 1.0
        self.P = self._initial_P(1.0)
        self.initialized = False
        self.last_time = time.time()
        self.last_stereo_time = None
        self.innov_ema = {}
        self.R_scale_log = {}
        self.last_nis = {}
        self.gate_streak = {}


def _decorrelate_mono(R_mono, stereo_present):
    """FUSION_DECORR_MONO_LATERAL: ayni karede stereo da varsa mono'nun yan/dikey
    bilesenleri stereo ile AYNI kutu merkezinden (u, v) gelir -> hatalari ortak.
    Bagimsiz sayilirsa yan eksende cift sayim (asiri guven). Mono bu durumda yalniz
    ileri eksen (W/k bilgisi) icin kullanilir."""
    if not (FUSION_DECORR_MONO_LATERAL and stereo_present) or R_mono is None:
        return R_mono
    R = np.array(R_mono, dtype=np.float64, copy=True)
    R[1, 1] *= 1e4; R[2, 2] *= 1e4
    return R


class FusionWorldEstimator(FusionStateEstimator):
    """FUSION_FRAME="world": hedef durumu takipci merkezli NED eksenlerinde.

    x = [r (3, NED goreli konum), v_t (3, hedefin MUTLAK NED hizi), k (, b_y, b_z)]
    Tahmin: r' = v_t - v_f   (v_f: takipcinin KENDI hizi, bilinen girdi; ego/IMU)
            v_t sabit hiz + ivme gurultusu (q artik yalniz HEDEF manevrasini temsil eder;
            govde cercevesinde takipcinin kendi ivmesi/donusu modellenmemis kaliyordu).
    Olcum (govde, cekim aninda): q = R_cap^T (r - (v_t - v_f_ort) tau)
            stereo h = q_b ; mono h = (q_b - l)/k + l   (q_b: GM sapmali nokta)
    Cekim anindaki tam tutum (R_cap, pitch/roll dahil) kullanilir; gecikme modelin icinde.
    Kontrol arayuzu degismez: get_velocity/ciktilar simdiki GOVDE cercevesinde."""

    def __init__(self, process_sigma=1.5, meas_sigma=0.3):
        super().__init__(process_sigma=process_sigma, meas_sigma=meas_sigma)
        self.R_now = np.eye(3)
        self.v_f_now = np.zeros(3)
        self.last_eval = None   # (R_cap, v_f_ort, tau) -> state_at

    def set_ego(self, R_wb, v_f):
        self.R_now = np.asarray(R_wb, dtype=np.float64)
        self.v_f_now = np.asarray(v_f, dtype=np.float64).reshape(3)

    def rotate_yaw(self, dpsi_rad):
        return   # dunya cercevesi: takipci donusu durumu etkilemez

    def predict(self, dt):
        F = self._state_transition(dt)
        self.x = F @ self.x
        self.x[:3, 0] -= self.v_f_now * dt          # r' = v_t - v_f
        self.P = F @ self.P @ F.T + self._process_noise(dt)

    def _body_now(self):
        return self.R_now.T @ self.x[:3, 0]

    def update_fusion(self, mono=None, R_mono=None, stereo=None, R_stereo=None, delay_s=0.0,
                      R_cap=None, v_f_cap=None):
        now = time.time()
        dt = np.clip(now - self.last_time, self.min_dt, self.max_dt)
        self.last_time = now
        tau = float(delay_s or 0.0)
        Rc = self.R_now if R_cap is None else np.asarray(R_cap, dtype=np.float64)
        vbar = self.v_f_now if v_f_cap is None else 0.5 * (self.v_f_now + np.asarray(v_f_cap, dtype=np.float64).reshape(3))
        first = stereo if stereo is not None else mono
        if first is not None and not self.initialized:
            # goreli hiz 0 varsayimi (govde EKF'iyle ayni)
            self._reinit(Rc @ np.asarray(first, dtype=np.float64), self.v_f_now)
            tau = 0.0
        self.predict(dt)
        if not self.initialized:
            return self._body_now()
        self.last_eval = (Rc, vbar, tau)
        c = (Rc.T @ (vbar * tau)).reshape(3, 1)

        def point():
            A = np.zeros((3, self.n)); A[:, :3] = Rc.T; A[:, 3:6] = -tau * Rc.T      # q = A x + c
            return A @ self.x + c, A

        self._apply_measurements(point, mono, R_mono, stereo, R_stereo, now)
        return self._body_now()

    def state_at(self, delay_s=0.0, dpsi_rad=0.0):
        """Degerlendirme: son guncellemenin cekim anina ve cercevesine yansitma."""
        if self.last_eval is None:
            A = np.zeros((3, self.n)); A[:, :3] = self.R_now.T
            return (A @ self.x)[:, 0].copy(), A @ self.P @ A.T
        Rc, vbar, tau = self.last_eval
        A = np.zeros((3, self.n)); A[:, :3] = Rc.T; A[:, 3:6] = -tau * Rc.T
        return (A @ self.x)[:, 0] + Rc.T @ (vbar * tau), A @ self.P @ A.T

    def get_velocity(self):
        return self.R_now.T @ (self.x[3:6, 0] - self.v_f_now)   # simdiki govdede goreli hiz

    def mahalanobis2(self, measurement, R):
        raise NotImplementedError("FUSION_FRAME='world' ile EKF_GATE_CHI2 desteklenmiyor")

    def reset(self):
        super().reset()
        self.last_eval = None


def _cam_to_body(v):
    """Kamera (X sag, Y asagi, Z ileri) -> govde FRD + kol mesafesi."""
    return [float(v[2]) + CAM_OFFSET_X_BODY, float(v[0]) + CAM_OFFSET_Y_BODY, float(v[1])]


def _sigma_cam_to_R_body(sig):
    sx, sy, sz = [float(v) for v in sig]
    return np.diag([sz * sz, sx * sx, sy * sy])


# ==================== ETKİN GENİŞLİK HESAPLAMA (OBB İÇİN) ====================
def effective_width_px(det_box, det_obb=None):
    """
    Hedef için etkin genişlik hesaplar. OBB varsa daha stabil sonuç üretir.
    
    Args:
        det_box: (x1, y1, x2, y2) bounding box
        det_obb: (4, 2) köşe noktaları varsa OBB'den genişlik hesapla
        
    Returns:
        float: Etkin genişlik (piksel)
    """
    if det_box is None:
        return None
    
    if det_obb is not None:
        try:
            pts = np.array(det_obb, dtype=np.float32).reshape(4, 2)
            # Kenar uzunlukları
            e01 = np.linalg.norm(pts[0] - pts[1])
            e12 = np.linalg.norm(pts[1] - pts[2])
            # Drone rigid: genişlik için büyük kenarı al
            return float(max(e01, e12))
        except:
            pass
    
    # OBB yoksa veya hata varsa HBB'den hesapla
    x1, y1, x2, y2 = det_box
    return float(max(1.0, x2 - x1))

# ==================== PIXEL -> METRIK DONUSUM (Pinhole / Stereo) ====================


def compute_focal_length_px(frame_width=FRAME_WIDTH, fov_deg=CAMERA_FOV):
    """FOV degerinden piksel cinsinden odak uzunlugunu hesaplar."""
    return (frame_width / 2.0) / np.tan(np.deg2rad(fov_deg / 2.0))


# Monocular (yedek) kestirim — REAL_TARGET_WIDTH sabit prior kullanir.
# NOT (akademik): Eski versiyon, stereo'dan ogrenilen "adaptive target width"i
# mono Z hesabina enjekte ediyordu. Stereo'nun olcum bias'i (baseline,
# disparity outlier'lari) bu yolla mono'ya da sizar ve iki yontem bagimsiz
# olcum olmaktan cikardi. Burada bagimsizligi korumak icin mono yalnizca
# fiziksel onsel olan REAL_TARGET_WIDTH'i kullanir; adaptive_target_width
# sinifi telemetri/analiz icin saklanir (mono'ya enjekte EDILMEZ).
def pixel_to_metric_coordinates(bbox, frame_shape, focal_length=None):
    """Tek kamera kutu genisligine dayali derinlik tahmini (sabit W prior).

    Z = f * REAL_TARGET_WIDTH / w_px  (saf pinhole; correction factor yok)
    """
    if bbox is None or frame_shape is None:
        return None

    x1, y1, x2, y2 = bbox
    box_w = x2 - x1
    box_center_x = (x1 + x2) / 2.0
    box_center_y = (y1 + y2) / 2.0
    h, w = frame_shape

    if box_w <= 0:
        return None

    if focal_length is None:
        focal_length = compute_focal_length_px(w, CAMERA_FOV)

    # HİBRİT GENİŞLİK (güven kapılı stereo-bootstrapped self-calibration):
    # Drone boyu bilinmiyor. Stereo eslestirmeden ogrenilen W (= w_px*b/d,
    # FOV'dan BAGIMSIZ) yeterince guvenilir ise mono onu kullanir; aksi
    # halde notr bootstrap REAL_TARGET_WIDTH'e duser. Kararsiz/kontamine
    # stereo asla mono'yu bozmaz (madde 4 endisesi guven kapisiyla cozulur).
    if adaptive_target_width.is_reliable():
        target_width = adaptive_target_width.get_estimated_width()
    elif MONO_REQUIRES_STEREO_W:
        return None  # W henuz stereo'dan ogrenilmedi; gercek boy kullanilmaz
    else:
        target_width = REAL_TARGET_WIDTH  # bootstrap prior

    # Duz pinhole derinlik
    depth_Z = (focal_length * target_width) / box_w
    
    metric_X = (box_center_x - (w / 2.0)) * depth_Z / focal_length
    metric_Y = (box_center_y - (h / 2.0)) * depth_Z / focal_length

    return np.array([metric_X, metric_Y, depth_Z])


# Stereo kestirim (tercih edilen)
def stereo_to_metric_coordinates(left_bbox, right_bbox, frame_shape, focal_length=None,
                                  disparity_px=None):
    """Sol-sag ayrismadan derinlik hesaplar.

    disparity_px verilirse (LightGlue histogram-peak'inden gelen TEMIZ,
    sub-piksel disparity), HBB merkez disparity'si yerine dogrudan o kullanilir.
    Boylece right_box'in int'e yuvarlanmasindan kaynaklanan ~0.5 px kuantizasyon
    hatasi ve arka-plan kontaminasyonlu merkez-disparity'ye geri donus onlenir.

    Kamera eksenlerinde [X (sag), Y (asagi), Z (ileri)] dondurur."""
    if left_bbox is None or frame_shape is None:
        return None

    h, w = frame_shape
    if focal_length is None:
        focal_length = compute_focal_length_px(w, CAMERA_FOV)

    lx1, ly1, lx2, ly2 = left_bbox
    left_cx = (lx1 + lx2) / 2.0
    left_cy = (ly1 + ly2) / 2.0

    if disparity_px is not None:
        # Temiz sub-piksel disparity (drone yuzeyi, histogram peak)
        disparity = float(disparity_px)
    elif right_bbox is not None:
        rx1, ry1, rx2, ry2 = right_bbox
        right_cx = (rx1 + rx2) / 2.0
        disparity = left_cx - right_cx
    else:
        return None

    if abs(disparity) < MIN_DISPARITY_PX:
        return None

    depth_Z = (focal_length * STEREO_BASELINE_M) / abs(disparity)
    metric_X = (left_cx - (w / 2.0)) * depth_Z / focal_length
    metric_Y = (left_cy - (h / 2.0)) * depth_Z / focal_length

    return np.array([metric_X, metric_Y, depth_Z])


def _clamp_sigma(s):
    """Olcum sigmasi'ni sayisal taban/tavan arasina sikistir."""
    return float(np.clip(s, MEAS_SIGMA_FLOOR, MEAS_SIGMA_CEIL))


def measurement_sigma_xyz(depth_Z, focal_length, is_stereo,
                          disp_sigma_px=None, target_width_m=REAL_TARGET_WIDTH):
    """Mesafe-adaptif anizotropik olcum sigmasi — KAMERA frame (X,Y,Z)_cam.

    Derinlik (Z_cam) belirsizligi mesafenin KARESI ile buyur:
      stereo:  sigma_Z = Z^2 * sigma_disp / (f * b)
      mono:    sigma_Z = Z^2 * sigma_wpx  / (f * W)
    Yanal (X_cam, Y_cam) belirsizlik mesafeyle DOGRUSAL:
      sigma_xy = Z * sigma_pixel / f

    Donus: (sigma_X_cam, sigma_Y_cam, sigma_Z_cam) metre.
    """
    if depth_Z is None or depth_Z <= 0 or focal_length <= 0:
        return None

    z2 = float(depth_Z) * float(depth_Z)
    if is_stereo:
        sd = disp_sigma_px if disp_sigma_px is not None else STEREO_DISP_SIGMA_PX
        sd = max(float(sd), STEREO_DISP_SIGMA_PX)
        sigma_z = z2 * sd / (focal_length * STEREO_BASELINE_M)
    else:
        W = max(0.1, float(target_width_m))
        sigma_z = z2 * MONO_WPX_SIGMA_PX / (focal_length * W)

    sigma_xy = float(depth_Z) * PIXEL_LOC_SIGMA_PX / focal_length
    return (_clamp_sigma(sigma_xy), _clamp_sigma(sigma_xy), _clamp_sigma(sigma_z))


def slew_limit(target, prev, max_rate, dt):
    """Basit rampa sınırlayıcı."""
    max_delta = max_rate * dt
    delta = np.clip(target - prev, -max_delta, max_delta)
    return prev + delta


def range_gain_factor(distance_m):
    """Mesafe-bazli kazanc carpani [ADAPT_MIN_FACTOR .. 1.0].

    Yakin (<=NEAR)  -> 1.0  (agresif: hedef sahneden hizli cikabilir)
    Uzak  (>=FAR)   -> MIN  (yumusak: hedef sahneden yavas cikar)
    Arada lineer interpolasyon (gain scheduling).
    """
    d = float(distance_m)
    if d <= ADAPT_NEAR_RANGE_M:
        return 1.0
    if d >= ADAPT_FAR_RANGE_M:
        return ADAPT_MIN_FACTOR
    t = (d - ADAPT_NEAR_RANGE_M) / (ADAPT_FAR_RANGE_M - ADAPT_NEAR_RANGE_M)
    return 1.0 + t * (ADAPT_MIN_FACTOR - 1.0)


def put_text_with_shadow(
    img,
    text,
    org,
    color=(255, 255, 255),
    font=cv2.FONT_HERSHEY_SIMPLEX,
    font_scale=0.6,
    thickness=2,
    shadow_color=(0, 0, 0),
    shadow_offset=(1, 1),
    shadow_thickness=None,
):
    """
    Basit gölgeli yazı çizimi (okunabilirlik için).
    shadow_thickness verilmezse thickness+1 kullanılır.
    """
    if img is None:
        return
    if shadow_thickness is None:
        shadow_thickness = thickness + 1
    x_off, y_off = shadow_offset
    cv2.putText(
        img,
        text,
        (org[0] + x_off, org[1] + y_off),
        font,
        font_scale,
        shadow_color,
        shadow_thickness,
    )
    cv2.putText(
        img,
        text,
        org,
        font,
        font_scale,
        color,
        thickness,
    )


# ==================== HUD (ekran bilgi panelleri) ====================
# Goruntu genisligine olcekli, yari saydam panelli, sinirlara kenetlenen (tasmayan) yazilar.
HUD_FONT = cv2.FONT_HERSHEY_SIMPLEX
HUD_BG = (24, 24, 24)
HUD_ALPHA = 0.62
HUD_TEXT = (235, 235, 235)
HUD_DIM = (165, 165, 165)
HUD_GREEN = (120, 220, 120)
HUD_ORANGE = (60, 170, 255)
HUD_CYAN = (230, 210, 90)
HUD_RED = (90, 90, 245)


def _hud_scale(img):
    return max(0.6, img.shape[1] / 752.0)


def hud_panel(img, lines, anchor="tl", margin=8, accent=HUD_GREEN, title=None):
    """lines: [(metin, renk) | metin]. anchor: tl/tr/bl/br. Panel metinden olculur ve
    goruntu icine kenetlenir; arka plan yalniz panel ROI'sinde harmanlanir (hizli)."""
    if img is None or not lines and not title:
        return
    s = _hud_scale(img)
    fs, th = 0.42 * s, 1
    pad, gap = int(6 * s), int(6 * s)
    rows = ([(title, accent, True)] if title else []) + [
        (l, HUD_TEXT, False) if isinstance(l, str) else (l[0], l[1], False) for l in lines]
    sizes = [cv2.getTextSize(t, HUD_FONT, fs, th)[0] for t, _, b in rows]
    lh = max(sz[1] for sz in sizes) + gap
    pw = max(sz[0] for sz in sizes) + 2 * pad + int(3 * s)
    ph = lh * len(rows) + pad
    H, W = img.shape[:2]
    pw, ph = min(pw, W - 2 * margin), min(ph, H - 2 * margin)
    x = margin if anchor[1] == "l" else W - margin - pw
    y = margin if anchor[0] == "t" else H - margin - ph
    roi = img[y:y + ph, x:x + pw]
    cv2.addWeighted(np.full_like(roi, HUD_BG), HUD_ALPHA, roi, 1 - HUD_ALPHA, 0, dst=roi)
    cv2.rectangle(img, (x, y), (x + max(2, int(3 * s)) - 1, y + ph - 1), accent, -1)
    ty = y + pad // 2
    for (t, c, b), sz in zip(rows, sizes):
        ty += lh
        cv2.putText(img, t, (x + pad + int(3 * s), ty - gap // 2 - 1), HUD_FONT, fs, c, th, cv2.LINE_AA)
        if b:   # baslik altina ince ayrac
            cv2.line(img, (x + pad + int(3 * s), ty + 1), (x + pw - pad, ty + 1), (70, 70, 70), 1)
    return (x, y, pw, ph)


def hud_tag(img, text, x, y, color, above=True):
    """Kutu etiketi: (x, y) kutu kosesine gore; goruntu disina tasmaz."""
    s = _hud_scale(img)
    fs = 0.40 * s
    (tw, tht), bl = cv2.getTextSize(text, HUD_FONT, fs, 1)
    pad = int(3 * s)
    H, W = img.shape[:2]
    x = int(np.clip(x, 0, max(0, W - tw - 2 * pad)))
    y0 = y - tht - 2 * pad - 2 if above else y + 2
    if y0 < 0:
        y0 = y + 2
    y0 = int(np.clip(y0, 0, max(0, H - tht - 2 * pad)))
    roi = img[y0:y0 + tht + 2 * pad, x:x + tw + 2 * pad]
    cv2.addWeighted(np.full_like(roi, color), 0.85, roi, 0.15, 0, dst=roi)
    cv2.putText(img, text, (x + pad, y0 + pad + tht), HUD_FONT, fs, (20, 20, 20), 1, cv2.LINE_AA)


def _yontem_adi():
    """Calisan yontemin kisa adi (YONTEM_ORTAMI anahtarlari; ozel seyrek periyot icin 'sparse<N>')."""
    if FUSION_SENSORS in ("mono_init", "stereo"):
        return FUSION_SENSORS
    if STEREO_DUTY_CYCLE:
        return f"sparse{STEREO_REFRESH_S * 10:.0f}"
    return "both"


def _method_label():
    if FUSION_SENSORS == "mono_init":
        return "Loose EKF | init-stereo, then mono"
    if FUSION_SENSORS == "stereo":
        return "Loose EKF | stereo only"
    if STEREO_DUTY_CYCLE:
        return f"Loose EKF | stereo 1/{STEREO_REFRESH_S * 10:.0f} fr ({STEREO_REFRESH_S:g} s)"
    return "Loose EKF | mono+stereo every frame"


def calistirma_ozeti():
    """Baslangicta yazilan etkin yapilandirma (hangi EKF, hangi kontrol, parkur)."""
    lines = [
        f"Yontem : {_yontem_adi()}  ({_method_label()})",
        f"Parkur : {CALISTIRMA.get('parkur') or os.environ.get('PARKUR_ADI') or 'serbest takip'}",
        f"Dedektor: {DEDEKTOR}  (drone_detection/{DEDEKTOR}/weights/best.pt)",
        f"Kontrol: {CONTROL_LIMITS} | VX_MAX {VX_MAX:g} m/s, ivme {VEL_SLEW_RATE:g} m/s^2, mesafe {LONG_GAP_MODE} "
        f"(D0 {SAFE_DISTANCE:g} m, ust {GAP_MAX_M:g} m), coast {TRACK_COAST_MAX_S:g} s / sigma {TRACK_COAST_MAX_POS_SIGMA_M:g} m",
        f"EKF    : {FUSION_FRAME} cerceve, CWNA q {FUSION_Q_PSD:g}, NIS kapisi {FUSION_NIS_GATE:g}, "
        f"GM sapma {'acik' if FUSION_GM_BIAS else 'kapali'}, kamera t_d {'acik' if CAM_TD_CORR else 'kapali'}, "
        f"kenar korumasi {'acik' if BOX_EDGE_GUARD else 'kapali'}",
    ]
    if os.environ.get("CTRL_SET"):
        lines.append(f"CTRL_SET: {os.environ.get('CTRL_SET')}")
    return "\n".join(lines)


def draw_hud_left(img, info):
    """Sol kamera HUD'u. info: mode, scale, fps, t, du, dv, range_m, pos (ileri, sag, asagi),
    W, W_n, W_cal, src, disp."""
    if img is None:
        return
    h, w = img.shape[:2]
    s = _hud_scale(img)
    c = (w // 2, h // 2)
    cv2.drawMarker(img, c, (200, 200, 200), markerType=cv2.MARKER_CROSS, markerSize=int(12 * s), thickness=1)
    if info.get("box_center") is not None:
        bc = tuple(int(v) for v in info["box_center"])
        cv2.line(img, c, bc, HUD_GREEN, 1, cv2.LINE_AA)
        cv2.circle(img, bc, max(2, int(3 * s)), HUD_GREEN, -1, cv2.LINE_AA)
    mode = info.get("mode", "?")
    stereo = mode == "STEREO" and not info.get("right_off")
    head = f"{'STEREO' if stereo else 'MONO'}  |  {_method_label()}"
    status = [(f"{info.get('fps', 0.0):4.1f} FPS   t {info.get('t', 0.0):6.1f} s   ctrl {CONTROL_LIMITS}", HUD_TEXT)]
    if info.get("du") is not None:
        status.append((f"offset  du {info['du']:+d} px   dv {info['dv']:+d} px", HUD_DIM))
    hud_panel(img, status, anchor="tl", accent=HUD_GREEN if stereo else HUD_ORANGE, title=head)
    tgt = []
    if info.get("range_m") is not None:
        tgt.append((f"range Z   {info['range_m']:6.2f} m", HUD_CYAN))
    if info.get("pos") is not None:
        f_, r_, d_ = info["pos"]
        tgt.append((f"fwd {f_:+6.2f}  right {r_:+5.2f}  down {d_:+5.2f} m", HUD_TEXT))
    if info.get("W") is not None:
        cal = "learned" if info.get("W_cal") else "learning"
        tgt.append((f"width W  {info['W']:.3f} m  ({cal}, n={info.get('W_n', 0)})",
                    HUD_GREEN if info.get("W_cal") else HUD_ORANGE))
    src = info.get("src")
    if src:
        tgt.append((f"source  {src}" + (f"   d {info['disp']:.2f} px" if info.get("disp") else ""), HUD_DIM))
    if tgt:
        hud_panel(img, tgt, anchor="bl", accent=HUD_CYAN, title="TARGET  (body frame)")


def draw_hud_right(img, info):
    """Sag kamera HUD'u (ZNCC). info: right_box, disp, disp_sigma, z_st, right_off."""
    if img is None:
        return
    h, w = img.shape[:2]
    s = _hud_scale(img)
    cv2.drawMarker(img, (w // 2, h // 2), (200, 200, 200), markerType=cv2.MARKER_CROSS,
                   markerSize=int(12 * s), thickness=1)
    rb = info.get("right_box")
    if rb is not None:
        x1, y1, x2, y2 = [int(v) for v in rb]
        cv2.rectangle(img, (x1, y1), (x2, y2), HUD_CYAN, 1, cv2.LINE_AA)
    lines = []
    if info.get("disp") is not None:
        sig = info.get("disp_sigma")
        lines.append((f"disparity d  {info['disp']:6.2f} px" + (f"  (sigma {sig:.2f})" if sig else ""), HUD_TEXT))
    if info.get("z_st") is not None:
        lines.append((f"stereo range  {info['z_st']:6.2f} m", HUD_CYAN))
    if not lines:
        lines.append(("no stereo match this frame", HUD_DIM))
    hud_panel(img, lines, anchor="tl", accent=HUD_CYAN, title=f"RIGHT  |  {STEREO_MATCHER.upper()} stereo")


def draw_hud_right_off(img, text):
    img[:] = (18, 18, 18)
    hud_panel(img, [(text, HUD_DIM)], anchor="tl", accent=HUD_DIM, title="RIGHT CAMERA OFF")


# ==================== LIGHTGLUE/SUPERGLUE TABANLI STEREO EŞLEŞTİRME ====================
def _build_target_mask(roi_shape, left_box_xyxy, left_obb=None,
                        erode_ratio=STEREO_BOX_ERODE_RATIO):
    """Sol ROI'nin ic koordinatlarinda drone'a ait piksellerin binary mask'i.

    - OBB varsa polygon olarak doldurulur (drone yuzeyi).
    - OBB yoksa HBB kenarlardan erode edilir (arka plan/gokyuzu temizligi).
    """
    h_r, w_r = roi_shape[:2]
    mask = np.zeros((h_r, w_r), dtype=np.uint8)
    x1, y1, x2, y2 = [int(v) for v in left_box_xyxy]

    if left_obb is not None and STEREO_USE_OBB_MASK:
        try:
            pts = np.array(left_obb, dtype=np.float32).reshape(4, 2)
            pts_roi = pts - np.array([x1, y1], dtype=np.float32)
            pts_roi = np.round(pts_roi).astype(np.int32)
            cv2.fillPoly(mask, [pts_roi], 255)
            if mask.sum() > 0:
                return mask
        except Exception:
            pass

    # HBB fallback + erode (kenarlardan icer)
    erode_x = int((x2 - x1) * erode_ratio)
    erode_y = int((y2 - y1) * erode_ratio)
    ex1 = max(0, erode_x)
    ey1 = max(0, erode_y)
    ex2 = max(ex1 + 1, w_r - erode_x)
    ey2 = max(ey1 + 1, h_r - erode_y)
    mask[ey1:ey2, ex1:ex2] = 255
    return mask


def _disparity_histogram_peak(dx_values,
                              bin_size=STEREO_HIST_BIN_PX,
                              half_width=STEREO_PEAK_HALF_WIDTH_PX,
                              min_count=STEREO_MIN_PEAK_POINTS):
    """Disparity dagilimindaki EN YAKIN (en buyuk disparity) gecerli cluster'i sec.

    Arka plan keypointleri (kucuk dx) ile drone keypointleri (buyuk dx) farkli
    mod'lara dusurur. ONEMLI: en kalabalik mod (argmax) COGU ZAMAN arka plandir
    (agac/bina dokusu OBB icinde bile drone govdesinden fazla keypoint uretir).
    Kalabalik-cluster secimi disparity'yi sistematik kucultup derinligi
    sisirmisti — eski CAMERA_FOV fudge'inin kok nedeni buydu. Drone fiziksel
    olarak arka planin her zaman ONUNDE oldugundan, yeterli nufuslu adaylar
    arasindan EN BUYUK disparity'li cluster secilir.

    Returns: (disp_median_in_peak, inlier_mask) veya (None, None).
    """
    if dx_values is None or len(dx_values) == 0:
        return None, None

    arr = np.asarray(dx_values, dtype=np.float32)
    d_min, d_max = float(arr.min()), float(arr.max())

    # Tek cluster gibi gorunuyorsa direkt median
    if d_max - d_min < bin_size:
        if len(arr) >= min_count:
            return float(np.median(arr)), np.ones_like(arr, dtype=bool)
        return None, None

    bins = np.arange(d_min, d_max + bin_size, bin_size)
    hist, edges = np.histogram(arr, bins=bins)
    if hist.size == 0:
        return None, None

    # Gecerlilik esigi: mutlak taban + toplam nokta sayisinin %15'i.
    # (Tek-tuk yuksek-disparity outlier'in sahte "yakin cluster"
    # olusturmasini engeller.)
    min_count_eff = max(min_count, int(np.ceil(0.15 * arr.size)))

    # Yuksek disparity'den dusuge dogru tara; yeterli nufuslu ilk cluster'i al.
    for peak_idx in range(hist.size - 1, -1, -1):
        if hist[peak_idx] == 0:
            continue
        peak_center = 0.5 * (edges[peak_idx] + edges[peak_idx + 1])
        inlier_mask = np.abs(arr - peak_center) <= half_width
        if inlier_mask.sum() >= min_count_eff:
            return float(np.median(arr[inlier_mask])), inlier_mask

    return None, None


def _disparity_mad_median(dx_values, k=STEREO_MAD_K, min_count=STEREO_MIN_PEAK_POINTS):
    """Robust merkez: |d - medyan| <= k * 1.4826 * MAD olan noktalarin medyani."""
    arr = np.asarray(dx_values, dtype=np.float32)
    if arr.size < min_count:
        return None, None
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med))) + 1e-6
    inlier_mask = np.abs(arr - med) <= k * mad
    if inlier_mask.sum() < min_count:
        return None, None
    return float(np.median(arr[inlier_mask])), inlier_mask


def zncc_match_right_roi(img_left, img_right, left_box, left_obb=None,
                         inner=None, dmax=None, min_score=None, uniq=None):
    """Alan tabanli stereo (rektifiye cift): sol kutunun ic bolgesi sablon olarak
    sag goruntude ayni satir bandinda (+-1 satir) ZNCC ile aranir, tepe parabol ile
    alt-pikselde bulunur. glue_match_right_roi ile ayni donus sozlesmesi:
    (disp, right_box, pts_left, pts_right, inlier_count, disp_std)."""
    inner = ZNCC_TEMPLATE_INNER if inner is None else inner
    dmax = ZNCC_MAX_DISP_PX if dmax is None else dmax
    min_score = ZNCC_MIN_SCORE if min_score is None else min_score
    uniq = ZNCC_UNIQUENESS if uniq is None else uniq
    fail = (None, None, None, None, 0, None)
    if img_left is None or img_right is None or left_box is None:
        return fail
    h, w = img_left.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in left_box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 4:
        return fail
    ex, ey = int(bw * (1 - inner) / 2), int(bh * (1 - inner) / 2)
    tx1, ty1, tx2, ty2 = max(0, x1 + ex), max(0, y1 + ey), min(w, x2 - ex), min(h, y2 - ey)
    if tx2 - tx1 < 3 or ty2 - ty1 < 3:
        return fail
    gl = cv2.cvtColor(img_left[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    sx1, sx2 = max(0, tx1 - dmax), min(w, tx2 + 4)
    sy1, sy2 = max(0, ty1 - 1), min(h, ty2 + 1)
    strip = cv2.cvtColor(img_right[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if strip.shape[0] < gl.shape[0] or strip.shape[1] < gl.shape[1] or gl.std() < 2:
        return fail
    res = cv2.matchTemplate(strip, gl, cv2.TM_CCOEFF_NORMED)
    _, best, _, loc = cv2.minMaxLoc(res)
    if best < min_score:
        return fail
    bx, by = loc
    row = res[by].copy()
    row[max(0, bx - 3):bx + 4] = -1
    if row.size and row.max() > uniq * best:
        return fail
    sub = 0.0
    if 0 < bx < res.shape[1] - 1:
        a, b, c = res[by, bx - 1], res[by, bx], res[by, bx + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-9:
            sub = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    disp = float(tx1 - (sx1 + bx + sub))
    if disp <= MIN_DISPARITY_PX:
        return fail
    right_box = [int(np.clip(x1 - disp, 0, w - 1)), y1, int(np.clip(x2 - disp, 0, w - 1)), y2]
    return disp, right_box, None, None, int(gl.size), ZNCC_DISP_SIGMA_PX


def glue_match_right_roi(matching_model, device, img_left, img_right, left_box,
                          left_obb=None, dy_tol=STEREO_DY_TOL_PX):
    """LightGlue/SuperGlue ile stereo eslestirme + drone-ozel filtreleme.

    Akademik versiyonu — ROI icine giren arka plan dokularinin (agac, bina,
    gokyuzu) triangulasyona girmesini onler:
      1) Sol ROI'deki SuperPoint keypointleri OBB polygon mask veya
         erode'lu HBB ile drone pikselleriyle sinirlanir.
      2) Disparity uzerinde histogram peak / cluster secilir (median yerine).
      3) Cluster icindeki dx std'sinden olcumun belirsizligi turetilir.

    Returns:
        (disp_med, right_box, pts_left, pts_right, inlier_count, disp_std)
    """
    if matching_model is None or img_left is None or img_right is None or left_box is None:
        return None, None, None, None, 0, None

    h, w = img_left.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in left_box]
    x1 = np.clip(x1, 0, w - 1); x2 = np.clip(x2, 0, w - 1)
    y1 = np.clip(y1, 0, h - 1); y2 = np.clip(y2, 0, h - 1)
    if (x2 - x1) < 5 or (y2 - y1) < 5:
        return None, None, None, None, 0, None

    roi_left = img_left[y1:y2, x1:x2]

    # Sag ROI: epipolar serit
    SEARCH_MARGIN_X = 50
    SEARCH_WIDTH_MAX = 300
    rx1 = max(0, x1 - SEARCH_WIDTH_MAX)
    rx2 = min(w, x2 + SEARCH_MARGIN_X)
    Y_MARGIN = 8
    ry1 = max(0, y1 - Y_MARGIN)
    ry2 = min(h, y2 + Y_MARGIN)
    roi_right = img_right[ry1:ry2, rx1:rx2]
    if roi_right.size == 0 or roi_left.size == 0:
        return None, None, None, None, 0, None

    gray_left = cv2.cvtColor(roi_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(roi_right, cv2.COLOR_BGR2GRAY)

    # ROI upscale (STEREO_ROI_UPSCALE_BELOW_PX): iki ROI ayni oranla buyur.
    # Gercek olcek cikti boyutundan alinir (yuvarlama); geri donusum
    # cv2.resize piksel-merkezi kuralina uyar: x = (x' + 0.5) / s - 0.5.
    scale_l = scale_r = (1.0, 1.0)
    box_w_px = x2 - x1
    if STEREO_ROI_UPSCALE_BELOW_PX > 0 and box_w_px < STEREO_ROI_UPSCALE_BELOW_PX:
        k_up = min(STEREO_ROI_UPSCALE_MAX, STEREO_ROI_UPSCALE_BELOW_PX / float(box_w_px))
        def _upscale(gray):
            gh, gw = gray.shape[:2]
            size = (max(1, int(round(gw * k_up))), max(1, int(round(gh * k_up))))
            return cv2.resize(gray, size, interpolation=cv2.INTER_CUBIC), (size[0] / gw, size[1] / gh)
        gray_left, scale_l = _upscale(gray_left)
        gray_right, scale_r = _upscale(gray_right)

    def _to_roi_px(pts, scale):
        if scale == (1.0, 1.0):
            return pts
        out = pts.astype(np.float32).copy()
        out[:, 0] = (out[:, 0] + 0.5) / scale[0] - 0.5
        out[:, 1] = (out[:, 1] + 0.5) / scale[1] - 0.5
        return out

    inp0 = frame2tensor(gray_left, device)
    inp1 = frame2tensor(gray_right, device)

    # ERKEN CIKIS (sonucu degistirmez): eslesen sol noktalar, sol ROI'de
    # maske icindeki SuperPoint noktalarinin alt kumesidir. Bunlar
    # min(4, STEREO_MIN_PEAK_POINTS) altindaysa asagidaki in_target/epipolar
    # kontrolleri zaten None dondurur; sag SuperPoint + SuperGlue (~55 ms)
    # bosuna calismasin. Uzak hedefte (~12 m, ~87 px) ROI'de 0-2 nokta cikiyor.
    with torch.no_grad():
        pred_left = matching_model.superpoint({'image': inp0})
    kpts0_all = _to_roi_px(pred_left['keypoints'][0].cpu().numpy(), scale_l)
    target_mask = _build_target_mask(roi_left.shape, (x1, y1, x2, y2), left_obb)
    if len(kpts0_all) == 0:
        return None, None, None, None, 0, None
    kpts0_all_int = np.round(kpts0_all).astype(int)
    kpts0_all_int[:, 0] = np.clip(kpts0_all_int[:, 0], 0, target_mask.shape[1] - 1)
    kpts0_all_int[:, 1] = np.clip(kpts0_all_int[:, 1], 0, target_mask.shape[0] - 1)
    if (target_mask[kpts0_all_int[:, 1], kpts0_all_int[:, 0]] > 0).sum() < max(4, STEREO_MIN_PEAK_POINTS):
        return None, None, None, None, 0, None

    with torch.no_grad():
        pred = matching_model({'image0': inp0, 'image1': inp1,
                               **{k + '0': v for k, v in pred_left.items()}})

    kpts0 = kpts0_all  # keypoints0 onceden verildigi icin pred'e geri yazilmaz
    kpts1 = _to_roi_px(pred['keypoints1'][0].cpu().numpy(), scale_r)
    matches = pred['matches0'][0].cpu().numpy()

    valid = matches > -1
    if valid.sum() < 4:
        return None, None, None, None, 0, None
    mkpts0 = kpts0[valid]
    mkpts1 = kpts1[matches[valid]]

    # --- DRONE-ONLY MASK: OBB icindeyse al, kenar erode'lu HBB ile arka plan ele ---
    # (target_mask yukarida, erken cikis kontrolunde olusturuldu.)
    kpts0_int = np.round(mkpts0).astype(int)
    kpts0_int[:, 0] = np.clip(kpts0_int[:, 0], 0, target_mask.shape[1] - 1)
    kpts0_int[:, 1] = np.clip(kpts0_int[:, 1], 0, target_mask.shape[0] - 1)
    in_target = target_mask[kpts0_int[:, 1], kpts0_int[:, 0]] > 0
    if in_target.sum() < 4:
        return None, None, None, None, 0, None
    mkpts0 = mkpts0[in_target]
    mkpts1 = mkpts1[in_target]

    # Global koordinatlar
    mkpts0_global = mkpts0 + np.array([x1, y1], dtype=np.float32)
    mkpts1_global = mkpts1 + np.array([rx1, ry1], dtype=np.float32)

    dx = mkpts0_global[:, 0] - mkpts1_global[:, 0]
    dy = mkpts0_global[:, 1] - mkpts1_global[:, 1]

    epi_mask = (np.abs(dy) <= dy_tol) & (dx > MIN_DISPARITY_PX)
    if epi_mask.sum() < STEREO_MIN_PEAK_POINTS:
        return None, None, None, None, 0, None

    dx_valid = dx[epi_mask]
    pts_left = mkpts0_global[epi_mask]
    pts_right = mkpts1_global[epi_mask]

    # --- Histogram peak (median yerine) ---
    if STEREO_DISPARITY_ESTIMATOR == "mad_median":
        disp_med, inlier_mask = _disparity_mad_median(dx_valid)
    else:
        disp_med, inlier_mask = _disparity_histogram_peak(dx_valid)
    if disp_med is None:
        return None, None, None, None, 0, None

    pts_left = pts_left[inlier_mask]
    pts_right = pts_right[inlier_mask]
    dx_inliers = dx_valid[inlier_mask]
    disp_std = float(np.std(dx_inliers)) if dx_inliers.size > 1 else 0.5
    inlier_count = int(inlier_mask.sum())

    right_box = [
        int(np.clip(x1 - disp_med, 0, w - 1)),
        int(np.clip(y1, 0, h - 1)),
        int(np.clip(x2 - disp_med, 0, w - 1)),
        int(np.clip(y2, 0, h - 1)),
    ]

    return float(disp_med), right_box, pts_left, pts_right, inlier_count, disp_std


# ==================== GERÇEK MESAFE HESAPLAMA (GROUND TRUTH) ====================
def get_ground_truth_distance(client, follower_name="drone1", target_name="drone2"):
    """
    AirSim'den iki drone arasındaki gerçek mesafeyi hesaplar.
    Bu değer ground truth olarak kullanılır.
    
    Returns:
        float: Drone'lar arası Öklid mesafesi (metre)
    """
    try:
        with airsim_lock:
            pose_follower = client.simGetVehiclePose(vehicle_name=follower_name)
            pose_target = client.simGetVehiclePose(vehicle_name=target_name)
        
        # Pozisyonları al (NED koordinat sistemi)
        pos_follower = pose_follower.position
        pos_target = pose_target.position
        
        # Öklid mesafesi hesapla
        dx = pos_target.x_val - pos_follower.x_val
        dy = pos_target.y_val - pos_follower.y_val
        dz = pos_target.z_val - pos_follower.z_val
        
        distance = np.sqrt(dx**2 + dy**2 + dz**2)
        return float(distance)
    except Exception as e:
        print(f"[Ground Truth] Mesafe hesaplama hatası: {e}")
        return None


def get_ground_truth_metrics(client, follower_name="drone1", target_name="drone2", return_body=False):
    """Iki ground-truth metrigi birlikte dondurur (madde 6):

      - dist_3d   : drone'lar arasi 3D Oklid mesafe (m)  -> 3D-norm RMSE icin
      - range_fwd : follower BODY frame'inde hedefin ileri (X) bileseni (m)
                    -> vision derinlik tahmininin (est_x) DOGRU karsiligi.

    Relatif NED vektoru, follower oryantasyonu (quaternion) ile body frame'e
    donusturulur; body-X = ileri menzil. Boylece "distance estimation"
    performansi hem 3D konum hem de saf menzil olarak ayri raporlanabilir.
    """
    try:
        with airsim_lock:
            pose_follower = client.simGetVehiclePose(vehicle_name=follower_name)
            pose_target = client.simGetVehiclePose(vehicle_name=target_name)

        pf = pose_follower.position
        pt = pose_target.position
        d_ned = np.array([pt.x_val - pf.x_val,
                          pt.y_val - pf.y_val,
                          pt.z_val - pf.z_val], dtype=np.float64)

        dist_3d = float(np.linalg.norm(d_ned))

        # Follower quaternion -> body<-world rotasyon (R_bw = R_wb^T)
        q = pose_follower.orientation
        w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
        # body->world rotation matrix
        R_wb = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
            [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        d_body = R_wb.T @ d_ned          # world -> body
        range_fwd = float(d_body[0])     # body-X = ileri menzil

        if return_body:
            return dist_3d, range_fwd, [float(v) for v in d_body]
        return dist_3d, range_fwd
    except Exception as e:
        print(f"[Ground Truth] Metrik hesaplama hatası: {e}")
        return (None, None, None) if return_body else (None, None)

def _quat_to_R(q):
    w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _rodrigues(rv):
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _td_extra(w_body):
    """CAM_TD_CORR: eksen basina ek geri sarma acisi (govde: roll, pitch, yaw)."""
    if not CAM_TD_CORR:
        return np.zeros(3)
    return np.asarray(w_body, dtype=np.float64) * np.array([CAM_TD_ROLLPITCH_S, CAM_TD_ROLLPITCH_S, CAM_TD_YAW_S])


def ground_truth_at_image_time(client, t_img_ns, follower_name="drone1", target_name="drone2"):
    """GT_AT_IMAGE_TIME: poz RPC'leri goruntuden 10-40 ms (en kotu ~190 ms) sonra
    okunuyordu; donuste 14 m'de 16 der/s ile bu 0.06-0.16 m sahte yan hata demek.
    Pozlar durum zaman damgasi ile goruntu damgasi arasindaki dt kadar hiz/acisal
    hizla geri tasinir.
    Donus: (dist_3d, range_fwd, d_body, ego_yaw_img, dt_s)
      - dist/range/d_body: YALNIZ degerlendirme (hedef GT'si algoritmaya girmez)
      - ego_yaw_img: takipcinin KENDI durum kestiriminden (IMU/ego) goruntu anindaki
        yaw'i -> gecikme telafisi (FUSION_DELAY_COMP) icin mesru girdi."""
    try:
        with airsim_lock:
            pf = client.simGetVehiclePose(vehicle_name=follower_name)
            pt = client.simGetVehiclePose(vehicle_name=target_name)
            sf = client.getMultirotorState(vehicle_name=follower_name)
            st = client.getMultirotorState(vehicle_name=target_name)
        dt = 0.0
        if t_img_ns:
            dt = float(np.clip((int(sf.timestamp) - int(t_img_ns)) * 1e-9, 0.0, 0.3))
        v3 = lambda v: np.array([v.x_val, v.y_val, v.z_val], dtype=np.float64)
        kf, kt = sf.kinematics_estimated, st.kinematics_estimated
        w_body = v3(kf.angular_velocity)
        p_f = v3(pf.position) - v3(kf.linear_velocity) * dt
        p_t = v3(pt.position) - v3(kt.linear_velocity) * dt
        R_wb = _quat_to_R(pf.orientation) @ _rodrigues(-w_body * dt) @ _rodrigues(-_td_extra(w_body))
        d_body = R_wb.T @ (p_t - p_f)
        R_ego = _quat_to_R(kf.orientation) @ _rodrigues(-w_body * dt) @ _rodrigues(-_td_extra(w_body))
        ego_yaw = math.atan2(R_ego[1, 0], R_ego[0, 0])
        return float(np.linalg.norm(p_t - p_f)), float(d_body[0]), [float(v) for v in d_body], ego_yaw, dt
    except Exception as e:
        print(f"[Ground Truth] goruntu-zamani GT hatasi: {e}")
        return None, None, None, None, None


def ego_state_at_image_time(client, t_img_ns, follower_name="drone1"):
    """Takipcinin KENDI durumu (ego/IMU kestirimi) goruntu aninda: tutum R_wb, yaw,
    NED hizi. Hedef bilgisi icermez -> algoritmada mesru girdi."""
    try:
        with airsim_lock:
            sf = client.getMultirotorState(vehicle_name=follower_name)
        kf = sf.kinematics_estimated
        dt = 0.0
        if t_img_ns:
            dt = float(np.clip((int(sf.timestamp) - int(t_img_ns)) * 1e-9, 0.0, 0.3))
        w = np.array([kf.angular_velocity.x_val, kf.angular_velocity.y_val, kf.angular_velocity.z_val])
        R = _quat_to_R(kf.orientation) @ _rodrigues(-w * dt) @ _rodrigues(-_td_extra(w))
        v = np.array([kf.linear_velocity.x_val, kf.linear_velocity.y_val, kf.linear_velocity.z_val])
        return {"R": R, "yaw": math.atan2(R[1, 0], R[0, 0]), "v": v, "dt": dt}
    except Exception as e:
        print(f"[Ego] goruntu-zamani ego durum hatasi: {e}")
        return None


# ==================== BAĞLANTI VE KALKIŞ ====================
def connect_client():
    """AirSim bağlantısını kur"""
    client = airsim.MultirotorClient()
    with airsim_lock:
        client.confirmConnection()
    return client

def arm_and_takeoff(client, vehicle_name, altitude):
    """Drone'u hazırla ve kaldır"""
    print(f"[{vehicle_name}] Hazırlanıyor...")
    with airsim_lock:
        client.enableApiControl(True, vehicle_name)
    with airsim_lock:
        client.armDisarm(True, vehicle_name)
    
    print(f"[{vehicle_name}] Kalkış yapılıyor...")
    with airsim_lock:
        takeoff_future = client.takeoffAsync(vehicle_name=vehicle_name)
    takeoff_future.join()
    
    print(f"[{vehicle_name}] Hedef yüksekliğe çıkılıyor: {abs(altitude)}m")
    with airsim_lock:
        moveToZ_future = client.moveToZAsync(altitude, 2.0, vehicle_name=vehicle_name)
    moveToZ_future.join()
    
    print(f"[{vehicle_name}] Hazır!")

# ==================== OTOMATİK HEDEF DRONE GÖREVİ ====================
def run_scripted_target_mission(client, vehicle_name="drone2"):
    """
    Hedef drone icin uzun sureli, periyodik 5 m sapmali manevra senaryosu.
    Her 30 sn'lik dongu icinde 6 segment (her biri 5 sn = 5 m yer degistirme):
        1) Duz ileri
        2) Ileri  + 5 m yukari
        3) Ileri  + 5 m saga
        4) Hover  + 5 m asagi
        5) Hover  + 5 m sola
        6) Duz ileri
    Bu sayede takipci, hem seyir halinde hem hover'da yapilan dikey/yanal
    manevralari ayri ayri test edebilir; +X net ilerleme korunur, dikey/yanal
    bilesenler simetrik oldugundan hedef ortalamada agaclarin uzerinde kalir.
    """
    SCRIPT_SPEED   = 2.0    # m/s (ileri segmentleri)
    LATERAL_SPEED  = 1.0    # m/s; 5 sn x 1 m/s = 5 m sapma (yan/dikey segmentleri)
    SEGMENT_SEC    = 5.0    # her segment suresi

    # --- Bina engelinden kacinma (~t=95 s civari) ---
    # 80-90 s arasinda pattern'i gecici olarak override edip saga + yukari kaydiriyoruz.
    # AirSim body frame: +Y = sag, -Y = sol, -Z = yukari.
    # (90-80) x 0.5 = 5 m saga, (90-80) x 0.5 = 5 m yukari
    AVOID_T0        = 80.0
    AVOID_T1        = 90.0
    AVOID_VY        = -1.5   # m/s → 5 m saga
    AVOID_VZ        = -0.5   # m/s → 5 m yukari (AirSim -Z = yukari)

    # AirSim body frame: +X ileri, +Y sag, +Z asagi
    pattern = [
        (SCRIPT_SPEED,  0.0,             0.0,            "Duz ileri"),
        (SCRIPT_SPEED,  0.0,            -LATERAL_SPEED,  "Ileri + Yukari (+5 m)"),
        (SCRIPT_SPEED, +LATERAL_SPEED,   0.0,            "Ileri + Saga   (+5 m)"),
        (0.0,           0.0,            +LATERAL_SPEED,  "Hover + Asagi  (-5 m)"),
        (0.0,          -LATERAL_SPEED,   0.0,            "Hover + Sola   (-5 m)"),
        (SCRIPT_SPEED,  0.0,             0.0,            "Duz ileri (recover)"),
    ]
    cycle_sec = SEGMENT_SEC * len(pattern)

    print(f"[Target Drone] Periyodik manevra senaryosu: "
          f"{MISSION_DURATION_SEC:.0f} sn (cycle={cycle_sec:.0f} sn, alt={TARGET_ALTITUDE:.1f} m)")

    start_time = time.time()
    last_seg_idx = -1

    try:
        while not stop_event.is_set():
            elapsed = time.time() - start_time

            if elapsed >= MISSION_DURATION_SEC:
                print(f"[Target Script] Gorev tamamlandi! (elapsed: {elapsed:.1f}s)")
                mission_complete_event.set()
                stop_event.set()
                break

            if AVOID_T0 <= elapsed < AVOID_T1:
                # Bina avoidance: pattern'i bypass et, sabit saga + ileri
                vx, vy, vz, label = SCRIPT_SPEED, AVOID_VY, AVOID_VZ, "AVOIDANCE: bina icin saga+yukari"
                seg_idx = -1
            else:
                t_in_cycle = elapsed % cycle_sec
                seg_idx = min(int(t_in_cycle // SEGMENT_SEC), len(pattern) - 1)
                vx, vy, vz, label = pattern[seg_idx]

            if seg_idx != last_seg_idx:
                if seg_idx == -1:
                    print(f"[Target Script] t={elapsed:5.1f}s {label}")
                else:
                    cycle_no = int(elapsed // cycle_sec) + 1
                    print(f"[Target Script] t={elapsed:5.1f}s "
                          f"cycle{cycle_no} seg{seg_idx+1}/{len(pattern)}: {label}")
                last_seg_idx = seg_idx

            with airsim_lock:
                client.moveByVelocityBodyFrameAsync(
                    vx, vy, vz,
                    duration=CONTROL_DT * 2,
                    yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
                    vehicle_name=vehicle_name
                )

            time.sleep(CONTROL_DT)

    except Exception as e:
        print(f"[Target Drone] Script Hatası: {e}")
    finally:
        with airsim_lock:
            client.moveByVelocityBodyFrameAsync(0, 0, 0, 1, vehicle_name=vehicle_name)
        print("[Target Drone] Otomatik uçuş sonlandırıldı.")

# ==================== TAKİP EDEN DRONE DAVRANIŞI (YENİ AKADEMİK VERSİYON) ====================
def follower_drone_behaviour(client, follower_name="drone1"):
    print(f"[Follower] Profesyonel Takip Modu: Body-Frame EKF")

    # LQR Kontrolcüler (Body frame'de) - PI yapisinda durum geri-beslemeli optimum kontrol
    lqr_x = LQRController1D(q_pos=LQR_Q_POS_XY, q_int=LQR_Q_INT_XY, r=LQR_R)  # Mesafe
    lqr_y = LQRController1D(q_pos=LQR_Q_POS_XY, q_int=LQR_Q_INT_XY, r=LQR_R)  # Yana kayma
    # Z icin daha kucuk integral siniri (windup'a yatkin)
    lqr_z = LQRController1D(q_pos=LQR_Q_POS_Z,  q_int=LQR_Q_INT_Z,  r=LQR_R,
                            max_integral=LQR_MAX_INTEGRAL_Z)

    if FUSION_MODE == "loose_k":
        estimator = FusionWorldEstimator() if FUSION_FRAME == "world" else FusionStateEstimator()
    else:
        estimator = DroneStateEstimator()
    if FUSION_FRAME == "world" and EKF_GATE_CHI2 > 0:
        raise ValueError("FUSION_FRAME='world' ile EKF_GATE_CHI2 kullanilamaz")
    fusion_w0 = None
    no_detection_counter = 0
    prev_cmd_vx = 0.0
    prev_cmd_vy = 0.0
    prev_cmd_vz = 0.0
    prev_yaw_rate = 0.0
    # RMSE'ye sadece YENI olcumler girsin: ayni timestamp'i ikinci kez sayma.
    last_rmse_timestamp = 0.0
    # EKF'e de her olcum yalniz BIR kez verilsin (asagida detay).
    last_ekf_timestamp = 0.0
    prev_follower_yaw = None
    gate_rejected_ts = -1.0
    lost_reset_done = False
    last_measurement_time = None
    coasting_reported = False
    
    try:
        while not stop_event.is_set():
            # 0. Ego yaw (takipcinin kendi durum kestirimi; hedef GT'si degil)
            if EKF_EGO_YAW_COMPENSATION or YAW_CONTROL_MODE == "braking" or FUSION_FRAME == "world":
                with airsim_lock:
                    _kin = client.getMultirotorState(vehicle_name=follower_name).kinematics_estimated
                _q = _kin.orientation
                if hasattr(estimator, "set_ego"):
                    estimator.set_ego(_quat_to_R(_q), [_kin.linear_velocity.x_val, _kin.linear_velocity.y_val,
                                                      _kin.linear_velocity.z_val])
                follower_yaw = math.atan2(2 * (_q.w_val * _q.z_val + _q.x_val * _q.y_val),
                                          1 - 2 * (_q.y_val * _q.y_val + _q.z_val * _q.z_val))
                if EKF_EGO_YAW_COMPENSATION and prev_follower_yaw is not None:
                    dpsi = math.atan2(math.sin(follower_yaw - prev_follower_yaw),
                                      math.cos(follower_yaw - prev_follower_yaw))
                    estimator.rotate_yaw(dpsi)
                prev_follower_yaw = follower_yaw

            # 1. Veri Okuma (GENİŞLETİLMİŞ - mode/scale dahil)
            with detection_lock:
                local_left_box = latest_detection["left_box"]
                local_right_box = latest_detection["right_box"]
                local_shape = latest_detection["frame_shape"]
                timestamp = latest_detection["timestamp"]
                local_metric = latest_detection.get("metric_coords")
                # Adaptif EKF için yeni alanlar
                current_mode = latest_detection.get("mode", "MONO")
                current_scale = latest_detection.get("scale_s")
                local_disp_med = latest_detection.get("disp_med")
                local_sigma_xyz = latest_detection.get("meas_sigma_xyz")  # KAMERA frame
                # Goruntu aninda orneklenmis zaman-senkron GT
                local_gt_dist = latest_detection.get("gt_dist_3d")
                local_gt_range = latest_detection.get("gt_range_fwd")
                local_gt_body = latest_detection.get("gt_body")
                local_capture_time = latest_detection.get("capture_time")
                local_capture_ego = latest_detection.get("capture_ego")
                local_capture_yaw = local_capture_ego["yaw"] if local_capture_ego else None
                local_fusion_mono = latest_detection.get("fusion_mono")
                local_fusion_mono_sigma = latest_detection.get("fusion_mono_sigma")
                local_fusion_mono_w = latest_detection.get("fusion_mono_w")
                local_fusion_stereo = latest_detection.get("fusion_stereo")
                local_fusion_stereo_sigma = latest_detection.get("fusion_stereo_sigma")
                # Olcumun gercek kaynagi (STEREO triangulasyon / MONO W-prior)
                local_meas_src = latest_detection.get("meas_src")

            is_fresh = (time.time() - timestamp) < DETECTION_TIMEOUT
            
            measurement_body = None

            # 2. Görüntüden Metrik Konuma Geçiş (VİZYON SİSTEMİ)
            # Kamera->body permutasyonuna ek olarak LEVER-ARM duzeltmesi:
            # olcum sol kamera merkezinden, GT govde merkezinden — kamera
            # govdenin 0.4 m onunde oldugundan duzeltilmezse sabit bias.
            if is_fresh and local_metric is not None:
                # Kamera frame -> Body frame dönüşümü
                target_x_body = local_metric[2] + CAM_OFFSET_X_BODY
                target_y_body = local_metric[0] + CAM_OFFSET_Y_BODY
                target_z_body = local_metric[1]
                measurement_body = [target_x_body, target_y_body, target_z_body]
            elif is_fresh and local_shape is not None:
                focal_length_px = compute_focal_length_px(local_shape[1], CAMERA_FOV)
                cam_coords = None

                # Öncelik stereo derinlikte — temiz disp_med varsa onu kullan
                if local_left_box is not None and local_right_box is not None:
                    cam_coords = stereo_to_metric_coordinates(
                        local_left_box, local_right_box, local_shape, focal_length_px,
                        disparity_px=local_disp_med
                    )

                # Stereo başarısızsa mono genişlik tahmini ile devam
                if cam_coords is None and local_left_box is not None:
                    cam_coords = pixel_to_metric_coordinates(
                        local_left_box, local_shape, focal_length_px
                    )

                if cam_coords is not None:
                    # KOORDİNAT DÖNÜŞÜMÜ (CAMERA FRAME -> BODY FRAME)
                    # AirSim/Drone Body Frame: X (İleri), Y (Sağ), Z (Aşağı)
                    # Kamera Frame:            Z (İleri), X (Sağ), Y (Aşağı)
                    # + lever-arm duzeltmesi (kamera govde merkezinde degil)
                    target_x_body = cam_coords[2] + CAM_OFFSET_X_BODY
                    target_y_body = cam_coords[0] + CAM_OFFSET_Y_BODY
                    target_z_body = cam_coords[1]
                    measurement_body = [target_x_body, target_y_body, target_z_body]
            
            # Hedefin görülüp görülmediğini kontrol et
            # 3. Durum Kestirimi (EKF - BODY FRAME) - MESAFE-ADAPTIF ANIZOTROPIK R
            # Izotropik fallback (anizotropik sigma yoksa eski davranis)
            meas_sigma = MEAS_SIGMA_MONO_NORMAL
            if current_mode == "STEREO":
                meas_sigma = MEAS_SIGMA_STEREO
            elif current_mode == "MONO":
                if current_scale is not None and current_scale < TINY_SCALE_TH:
                    meas_sigma = MEAS_SIGMA_MONO_TINY
                else:
                    meas_sigma = MEAS_SIGMA_MONO_NORMAL

            # KAMERA->BODY permutasyon (konum ile ayni):
            #   X_body = Z_cam, Y_body = X_cam, Z_body = Y_cam
            # Boylece mesafenin karesiyle buyuyen derinlik belirsizligi
            # body-X (ileri/mesafe) eksenine dogru atanir.
            meas_sigma_xyz_body = None
            if local_sigma_xyz is not None:
                sxc, syc, szc = local_sigma_xyz
                meas_sigma_xyz_body = (float(szc), float(sxc), float(syc))

            # AYNI OLCUMU EKF'E TEKRAR VERME: kontrol dongusu (20 Hz) kamera
            # thread'inden (~5 Hz) hizlidir; ayni detection her turda "yeni
            # olcum" gibi correct edilirse filtre bayat veriye asiri agirlik
            # verir -> lag + bias. Timestamp ilerlemediyse predict-only.
            ekf_measurement = None
            if measurement_body is not None and timestamp > last_ekf_timestamp:
                ekf_measurement = measurement_body
                last_ekf_timestamp = timestamp
                if (EKF_GATE_CHI2 > 0 and estimator.initialized and last_measurement_time is not None
                        and time.time() - last_measurement_time <= EKF_GATE_MAX_AGE_S):
                    if meas_sigma_xyz_body is not None:
                        _R = np.diag([float(v) ** 2 for v in meas_sigma_xyz_body]).astype(np.float32)
                    else:
                        _R = np.eye(3, dtype=np.float32) * float(meas_sigma) ** 2
                    if estimator.mahalanobis2(ekf_measurement, _R) > EKF_GATE_CHI2:
                        tracking_stats["gate_rejected"] += 1
                        gate_rejected_ts = timestamp
                        ekf_measurement = None
            if measurement_body is not None and timestamp == gate_rejected_ts:
                measurement_body = None  # kapidan donen tespit sonraki turlarda da yok sayilir

            if measurement_body is not None:
                no_detection_counter = 0
                last_measurement_time = time.time()
                coasting_reported = False
                lost_reset_done = False
            elif ekf_measurement is None:
                no_detection_counter += 1

            eval_dpsi, eval_delay = 0.0, 0.0
            if FUSION_MODE == "loose_k":
                _fm = _fs = _Rm = _Rs = None
                if ekf_measurement is not None and is_fresh:
                    if local_fusion_stereo is not None and local_fusion_stereo_sigma is not None:
                        _fs = _cam_to_body(local_fusion_stereo)
                        _Rs = _sigma_cam_to_R_body(local_fusion_stereo_sigma)
                    if (local_fusion_mono is not None and local_fusion_mono_sigma is not None and local_fusion_mono_w
                            and FUSION_SENSORS != "stereo"):
                        if fusion_w0 is None:
                            fusion_w0 = float(local_fusion_mono_w)   # k bu W0'a gore tanimli
                        _scale = fusion_w0 / float(local_fusion_mono_w)  # dis W guncellemesini W0 tabanina cevir
                        _fm = _cam_to_body(np.asarray(local_fusion_mono) * _scale)
                        _Rm = _sigma_cam_to_R_body(np.asarray(local_fusion_mono_sigma) * _scale)
                    _trunc = False
                    if BOX_EDGE_GUARD and local_left_box is not None and local_shape is not None:
                        _x1, _y1, _x2, _y2 = [float(v) for v in local_left_box[:4]]
                        _H, _W = float(local_shape[0]), float(local_shape[1]); _m = BOX_EDGE_MARGIN_PX
                        _tv = _y1 <= _m or _y2 >= _H - 1 - _m
                        _th = _x1 <= _m or _x2 >= _W - 1 - _m
                        if _tv or _th:
                            _trunc = True
                            tracking_stats["edge_trunc"] = tracking_stats.get("edge_trunc", 0) + 1
                            _fm = _Rm = None
                            if _fs is not None and _Rs is not None:
                                _fpx = compute_focal_length_px(_W, CAMERA_FOV); _d = max(0.5, float(_fs[0]))
                                _Rs = np.array(_Rs, dtype=np.float64).copy()
                                _Rs[0, 0] += (BOX_EDGE_DEPTH_FRAC * _d) ** 2
                                if _th:
                                    _Rs[1, 1] += (_d * 0.5 * (_x2 - _x1) / _fpx) ** 2
                                if _tv:
                                    _Rs[2, 2] += (_d * 0.5 * (_y2 - _y1) / _fpx) ** 2
                    if _fs is None and _fm is None and FUSION_SENSORS == "both" and not _trunc:   # yalniz eski tek olcum var (yedek yol)
                        _fs = ekf_measurement
                        _Rs = (np.diag([float(v) ** 2 for v in meas_sigma_xyz_body])
                               if meas_sigma_xyz_body is not None else np.eye(3) * float(meas_sigma) ** 2)
                _delay = 0.0
                if (FUSION_DELAY_COMP and FUSION_FRAME != "world" and (_fs is not None or _fm is not None)
                        and local_capture_time is not None and local_capture_yaw is not None
                        and prev_follower_yaw is not None):
                    # Olcum cekim anindaki govde cercevesinde; filtre simdiki cercevede.
                    _dpsi = math.atan2(math.sin(prev_follower_yaw - local_capture_yaw),
                                       math.cos(prev_follower_yaw - local_capture_yaw))
                    _c, _s = math.cos(_dpsi), math.sin(_dpsi)
                    _Tz = np.array([[_c, _s, 0.0], [-_s, _c, 0.0], [0.0, 0.0, 1.0]])
                    if _fs is not None:
                        _fs = list(_Tz @ np.asarray(_fs, dtype=np.float64)); _Rs = _Tz @ np.asarray(_Rs) @ _Tz.T
                    if _fm is not None:
                        _fm = list(_Tz @ np.asarray(_fm, dtype=np.float64)); _Rm = _Tz @ np.asarray(_Rm) @ _Tz.T
                    _delay = float(np.clip(time.time() - local_capture_time, 0.0, 0.5))
                    eval_dpsi, eval_delay = _dpsi, _delay
                    tracking_stats["delay_comp_sum_s"] = tracking_stats.get("delay_comp_sum_s", 0.0) + _delay
                    tracking_stats["delay_comp_n"] = tracking_stats.get("delay_comp_n", 0) + 1
                if FUSION_FRAME == "world":
                    _kw = {}
                    if (_fs is not None or _fm is not None) and local_capture_ego is not None and local_capture_time is not None:
                        _delay = float(np.clip(time.time() - local_capture_time, 0.0, 0.5))
                        _kw = {"R_cap": local_capture_ego["R"], "v_f_cap": local_capture_ego["v"]}
                        eval_delay = max(_delay, 1e-9)   # degerlendirme state_at ile cekim anina
                    estimated_body = estimator.update_fusion(mono=_fm, R_mono=_Rm, stereo=_fs, R_stereo=_Rs,
                                                             delay_s=_delay, **_kw)
                else:
                    estimated_body = estimator.update_fusion(mono=_fm, R_mono=_Rm, stereo=_fs, R_stereo=_Rs,
                                                             delay_s=_delay)
            else:
                estimated_body = estimator.update(
                    ekf_measurement,
                    meas_sigma=meas_sigma,
                    meas_sigma_xyz=meas_sigma_xyz_body,
                )
            est_x, est_y, est_z = estimated_body[0], estimated_body[1], estimated_body[2]
            _R_ctrl = None   # kontrol eksenleri (dunya -> kontrol); None = tam govde
            if CONTROL_FRAME == "level" and isinstance(estimator, FusionWorldEstimator):
                _psi_now = math.atan2(estimator.R_now[1, 0], estimator.R_now[0, 0])
                _c, _s = math.cos(_psi_now), math.sin(_psi_now)
                _R_ctrl = np.array([[_c, -_s, 0.0], [_s, _c, 0.0], [0.0, 0.0, 1.0]])
                est_x, est_y, est_z = [float(v) for v in _R_ctrl.T @ estimator.x[:3, 0]]
            # Degerlendirme kestirimi: GT cekim anindadir; gecikme telafili filtrede durum
            # SIMDIKI ana aittir -> cekim anina geri yansitilir (kontrol simdiki durumu kullanir).
            if (eval_delay > 0.0 or eval_dpsi != 0.0) and hasattr(estimator, "state_at"):
                eval_body, eval_Pp = estimator.state_at(eval_delay, eval_dpsi)
            else:
                eval_body, eval_Pp = np.asarray(estimated_body, dtype=np.float64), np.asarray(estimator.P[:3, :3], dtype=np.float64)
            
            # RMSE veri toplama — sıkı kurallar:
            #  (a) Bu turda gercekten YENI bir detection olmali (timestamp ilerlemis),
            #  (b) measurement_body taze ve mevcut olmali,
            #  (c) GT alinabilmis olmali,
            #  (d) Outlier (drone gorulmedigi halde EKF predict-only veya yanlis
            #      triangulation) hatasini RMSE'ye katma.
            is_new_measurement = (
                measurement_body is not None
                and is_fresh
                and timestamp > last_rmse_timestamp
            )
            if is_new_measurement:
                estimated_dist = float(np.linalg.norm(eval_body))   # 3D-norm
                est_range_fwd = float(eval_body[0])                 # vision derinligi (body-X)
                # GT goruntunun yakalandigi ANDA kamera thread'inde orneklendi
                # (zaman-senkron). Kontrol dongusunde yeniden okumak, olcum ile
                # GT arasina 0.1-0.5 s koyup manevralarda sahte hata uretiyordu.
                gt_dist, gt_range_fwd = local_gt_dist, local_gt_range
                if gt_dist is None:
                    gt_dist, gt_range_fwd = get_ground_truth_metrics(
                        client, follower_name, "drone2")

                if gt_dist is not None and gt_dist > 0:
                    # Outlier red: detection guvenilmez ise saymadan ge.
                    if abs(estimated_dist - gt_dist) > RMSE_OUTLIER_M:
                        rmse_outlier_count[0] += 1
                    if abs(estimated_dist - gt_dist) <= RMSE_OUTLIER_M:
                        current_time = time.time()
                        _sx = _sy = _sz = None
                        if meas_sigma_xyz_body is not None:
                            _sx, _sy, _sz = meas_sigma_xyz_body
                        # YEREL-YATAY (local-level) EKSEN: yercekimine hizali, yaw'a gore ileri/sag, asagi = yercekimi.
                        # Govde ekseni takipcinin kendi yalpa/yunuslamasini icerir (hedef hatasi degil); makale
                        # degerlendirmesi bu eksende. T = Rz(psi)^T R_cap (cekim ani tutumu, kamera t_d duzeltmeli).
                        _lv = {}
                        _Rc = (local_capture_ego or {}).get("R") if isinstance(local_capture_ego, dict) else None
                        if _Rc is not None:
                            _Rc = np.asarray(_Rc, dtype=np.float64)
                            _ps = math.atan2(_Rc[1, 0], _Rc[0, 0]); _cp, _sp = math.cos(_ps), math.sin(_ps)
                            _T = np.array([[_cp, -_sp, 0.0], [_sp, _cp, 0.0], [0.0, 0.0, 1.0]]).T @ _Rc
                            _vl = lambda v: (_T @ np.asarray(v, dtype=np.float64).reshape(3)).tolist()
                            _el, _ml = _vl(eval_body), _vl(measurement_body)
                            _gl = _vl(local_gt_body) if local_gt_body else [None] * 3
                            _Pl = _T @ np.asarray(eval_Pp, dtype=np.float64) @ _T.T
                            _Rl = _T   # govde -> yerel-yatay; egim/yalpa: govde x/y eksenlerinin ufka gore acisi
                            _lv = {"est_lx": _el[0], "est_ly": _el[1], "est_lz": _el[2],
                                   "gt_lx": _gl[0], "gt_ly": _gl[1], "gt_lz": _gl[2],
                                   "meas_lx": _ml[0], "meas_ly": _ml[1], "meas_lz": _ml[2],
                                   "p_sig_lx": float(np.sqrt(_Pl[0, 0])), "p_sig_ly": float(np.sqrt(_Pl[1, 1])),
                                   "p_sig_lz": float(np.sqrt(_Pl[2, 2])),
                                   "cap_pitch_deg": math.degrees(math.asin(max(-1.0, min(1.0, -_Rc[2, 0])))),
                                   "cap_roll_deg": math.degrees(math.atan2(_Rc[2, 1], _Rc[2, 2]))}
                        # TAM NEES e^T P^-1 e (eksen donusumunden bagimsiz; kosegen yaklasimi doner eksende sisirir)
                        if local_gt_body:
                            try:
                                _e = np.asarray(eval_body, dtype=np.float64).reshape(3) - np.asarray(local_gt_body, dtype=np.float64)
                                _Pf = np.asarray(eval_Pp, dtype=np.float64)
                                _lv["nees"] = float(_e @ np.linalg.solve(_Pf, _e))
                                _lv.update({"P_xx": _Pf[0, 0], "P_xy": _Pf[0, 1], "P_xz": _Pf[0, 2],
                                            "P_yy": _Pf[1, 1], "P_yz": _Pf[1, 2], "P_zz": _Pf[2, 2]})
                            except Exception:
                                pass
                        with distance_data_lock:
                            # 3D-norm metrigi
                            estimated_distances.append(estimated_dist)
                            ground_truth_distances.append(gt_dist)
                            distance_timestamps.append(current_time)
                            # range-only metrigi (AYRI raporlanir)
                            if gt_range_fwd is not None:
                                estimated_ranges.append(est_range_fwd)
                                ground_truth_ranges.append(float(gt_range_fwd))
                            # Ham frame kaydi (CSV / reproducibility)
                            frame_log_rows.append({
                                "t": current_time,
                                # Gercek olcum kaynagi; mode-state degil.
                                "mode": (local_meas_src or current_mode),
                                "scale": current_scale,
                                "est_x": float(eval_body[0]),
                                "est_y": float(eval_body[1]),
                                "est_z": float(eval_body[2]),
                                "est_dist_3d": estimated_dist,
                                "gt_dist_3d": float(gt_dist),
                                "est_range_fwd": est_range_fwd,
                                "gt_range_fwd": (float(gt_range_fwd)
                                                 if gt_range_fwd is not None else None),
                                "meas_range_fwd": float(measurement_body[0]),
                                "gt_x": local_gt_body[0] if local_gt_body else None,
                                "gt_y": local_gt_body[1] if local_gt_body else None,
                                "gt_z": local_gt_body[2] if local_gt_body else None,
                                "meas_x": float(measurement_body[0]),
                                "meas_y": float(measurement_body[1]),
                                "meas_z": float(measurement_body[2]),
                                "latency_s": (current_time - local_capture_time) if local_capture_time else None,
                                "follower_yaw_deg": math.degrees(prev_follower_yaw) if prev_follower_yaw is not None else None,
                                "fusion_k": estimator.get_k() if hasattr(estimator, "get_k") else None,
                                "ar_mono_sy": (float(estimator.R_scale_log["mono"][1]) if "mono" in getattr(estimator, "R_scale_log", {}) else None),
                                "ar_stereo_sy": (float(estimator.R_scale_log["stereo"][1]) if "stereo" in getattr(estimator, "R_scale_log", {}) else None),
                                "sigma_x": _sx, "sigma_y": _sy, "sigma_z": _sz,
                                "p_sig_x": float(np.sqrt(eval_Pp[0, 0])),
                                "p_sig_y": float(np.sqrt(eval_Pp[1, 1])),
                                "p_sig_z": float(np.sqrt(eval_Pp[2, 2])),
                                "nis_mono": (getattr(estimator, "last_nis", {}).pop("mono", None)),
                                "gm_by_deg": (estimator.get_gm_bias_deg()[0] if hasattr(estimator, "get_gm_bias_deg") else None),
                                "gm_bz_deg": (estimator.get_gm_bias_deg()[1] if hasattr(estimator, "get_gm_bias_deg") else None),
                                "nis_stereo": (getattr(estimator, "last_nis", {}).pop("stereo", None)),
                                **_lv,
                            })
                        last_rmse_timestamp = timestamp

            # 4. Kontrol Döngüsü
            # Mesafe-bazli adaptif kazanc carpani (yaw/strafe/Z icin; X haric).
            range_f = 1.0
            lost_s = (time.time() - last_measurement_time) if last_measurement_time else 1e9
            coasting = (TRACK_COAST_MAX_S > 0 and no_detection_counter > 10 and estimator.initialized
                        and lost_s <= TRACK_COAST_MAX_S
                        and estimator.horizontal_sigma() <= TRACK_COAST_MAX_POS_SIGMA_M)
            if coasting and not coasting_reported:
                print(f"[Follower] Hedef gorus disi: EKF tahminiyle takip suruyor (en fazla {TRACK_COAST_MAX_S:.1f} s)")
                coasting_reported = True
                tracking_stats["coast_episodes"] += 1
            if coasting:
                tracking_stats["coast_s"] += CONTROL_DT
                if TRACK_COAST_VEL_DECAY_S > 0:
                    estimator.x[3:6, 0] *= math.exp(-CONTROL_DT / TRACK_COAST_VEL_DECAY_S)  # yalniz hiz; 7. durum k sonumlenmez
            if no_detection_counter > 10 and not coasting:
                cmd_vx, cmd_vy, cmd_vz = 0, 0, 0
                if not lost_reset_done:  # (eski: counter == 11; gorus disi takipten sonra da calissin)
                    lost_reset_done = True
                    lqr_x.reset(); lqr_y.reset(); lqr_z.reset(); estimator.reset()
                    print(f"[Follower] Hedef kayıp. Duruluyor.")
            else:
                # Hedefe ileri mesafe (body-X). Yakin -> agresif, uzak -> yumusak.
                range_f = range_gain_factor(max(0.1, est_x))
                _rfl = range_f if RANGE_SCALE_LIMITS else 1.0   # sinir/ileri-besleme olcegi

                gap_des = SAFE_DISTANCE
                _rss = (LONG_GAP_MODE == "rss" and isinstance(estimator, FusionWorldEstimator))
                if _rss:
                    _Rc = estimator.R_now if _R_ctrl is None else _R_ctrl
                    _vf_fwd = float((_Rc.T @ estimator.v_f_now)[0])
                    _vt_fwd = float((_Rc.T @ estimator.x[3:6, 0])[0])
                    _d0 = SAFE_DISTANCE
                    if GAP_D0_SLOW_M is not None:
                        _w = min(1.0, max(0.0, (GAP_D0_VT_HI - _vt_fwd) / (GAP_D0_VT_HI - GAP_D0_VT_LO)))
                        _d0 = SAFE_DISTANCE + _w * (GAP_D0_SLOW_M - SAFE_DISTANCE)
                    gap_des = _d0 + max(0.0, _vf_fwd) * GAP_RHO_S + max(
                        0.0, _vf_fwd ** 2 / (2 * GAP_BRAKE_A_F) - max(0.0, _vt_fwd) ** 2 / (2 * GAP_BRAKE_A_T))
                    gap_des = min(gap_des, GAP_MAX_M)
                    tracking_stats["gap_des_last"] = gap_des
                error_x = est_x - gap_des
                error_y = est_y
                target_z_desired = FOLLOW_HEIGHT_OFFSET
                error_z = est_z - target_z_desired

                # Deadband: küçük hatalarda 0'a çekerek titremeyi azalt
                if abs(error_x) < POS_TOL_X:
                    error_x = 0.0
                if abs(error_y) < POS_TOL_Y:
                    error_y = 0.0
                if abs(error_z) < POS_TOL_Z:
                    error_z = 0.0

                # ===== EKF HEDEF HIZI - FEEDFORWARD =====
                # Hedef ani manevra yaptiginda LQR'in pozisyon hatasi ile yetismesi
                # gecikiyor; EKF'in vx,vz tahminini dogrudan ekleyerek lag azalir.
                target_vel = estimator.get_velocity()    # [vx,vy,vz] body frame
                if _R_ctrl is not None:
                    target_vel = _R_ctrl.T @ (estimator.x[3:6, 0] - estimator.v_f_now)
                target_vx_ff = float(target_vel[0])
                target_vz_ff = float(target_vel[2])
                if FOLLOWER_FF_MODE == "target_abs" and isinstance(estimator, FusionWorldEstimator):
                    # Mutlak hedef hizi dogrudan durumdan (v_t), simdiki kontrol eksenlerinde
                    _vt_body = (estimator.R_now if _R_ctrl is None else _R_ctrl).T @ estimator.x[3:6, 0]
                    target_vx_ff = float(_vt_body[0])
                    target_vz_ff = float(_vt_body[2])
                elif FOLLOWER_FF_MODE == "target_abs":
                    with airsim_lock:
                        _kin = client.getMultirotorState(vehicle_name=follower_name).kinematics_estimated
                    _q = _kin.orientation
                    _w, _x, _y, _z = _q.w_val, _q.x_val, _q.y_val, _q.z_val
                    _R_wb = np.array([
                        [1 - 2 * (_y * _y + _z * _z), 2 * (_x * _y - _z * _w), 2 * (_x * _z + _y * _w)],
                        [2 * (_x * _y + _z * _w), 1 - 2 * (_x * _x + _z * _z), 2 * (_y * _z - _x * _w)],
                        [2 * (_x * _z - _y * _w), 2 * (_y * _z + _x * _w), 1 - 2 * (_x * _x + _y * _y)]])
                    _v = _kin.linear_velocity
                    ego_body = _R_wb.T @ np.array([_v.x_val, _v.y_val, _v.z_val])
                    target_vx_ff += float(ego_body[0])
                    target_vz_ff += float(ego_body[2])

                # X (ileri-geri) DEGISMEZ — mesafe senkronizasyonu korunur.
                if X_CONTROL_MODE == "braking":
                    _ex = abs(error_x)
                    _vfb = GAP_BRAKE_A_F * (-GAP_RHO_S + math.sqrt(GAP_RHO_S ** 2 + 2 * _ex / GAP_BRAKE_A_F))
                    cmd_vx = math.copysign(min(_vfb, X_BRAKE_K_MAX * _ex), error_x) + target_vx_ff
                else:
                    cmd_vx = lqr_x.compute(error_x) + target_vx_ff

                # Z feedforward mesafeye gore olceklenir: uzaktayken hedef
                # yukari/asagi gidince drone ANI firlamaz (yumusak takip).
                if Z_CONTROL_MODE == "braking":
                    _kz = math.sqrt(2 * Z_BRAKE_ACCEL_MPS2 / Z_BRAKE_LINEAR_M)
                    if abs(error_z) < Z_BRAKE_LINEAR_M:
                        _vz_fb = _kz * error_z
                    else:
                        _vz_fb = math.copysign(math.sqrt(2 * Z_BRAKE_ACCEL_MPS2 * abs(error_z)), error_z)
                    cmd_vz = (float(np.clip(_vz_fb, -Z_BRAKE_VMAX_MPS, Z_BRAKE_VMAX_MPS))
                              + Z_VELOCITY_FF_GAIN * _rfl * target_vz_ff)
                else:
                    cmd_vz = lqr_z.compute(error_z) + Z_VELOCITY_FF_GAIN * _rfl * target_vz_ff

                # YAW + STRAFE DECOUPLE
                if abs(est_y) > YAW_DEADZONE_M:
                    cmd_vy = 0.0
                else:
                    cmd_vy = lqr_y.compute(error_y)

                # Daha cumert X limit (yakinken bile geri cekilme kapasitesi) — X sabit
                max_vx_dyn = np.clip(abs(error_x) * VX_ERR_GAIN, VX_MIN, VX_MAX)
                if FOLLOWER_FF_MODE == "target_abs":
                    # Hedef 1.5 m/s'den hizliysa kucuk hatada limit ileri-beslemeyi kesmesin
                    max_vx_dyn = max(max_vx_dyn, min(VX_MAX, abs(target_vx_ff) + 0.5))
                cmd_vx = np.clip(cmd_vx, -max_vx_dyn, max_vx_dyn)
                if _rss:
                    # Kapanma hizi frenleme egrisi: gecikme rho altinda GAP_D_MIN_M'de durabilecek en buyuk hiz
                    _room = max(0.0, est_x - GAP_D_MIN_M)
                    _vc_max = GAP_BRAKE_A_F * (-GAP_RHO_S + math.sqrt(GAP_RHO_S ** 2 + 2 * _room / GAP_BRAKE_A_F))
                    cmd_vx = float(max(min(cmd_vx, _vt_fwd + _vc_max), -VX_MAX))

                # Yan strafe limiti mesafeye gore: uzakta kucuk (yalpalamayi onler)
                cmd_vy = np.clip(cmd_vy, -CMD_VY_MAX * _rfl, CMD_VY_MAX * _rfl)

                # Asimetrik + mesafe-olcekli Z clip: uzakta dusuk dikey hiz
                cmd_vz = np.clip(cmd_vz,
                                 -VERTICAL_SPEED_UP * _rfl,
                                 VERTICAL_SPEED_DOWN * _rfl)

            # 5. Eyleyiciye Gönder (ACTUATOR)
            # Yaw sadece buyuk lateral hatada; KP ve siniri mesafeye gore olcekli.
            # Uzakta yavas dondur (hedef sahneden yavas cikar), yakinda hizli.
            yaw_rate_deg = 0.0
            tracking_active = no_detection_counter <= 10 or coasting
            if YAW_CONTROL_MODE == "braking" and tracking_active and est_x > 0.5:
                theta = math.atan2(est_y, est_x)
                _vel = estimator.get_velocity()
                omega_los = (est_x * _vel[1] - est_y * _vel[0]) / max(1e-6, est_x * est_x + est_y * est_y)
                alpha = math.radians(YAW_BRAKE_ACCEL_DEG_S2)
                omega_max = math.radians(YAW_BRAKE_OMEGA_MAX_DEG)
                tau = YAW_BRAKE_DELAY_S
                omega_mag = alpha * (-tau + math.sqrt(tau * tau + 2 * abs(theta) / alpha))
                omega_fb = math.copysign(min(omega_mag, YAW_BRAKE_K_MAX * abs(theta)), theta)
                omega = (omega_los if YAW_BRAKE_LOS_FF else 0.0) + float(np.clip(omega_fb, -omega_max, omega_max))
                _yaw_lim = TRACK_COAST_YAW_MAX_DEG if coasting else YAW_BRAKE_OMEGA_MAX_DEG
                yaw_rate_deg = float(np.clip(math.degrees(omega), -_yaw_lim, _yaw_lim))
            elif YAW_CONTROL_MODE != "braking" and no_detection_counter == 0 and abs(est_y) > YAW_DEADZONE_M:
                yaw_kp_eff = YAW_RATE_KP * range_f
                yaw_max_eff = YAW_RATE_MAX_DEG * range_f
                yaw_rate_deg = np.clip(est_y * yaw_kp_eff, -yaw_max_eff, yaw_max_eff)

            # Komutları yumuşat — X slew sabit (senkron korunur); Z slew mesafeye
            # gore: uzakta yavas hizlanma (ani dikey tepki yok), yakinda cevik.
            z_slew_eff = VEL_SLEW_RATE_Z * (range_f if RANGE_SCALE_LIMITS else 1.0)
            _cmd_vx_raw = cmd_vx
            cmd_vx = slew_limit(cmd_vx, prev_cmd_vx, VEL_SLEW_RATE, CONTROL_DT)
            cmd_vy = slew_limit(cmd_vy, prev_cmd_vy, VEL_SLEW_RATE, CONTROL_DT)
            cmd_vz = slew_limit(cmd_vz, prev_cmd_vz, z_slew_eff, CONTROL_DT)
            yaw_rate_deg = slew_limit(yaw_rate_deg, prev_yaw_rate, YAW_SLEW_RATE, CONTROL_DT)
            try:
                _Rl = locals().get("_R_ctrl")
                _Rl = estimator.R_now if _Rl is None and hasattr(estimator, "R_now") else _Rl
                if _Rl is not None and isinstance(estimator, FusionWorldEstimator):
                    _vtf = float((_Rl.T @ estimator.x[3:6, 0])[0]); _vff = float((_Rl.T @ estimator.v_f_now)[0])
                else:
                    _vtf = _vff = float("nan")
                control_log_rows.append({"t": time.time(), "est_x": float(est_x), "est_y": float(est_y), "est_z": float(est_z),
                                         "gap_des": float(locals().get("gap_des", SAFE_DISTANCE)), "vt_fwd_ekf": _vtf,
                                         "vf_fwd": _vff, "cmd_vx_raw": float(_cmd_vx_raw), "cmd_vx": float(cmd_vx),
                                         "cmd_vy": float(cmd_vy), "cmd_vz": float(cmd_vz), "yaw_rate_deg": float(yaw_rate_deg),
                                         "coasting": int(bool(coasting)), "no_det": int(no_detection_counter)})
            except Exception:
                pass

            with airsim_lock:
                client.moveByVelocityBodyFrameAsync(
                    float(cmd_vx), float(cmd_vy), float(cmd_vz),
                    VELOCITY_COMMAND_DURATION,
                    drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                    yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=float(yaw_rate_deg)),
                    vehicle_name=follower_name
                )
            prev_cmd_vx, prev_cmd_vy, prev_cmd_vz, prev_yaw_rate = cmd_vx, cmd_vy, cmd_vz, yaw_rate_deg
            
            if no_detection_counter == 0 and int(time.time()*5) % 20 == 0:
                _mode_lbl = "AGGR" if range_f > 0.8 else ("SOFT" if range_f < 0.45 else "MID")
                _v_dbg = estimator.get_velocity()
                print(f"[Control] Dist:{est_x:.2f}m | Y-Err:{est_y:.2f}m | "
                      f"YawRate:{yaw_rate_deg:.1f} | range_f:{range_f:.2f}({_mode_lbl}) | "
                      f"v=({_v_dbg[0]:+.2f},{_v_dbg[1]:+.2f},{_v_dbg[2]:+.2f})")
                
            time.sleep(CONTROL_DT)

    except Exception as e:
        print(f"Hata: {e}")
        import traceback
        traceback.print_exc()
    finally:
        with airsim_lock:
             client.moveByVelocityBodyFrameAsync(0,0,0,1, vehicle_name=follower_name)
        print("[Follower] Takip algoritması sonlanıyor.")

# ==================== PARALEL KALKIŞ VE HİZALAMA ====================
def set_and_takeoff_drones_parallel(client):
    """
    Dronları hizalar ve paralel olarak kaldırır.
    drone2 (hedef) orijine yerleştirilir.
    drone1 (takipçi) hedefin arkasına yerleştirilir.
    """
    print("[System] Dronlar hizalanıyor ve paralel kalkış için hazırlanıyor...")

    # 1. Dronları Konumlandır
    # Hedef drone (drone2) orijinde, ileriye dönük
    pose_target = airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(0, 0, 0))
    with airsim_lock:
        client.simSetVehiclePose(pose_target, True, "drone2")

    # Takipçi drone (drone1) hedefin arkasında (X ekseninde negatif)
    # Güvenli mesafeden biraz daha geriye koyarak manevra alanı bırakalım.
    initial_distance = -(SAFE_DISTANCE + 2)
    pose_follower = airsim.Pose(airsim.Vector3r(initial_distance, 0, 0), airsim.to_quaternion(0, 0, 0))
    with airsim_lock:
        client.simSetVehiclePose(pose_follower, True, "drone1")
    
    print(f"[System] drone2 (Hedef) (0,0,0) konumuna, drone1 (Takipçi) ({initial_distance},0,0) konumuna ayarlandı.")
    time.sleep(1) # Pozisyonların oturması için kısa bir bekleme

    # 2. API Kontrolünü Etkinleştir ve Motorları Çalıştır
    vehicles = ["drone1", "drone2"]
    for v in vehicles:
        with airsim_lock:
            client.enableApiControl(True, v)
        with airsim_lock:
            client.armDisarm(True, v)
    print("[System] Tüm drone'lar için API kontrolü aktif ve motorlar çalıştırıldı.")

    # 3. Paralel Kalkış
    print("[System] Paralel kalkış başlatılıyor...")
    takeoff_futures = [client.takeoffAsync(vehicle_name=v) for v in vehicles]
    for future in takeoff_futures:
        future.join()
    print("[System] Tüm drone'lar kalkışı tamamladı.")

    # 4. Paralel Olarak Hedef Yüksekliğe Ulaşma
    print("[System] Hedef yüksekliklere çıkılıyor...")
    altitudes = {"drone1": FOLLOWER_ALTITUDE, "drone2": TARGET_ALTITUDE}
    movetoz_futures = [client.moveToZAsync(altitudes[v], 3.0, vehicle_name=v) for v in vehicles]
    for future in movetoz_futures:
        future.join()
    
    print("\n[System] Tüm drone'lar hedef yükseklikte ve göreve hazır.")


# ==================== FRAME-BY-FRAME HAM VERİ (CSV) ====================
def save_control_log_csv(path):
    """Kontrol komut zinciri kaydi (degerlendirme; bkz. CONTROL_LOG_FIELDS)."""
    try:
        rows = list(control_log_rows)
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CONTROL_LOG_FIELDS); w.writeheader(); w.writerows(rows)
    except Exception as e:
        print(f"[ControlLog] yazilamadi: {e}")


def save_frame_log_csv(path=FRAME_LOG_PATH):
    """Her ölçüm frame'inin ham kaydını CSV'ye yazar (akademik reproducibility).

    Sütunlar: t, mode, scale, est_x/y/z, est_dist_3d, gt_dist_3d,
    est_range_fwd, gt_range_fwd, sigma_x/y/z (EKF body-frame anizotropik R).
    """
    try:
        with distance_data_lock:
            rows = list(frame_log_rows)
        if not rows:
            print("[FrameLog] Yazılacak satır yok.")
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Arsiv kopyasi YAZILMAZ (kullanici: kosular dosya biriktirmemeli; yalniz son kosu kalir).
        # Parkur kosulari zaten kendi dizinine yazar; FRAME_LOG_ARCHIVE=1 eski davranis.
        paths = [path]
        if os.environ.get("FRAME_LOG_ARCHIVE", "0") == "1":
            base, ext = os.path.splitext(path)
            paths.append(f"{base}_{time.strftime('%Y%m%d_%H%M%S')}{ext}")
        for p in paths:
            with open(p, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=FRAME_LOG_FIELDS)
                writer.writeheader()
                for r in rows:
                    writer.writerow(r)
        print(f"[FrameLog] {len(rows)} satır CSV yazıldı: {path}")
    except Exception as e:
        print(f"[FrameLog] CSV yazma hatası: {e}")


# ==================== RMSE KARŞILAŞTIRMA GRAFİĞİ ====================
def show_rmse_comparison_plot():
    """
    Program sonlandığında tahmin edilen mesafe ile gerçek mesafe arasındaki
    karşılaştırmayı matplotlib ile gösterir ve RMSE hesaplar.
    """
    with distance_data_lock:
        est_data = np.array(estimated_distances)
        gt_data = np.array(ground_truth_distances)
        time_data = np.array(distance_timestamps)
        est_rng = np.array(estimated_ranges)
        gt_rng = np.array(ground_truth_ranges)

    if len(est_data) < 2 or len(gt_data) < 2:
        print("[RMSE Plot] Yeterli veri toplanamadı. Grafik gösterilemiyor.")
        return

    # Zaman damgalarını başlangıçtan itibaren saniyeye çevir
    time_data = time_data - time_data[0]

    # --- (A) 3D-NORM metrigi: ‖[x,y,z]_body‖ vs 3D Oklid GT ---
    errors = est_data - gt_data
    rmse = np.sqrt(np.mean(errors**2))
    mae = np.mean(np.abs(errors))

    # --- (B) RANGE-ONLY metrigi: vision derinligi (body-X) vs GT ileri menzil ---
    rng_rmse = rng_mae = None
    if len(est_rng) >= 2 and len(gt_rng) >= 2:
        n_rng = min(len(est_rng), len(gt_rng))
        rng_err = est_rng[:n_rng] - gt_rng[:n_rng]
        rng_rmse = np.sqrt(np.mean(rng_err**2))
        rng_mae = np.mean(np.abs(rng_err))

    # --- (C) HAM OLCUM metrigi: EKF ONCESI vizyon olcumu vs GT ---
    # (A)/(B) EKF cikisini olctugu icin filtre lag'i da hataya karisir;
    # makaledeki "sensor accuracy" icin ham olcum ayri raporlanir.
    meas_rmse = meas_mae = None
    with distance_data_lock:
        _rows_c = list(frame_log_rows)
    _mp = [(r["meas_range_fwd"], r["gt_range_fwd"]) for r in _rows_c
           if r.get("meas_range_fwd") is not None and r.get("gt_range_fwd") is not None]
    if len(_mp) >= 2:
        _m = np.array([p[0] for p in _mp], dtype=np.float64)
        _g = np.array([p[1] for p in _mp], dtype=np.float64)
        _me = _m - _g
        meas_rmse = float(np.sqrt(np.mean(_me ** 2)))
        meas_mae = float(np.mean(np.abs(_me)))

    print("\n" + "=" * 60)
    print("MESAFE TAHMİNİ PERFORMANS ANALİZİ")
    print("=" * 60)
    print(f"Toplam ölçüm sayısı: {len(est_data)}")
    print("--- (A) 3D KONUM NORMU  ‖[x,y,z]_body‖  vs  3D Öklid GT ---")
    print(f"  RMSE: {rmse:.4f} m | MAE: {mae:.4f} m")
    print(f"  Ortalama tahmin: {np.mean(est_data):.4f} m | gerçek: {np.mean(gt_data):.4f} m")
    print(f"  Std (tahmin): {np.std(est_data):.4f} m | (gerçek): {np.std(gt_data):.4f} m")
    if rng_rmse is not None:
        print("--- (B) RANGE-ONLY  (vision derinliği = body-X)  vs  GT ileri menzil ---")
        print(f"  RMSE: {rng_rmse:.4f} m | MAE: {rng_mae:.4f} m  (n={len(est_rng)})")
        print(f"  Ortalama tahmin: {np.mean(est_rng):.4f} m | gerçek: {np.mean(gt_rng):.4f} m")
    else:
        print("--- (B) RANGE-ONLY: yeterli veri yok ---")
    if meas_rmse is not None:
        print("--- (C) HAM OLCUM (EKF oncesi vizyon)  vs  GT ileri menzil ---")
        print(f"  RMSE: {meas_rmse:.4f} m | MAE: {meas_mae:.4f} m  (n={len(_mp)})")
    else:
        print("--- (C) HAM OLCUM: yeterli veri yok ---")
    print("=" * 60)
    
    # Matplotlib figürü oluştur (3x2 layout)
    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    
    # Adaptif genişlik bilgisi
    width_stats = adaptive_target_width.get_stats()
    width_info = f"W_est: {width_stats['median']:.3f}m" if width_stats['count'] > 0 else f"W_init: {REAL_TARGET_WIDTH:.3f}m"
    
    _rng_txt = (f" | Range-only RMSE: {rng_rmse:.4f} m"
                if rng_rmse is not None else "")
    fig.suptitle(
        f'Drone Mesafe Tahmini Performans Analizi\n'
        f'3D-norm RMSE: {rmse:.4f} m | MAE: {mae:.4f} m{_rng_txt} | {width_info}',
        fontsize=14, fontweight='bold')
    
    # 1. Ana karşılaştırma grafiği (zaman vs mesafe)
    ax1 = axes[0, 0]
    ax1.plot(time_data, gt_data, 'b-', linewidth=2, label='Gerçek Mesafe (Ground Truth)', alpha=0.8)
    ax1.plot(time_data, est_data, 'r--', linewidth=2, label='Tahmin Edilen Mesafe', alpha=0.8)
    ax1.fill_between(time_data, gt_data, est_data, alpha=0.2, color='purple', label='Hata Alanı')
    ax1.set_xlabel('Zaman (saniye)', fontsize=11)
    ax1.set_ylabel('Mesafe (metre)', fontsize=11)
    ax1.set_title('Zaman - Mesafe Karşılaştırması', fontsize=12)
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, time_data[-1]])
    
    # 2. Hata grafiği
    ax2 = axes[0, 1]
    ax2.plot(time_data, errors, 'g-', linewidth=1.5, alpha=0.8)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax2.axhline(y=rmse, color='red', linestyle='--', linewidth=1.5, label=f'+RMSE ({rmse:.2f}m)')
    ax2.axhline(y=-rmse, color='red', linestyle='--', linewidth=1.5, label=f'-RMSE ({-rmse:.2f}m)')
    ax2.fill_between(time_data, errors, 0, where=(errors > 0), alpha=0.3, color='green', label='Pozitif Hata')
    ax2.fill_between(time_data, errors, 0, where=(errors <= 0), alpha=0.3, color='orange', label='Negatif Hata')
    ax2.set_xlabel('Zaman (saniye)', fontsize=11)
    ax2.set_ylabel('Hata (metre)', fontsize=11)
    ax2.set_title('Tahmin Hatası (Estimated - Ground Truth)', fontsize=12)
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, time_data[-1]])
    
    # 3. Scatter plot (korelasyon)
    ax3 = axes[1, 0]
    ax3.scatter(gt_data, est_data, c=time_data, cmap='viridis', alpha=0.6, s=20)
    
    # Mükemmel tahmin çizgisi (y=x)
    min_val = min(gt_data.min(), est_data.min()) * 0.9
    max_val = max(gt_data.max(), est_data.max()) * 1.1
    ax3.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='Mükemmel Tahmin (y=x)')
    
    # Regresyon çizgisi
    if len(gt_data) > 1:
        z = np.polyfit(gt_data, est_data, 1)
        p = np.poly1d(z)
        ax3.plot([min_val, max_val], [p(min_val), p(max_val)], 'r-', linewidth=1.5, 
                 label=f'Regresyon: y={z[0]:.2f}x + {z[1]:.2f}')
    
    cbar = plt.colorbar(ax3.scatter(gt_data, est_data, c=time_data, cmap='viridis', alpha=0.6, s=20), ax=ax3)
    cbar.set_label('Zaman (s)', fontsize=10)
    ax3.set_xlabel('Gerçek Mesafe (metre)', fontsize=11)
    ax3.set_ylabel('Tahmin Edilen Mesafe (metre)', fontsize=11)
    ax3.set_title('Korelasyon Grafiği', fontsize=12)
    ax3.legend(loc='upper left', fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim([min_val, max_val])
    ax3.set_ylim([min_val, max_val])
    ax3.set_aspect('equal')
    
    # 4. Hata histogramı
    ax4 = axes[1, 1]
    n, bins, patches = ax4.hist(errors, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    ax4.axvline(x=0, color='black', linestyle='-', linewidth=2)
    ax4.axvline(x=np.mean(errors), color='red', linestyle='--', linewidth=2, 
                label=f'Ortalama Hata: {np.mean(errors):.2f}m')
    ax4.axvline(x=np.median(errors), color='green', linestyle=':', linewidth=2, 
                label=f'Medyan Hata: {np.median(errors):.2f}m')
    ax4.set_xlabel('Hata (metre)', fontsize=11)
    ax4.set_ylabel('Frekans', fontsize=11)
    ax4.set_title('Hata Dağılımı Histogramı', fontsize=12)
    ax4.legend(loc='upper right', fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Rolling RMSE (kayan pencere RMSE) - ZAMANA GÖRE
    ax5 = axes[2, 0]
    window_size = max(10, len(errors) // 20)  # Dinamik pencere boyutu
    rolling_rmse = []
    rolling_times = []
    
    for i in range(window_size, len(errors)):
        window_errors = errors[i-window_size:i]
        rolling_rmse.append(np.sqrt(np.mean(window_errors**2)))
        rolling_times.append(time_data[i])
    
    if len(rolling_rmse) > 0:
        ax5.plot(rolling_times, rolling_rmse, 'b-', linewidth=2, label=f'Rolling RMSE (pencere={window_size})')
        ax5.axhline(y=rmse, color='red', linestyle='--', linewidth=1.5, label=f'Toplam RMSE: {rmse:.2f}m')
        ax5.fill_between(rolling_times, rolling_rmse, 0, alpha=0.3, color='blue')
    
    ax5.set_xlabel('Zaman (saniye)', fontsize=11)
    ax5.set_ylabel('Rolling RMSE (metre)', fontsize=11)
    ax5.set_title('Zamana Göre RMSE Değişimi', fontsize=12)
    ax5.legend(loc='upper right', fontsize=9)
    ax5.grid(True, alpha=0.3)
    if len(rolling_times) > 0:
        ax5.set_xlim([rolling_times[0], rolling_times[-1]])
    
    # 6. BIAS KALİBRASYON ANALİZİ (mode-ayrımlı, range-only)
    # Bias derinlik eksenindedir; range-only (body-X) metrigi onu izole eder.
    # STEREO W kullanmaz -> stereo bias'i ORTAK f (CAMERA_FOV) hatasidir.
    # MONO bias'i (stereo temizken) saf REAL_TARGET_WIDTH hatasidir.
    ax6 = axes[2, 1]

    with distance_data_lock:
        _rows = list(frame_log_rows)

    def _median_ratio(rows, mode):
        vals = []
        for r in rows:
            if r.get("mode") != mode:
                continue
            e = r.get("est_range_fwd")
            g = r.get("gt_range_fwd")
            if e is not None and g is not None and e > 0.1 and g > 0.1:
                vals.append(g / e)          # GT / tahmin
        return (float(np.median(vals)), len(vals)) if len(vals) >= 5 else (None, len(vals))

    ratio_stereo, n_st = _median_ratio(_rows, "STEREO")
    ratio_mono,   n_mo = _median_ratio(_rows, "MONO")

    W_img = FRAME_WIDTH
    f_cur = compute_focal_length_px(W_img, CAMERA_FOV)

    # ---- Uygulanabilir parametre onerileri ----
    fov_suggest = None
    if ratio_stereo is not None:
        # Z_stereo ∝ f ; est uzaksa f fazla buyuk -> f_new = f_cur * (gt/est)
        f_new = f_cur * ratio_stereo
        fov_suggest = 2.0 * np.degrees(np.arctan((W_img / 2.0) / f_new))

    # Mono icin: f duzeltildikten sonra kalan saf W hatasi.
    # En guvenilir oneri stereo'dan ogrenilen W_est'tir (Z_stereo dogruysa).
    W_est_stereo = adaptive_target_width.get_estimated_width()
    W_suggest_from_mono = (REAL_TARGET_WIDTH * ratio_mono) if ratio_mono is not None else None

    # ---- Plot: range-only GT/Est oranlari ----
    if n_st >= 5 or n_mo >= 5:
        st_rows = [(r["t"], r["gt_range_fwd"] / max(0.1, r["est_range_fwd"]))
                   for r in _rows if r.get("mode") == "STEREO"
                   and r.get("est_range_fwd") and r.get("gt_range_fwd")]
        mo_rows = [(r["t"], r["gt_range_fwd"] / max(0.1, r["est_range_fwd"]))
                   for r in _rows if r.get("mode") == "MONO"
                   and r.get("est_range_fwd") and r.get("gt_range_fwd")]
        t0 = time_data[0] + distance_timestamps[0] if False else 0.0
        if st_rows:
            ts = np.array([x[0] for x in st_rows]) - distance_timestamps[0]
            ax6.plot(ts, [x[1] for x in st_rows], 'b.', ms=4, alpha=0.6,
                     label=f'STEREO GT/Est (n={n_st})')
        if mo_rows:
            tm = np.array([x[0] for x in mo_rows]) - distance_timestamps[0]
            ax6.plot(tm, [x[1] for x in mo_rows], 'r.', ms=4, alpha=0.6,
                     label=f'MONO GT/Est (n={n_mo})')
    ax6.axhline(y=1.0, color='green', linestyle='--', linewidth=2, label='İdeal (1.0)')
    if ratio_stereo is not None:
        ax6.axhline(y=ratio_stereo, color='blue', linestyle='-.', linewidth=1.5,
                    label=f'STEREO medyan: {ratio_stereo:.3f}')
    if ratio_mono is not None:
        ax6.axhline(y=ratio_mono, color='red', linestyle=':', linewidth=1.5,
                    label=f'MONO medyan: {ratio_mono:.3f}')

    ax6.set_xlabel('Zaman (saniye)', fontsize=11)
    ax6.set_ylabel('GT / Tahmin (range-only)', fontsize=11)
    ax6.set_title('Bias Kalibrasyon Analizi (mode-ayrımlı)', fontsize=12)
    ax6.legend(loc='upper right', fontsize=8)
    ax6.grid(True, alpha=0.3)
    ax6.set_xlim([0, time_data[-1]])
    ax6.set_ylim([0.4, 1.6])

    # ---- Konsola NET, uygulanabilir kalibrasyon talimati ----
    print("\n" + "=" * 60)
    print("BIAS KALİBRASYON ÖNERİSİ (range-only, mode-ayrımlı)")
    print("=" * 60)
    if ratio_stereo is not None:
        st_bias_pct = (1.0 / ratio_stereo - 1.0) * 100.0
        print(f"STEREO: medyan GT/Est = {ratio_stereo:.4f}  "
              f"(tahmin ~%{st_bias_pct:+.1f} sapma, n={n_st})")
        if abs(1.0 - ratio_stereo) > 0.03:
            print(f"  -> ORTAK f hatasi. ADIM 1: satir ~71")
            print(f"     CAMERA_FOV = {CAMERA_FOV:.1f}  -->  {fov_suggest:.2f}")
        else:
            print("  -> Stereo bias ihmal edilebilir; f (CAMERA_FOV) DOGRU.")
    else:
        print(f"STEREO: yeterli ornek yok (n={n_st}).")
    if ratio_mono is not None:
        mo_bias_pct = (1.0 / ratio_mono - 1.0) * 100.0
        print(f"MONO  : medyan GT/Est = {ratio_mono:.4f}  "
              f"(tahmin ~%{mo_bias_pct:+.1f} sapma, n={n_mo})")
        print(f"  -> ADIM 2 (f duzeltildikten SONRA): satir ~63")
        print(f"     REAL_TARGET_WIDTH = {REAL_TARGET_WIDTH:.3f}  -->  "
              f"{W_suggest_from_mono:.3f}  (mono-oranindan)")
    else:
        print(f"MONO  : yeterli ornek yok (n={n_mo}).")
    print(f"Stereo-ogrenilen W_est = {W_est_stereo:.4f} m")
    print("  -> Stereo bias ~0 ise REAL_TARGET_WIDTH'i DOGRUDAN bu degere "
          "esitlemek en saglikli kalibrasyondur.")
    print("Prosedur: once CAMERA_FOV (stereo bias=0 olana dek), sonra "
          "REAL_TARGET_WIDTH = W_est. CSV: camera_images/frame_log.csv")
    print("=" * 60)
    
    plt.tight_layout()
    
    # Grafiği kaydet
    save_path = os.path.join("camera_images", "rmse_comparison_plot.png")
    try:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[RMSE Plot] Grafik kaydedildi: {save_path}")
    except Exception as e:
        print(f"[RMSE Plot] Grafik kaydedilemedi: {e}")
    
    # SERBEST UCUS: akademik sonuc paneli (parkur kosularinda paneli parkur_runtime telemetriyle uretir)
    if not globals().get("PARKUR_RUNTIME_ACTIVE"):
        try:
            import sys as _sys
            _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "parkur_sistemi"))
            from sonuc_figuru import build_figure
            with distance_data_lock:
                _rows_p = list(frame_log_rows)
            plt.close("all")
            _panel = build_figure(_rows_p, None, {}, {}, meta={"route": "free flight", "yontem": _yontem_adi(),
                                                              "kontrol": CONTROL_LIMITS, "dedektor": DEDEKTOR})
            _panel.savefig(os.path.join("camera_images", "sonuc_paneli.png"), dpi=300, facecolor="white")
            _panel.savefig(os.path.join("camera_images", "sonuc_paneli.pdf"), facecolor="white")
            print("[Sonuc Paneli] camera_images/sonuc_paneli.png (+ .pdf)")
        except Exception as e:
            print(f"[Sonuc Paneli] olusturulamadi: {e}")

    # Grafiği göster (blocking)
    print("[RMSE Plot] Grafik penceresi açılıyor... Kapatmak için pencereyi kapatın.")
    plt.show()

# ==================== ANA PROGRAM ====================
def main():
    """
    Ana program - İki drone'u başlatır ve takip sistemini çalıştırır
    """
    # ==================== YENİDEN BAŞLATMA İÇİN RESET ====================
    # Global event'leri sıfırla (yeniden başlatma için)
    stop_event.clear()
    mission_complete_event.clear()
    
    # RMSE veri listelerini temizle
    global estimated_distances, ground_truth_distances, distance_timestamps
    global estimated_ranges, ground_truth_ranges, frame_log_rows
    with distance_data_lock:
        estimated_distances.clear()
        ground_truth_distances.clear()
        distance_timestamps.clear()
        estimated_ranges.clear()
        ground_truth_ranges.clear()
        frame_log_rows.clear()
        control_log_rows.clear()
    
    # Adaptif genişlik tahminini sıfırla
    adaptive_target_width.reset()
    
    print("=" * 60)
    print("Profesyonel Drone Takip Sistemi Başlatılıyor...")
    print(calistirma_ozeti())
    print("=" * 60)
    
    client = connect_client()
    print("[System] AirSim bağlantısı kuruldu.\n")

    try:
        # Dronları hizala ve paralel olarak kaldır
        set_and_takeoff_drones_parallel(client)
        
    except Exception as e:
        print(f"[System] Hazırlık sırasında hata: {e}")
        import traceback
        traceback.print_exc()
        cleanup(client)
        return

    # Her iki drone için ayrı thread'ler
    target_thread = Thread(
        target=run_scripted_target_mission, 
        args=(client, "drone2"), 
        daemon=True
    )
    follower_thread = Thread(
        target=follower_drone_behaviour, 
        args=(client, "drone1"), 
        daemon=True
    )
    camera_thread = Thread(
        target=camera_stream_thread,
        args=(client, "drone1"),
        daemon=True
    )

    print("[System] Kontrol döngüleri başlatılıyor...\n")
    
    target_thread.start()
    time.sleep(0.5)
    
    follower_thread.start()
    camera_thread.start()

    print("=" * 60)
    print("Sistem çalışıyor!")
    print(f"Drone2 (Hedef), {MISSION_DURATION_SEC:.0f} sn boyunca {abs(TARGET_ALTITUDE):.0f} m yukseklikte ileri+periyodik 5 m manevralarla ucuyor.")
    print("Drone1 (Takipçi), hedefi stereo görüş ve YOLO ile takip ediyor.")
    print("Çıkmak için Terminal'e tıklayıp CTRL+C'ye basın.")
    print("=" * 60)

    try:
        # Görev tamamlanana kadar veya CTRL+C'ye basılana kadar bekle
        print(f"\n[System] Görev süresi: {MISSION_DURATION_SEC} saniye")
        print("[System] Görev tamamlandığında program otomatik kapanacak...\n")
        
        while not mission_complete_event.is_set() and not stop_event.is_set():
            time.sleep(0.5)
        
        print("\n[System] Görev tamamlandı! Sonuçlar hazırlanıyor...")
    except KeyboardInterrupt:
        print("\n[System] CTRL+C alındı. Sonuçlar hazırlanıyor...")
    finally:
        print("[System] Thread'ler durduruluyor...")
        if not stop_event.is_set():
            stop_event.set()
        
        # Kısa timeout ile thread'lerin bitmesini bekle
        target_thread.join(timeout=1.0)
        follower_thread.join(timeout=1.0)
        camera_thread.join(timeout=1.0)
        
        # Hızlı kapanma (iniş yok)
        quick_shutdown(client)
        
        # Adaptif genişlik öğrenimi sonucu
        width_stats = adaptive_target_width.get_stats()
        print("\n" + "=" * 60)
        print("ADAPTİF GENİŞLİK TAHMİNİ SONUCU")
        print("=" * 60)
        print(f"Toplam stereo ölçüm sayısı: {width_stats['count']}")
        print(f"Kalibre edildi mi?: {'EVET' if width_stats['calibrated'] else 'HAYIR'}")
        if width_stats['count'] > 0:
            print(f"Tahmin edilen hedef genişliği: {width_stats['median']:.4f} m")
            print(f"Ortalama: {width_stats['mean']:.4f} m, Std: {width_stats['std']:.4f} m")
        print(f"Başlangıç değeri: {REAL_TARGET_WIDTH:.4f} m")
        print("=" * 60)

        # Ham frame verisini CSV'ye yaz (akademik reproducibility)
        save_frame_log_csv()

        # RMSE karşılaştırma grafiğini göster (3D-norm + range-only)
        show_rmse_comparison_plot()

# ==================== NESNE TESPİTİ (Stereo eşleşme için yardımcı) ====================
# Sağ kamera YOLO'su çıkarıldı; stereo eşleştirme KLT ile yapılacak.

def _compute_iou(box_a, box_b):
    """Compute IoU between two boxes (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0 else 0.0


def _nms_boxes(boxes, scores, iou_thres):
    """Simple NMS for numpy arrays."""
    if len(boxes) == 0:
        return []
    boxes = boxes.astype(np.float32)
    scores = scores.astype(np.float32)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]
    return keep


def _slice_frame(frame, rows, cols, overlap):
    """Split frame into rows x cols with overlap, return slices with offsets."""
    h, w = frame.shape[:2]
    tile_w = int(np.ceil(w / float(cols)))
    tile_h = int(np.ceil(h / float(rows)))
    overlap_x = int(tile_w * overlap)
    overlap_y = int(tile_h * overlap)
    slices = []
    for r in range(rows):
        for c in range(cols):
            x1 = max(0, c * tile_w - overlap_x)
            y1 = max(0, r * tile_h - overlap_y)
            x2 = min(w, (c + 1) * tile_w + overlap_x)
            y2 = min(h, (r + 1) * tile_h + overlap_y)
            if x2 <= x1 or y2 <= y1:
                continue
            slices.append((x1, y1, x2, y2, frame[y1:y2, x1:x2]))
    return slices


# ==================== NESNE TAKİBİ (YOLO BoT-SORT) ====================
def perform_object_tracking(frame, model, imgsz=YOLO_IMG_SIZE_BASE):
    """
    Slice-based YOLO detection + simple IoU tracking.
    - Targets: 'drone', 'uav', 'airplane'
    - Uses 4 slices instead of full 1080p inference for speed.
    - imgsz: Dinamik YOLO çözünürlüğü (mode'a göre değişebilir)
    
    Returns:
        (frame, locked_target_box, locked_target_obb)
    """
    global TARGET_TRACK_ID, TARGET_TRACK_BOX, TARGET_LAST_SEEN, TARGET_ID_COUNTER, TARGET_BOX_FRESH
    global TARGET_CANDIDATE_BOX, TARGET_CANDIDATE_COUNT

    DRONE_CLASSES = ['drone', 'uav', 'airplane']
    TARGET_BOX_FRESH = False
    locked_target_box = None
    locked_target_obb = None  # Kilitli hedefin OBB'si
    locked_det = None  # Kilitli hedefin tam detection bilgisi

    if frame is None:
        return frame, None, None

    detections = []
    class_names = None

    small_frame = frame.shape[1] <= YOLO_FULLFRAME_MAX_WIDTH
    if USE_SLICE_INFERENCE and not small_frame:
        slices = _slice_frame(frame, SLICE_ROWS, SLICE_COLS, SLICE_OVERLAP)
        slice_imgs = [s[4] for s in slices]
        if len(slice_imgs) > 0:
            results = model.predict(
                source=slice_imgs,
                imgsz=imgsz,  # Dinamik çözünürlük
                conf=YOLO_CONF_THRES,
                iou=YOLO_IOU_THRES,
                verbose=False,
            )
            for res, s in zip(results, slices):
                x_off, y_off = s[0], s[1]
                boxes = None
                confs = None
                cls_ids = None
                obb_pts = None
                if res.boxes is not None:
                    boxes = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                elif hasattr(res, 'obb') and res.obb is not None:
                    pts_obb = res.obb.xyxyxyxy.cpu().numpy()
                    if len(pts_obb) > 0:
                        x = pts_obb[:,:,0]; y = pts_obb[:,:,1]
                        boxes = np.stack([x.min(1), y.min(1), x.max(1), y.max(1)], axis=1)
                        confs = res.obb.conf.cpu().numpy()
                        cls_ids = res.obb.cls.cpu().numpy().astype(int)
                        obb_pts = pts_obb # Save OBB points for later use
                    else:
                        obb_pts = None
                else:
                    obb_pts = None

                if boxes is None:
                    continue

                class_names = res.names
                for i in range(len(boxes)):
                    box = boxes[i]
                    det_dict = {
                        'box': np.array([
                            int(box[0] + x_off),
                            int(box[1] + y_off),
                            int(box[2] + x_off),
                            int(box[3] + y_off),
                        ], dtype=int),
                        'conf': float(confs[i]),
                        'cls': int(cls_ids[i]),
                        'obb': None
                    }
                    if obb_pts is not None:
                         # apply offset to OBB points
                         pts = obb_pts[i].copy() # shape (4, 2)
                         pts[:, 0] += x_off
                         pts[:, 1] += y_off
                         det_dict['obb'] = pts.astype(int)
                    
                    detections.append(det_dict)
    else:
        # imgsz=FRAME_WIDTH (1920) DEGIL: tam kareyi 1920'de islemek hedefi aga
        # egitimdekinin ~2 kati buyuklukte gosterir (bkz. YOLO_IMG_SIZE_* notu).
        results = model.predict(
            source=frame,
            imgsz=YOLO_IMG_SIZE_EUROC if small_frame else YOLO_IMG_SIZE_FULLFRAME,
            conf=YOLO_CONF_THRES,
            iou=YOLO_IOU_THRES,
            verbose=False,
        )
        boxes = None
        confs = None
        cls_ids = None
        obb_pts = None
        if results:
            res = results[0]
            if res.boxes is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            elif hasattr(res, 'obb') and res.obb is not None:
                pts_obb = res.obb.xyxyxyxy.cpu().numpy()
                if len(pts_obb) > 0:
                    x = pts_obb[:,:,0]; y = pts_obb[:,:,1]
                    boxes = np.stack([x.min(1), y.min(1), x.max(1), y.max(1)], axis=1)
                    confs = res.obb.conf.cpu().numpy()
                    cls_ids = res.obb.cls.cpu().numpy().astype(int)
                    obb_pts = pts_obb
                else:
                    obb_pts = None
            else:
                obb_pts = None
            
            if boxes is not None:
                class_names = res.names
                for i in range(len(boxes)):
                    box = boxes[i]
                    det_dict = {
                        'box': box.astype(int),
                        'conf': float(confs[i]),
                        'cls': int(cls_ids[i]),
                        'obb': None
                    }
                    if obb_pts is not None:
                        det_dict['obb'] = obb_pts[i].astype(int)
                    detections.append(det_dict)

    if class_names is None:
        class_names = getattr(model, 'names', {})

    if len(detections) > 0:
        all_boxes = np.array([d['box'] for d in detections], dtype=np.int32)
        all_scores = np.array([d['conf'] for d in detections], dtype=np.float32)
        keep = _nms_boxes(all_boxes, all_scores, NMS_IOU_THRES)
        detections = [detections[i] for i in keep]

    drone_dets = []
    for det in detections:
        cls_id = det['cls']
        if isinstance(class_names, dict):
            cls_name = class_names.get(cls_id, str(cls_id))
        else:
            cls_name = class_names[cls_id]
        if cls_name in DRONE_CLASSES:
            drone_dets.append(det)

    def _center(box):
        return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)

    def _jump_ratio(prev_box, new_box):
        pcx, pcy = _center(prev_box)
        ncx, ncy = _center(new_box)
        dist = np.hypot(ncx - pcx, ncy - pcy)
        pw = max(1.0, prev_box[2] - prev_box[0])
        ph = max(1.0, prev_box[3] - prev_box[1])
        return dist / max(pw, ph)

    tracking_dets = drone_dets
    if TARGET_TRACK_BOX is not None:
        h, w = frame.shape[:2]
        tx1, ty1, tx2, ty2 = TARGET_TRACK_BOX
        tcx, tcy = _center(TARGET_TRACK_BOX)
        tw = max(1.0, tx2 - tx1)
        th = max(1.0, ty2 - ty1)
        roi_w = tw * ROI_SCALE
        roi_h = th * ROI_SCALE
        roi_x1 = int(max(0, tcx - roi_w * 0.5))
        roi_y1 = int(max(0, tcy - roi_h * 0.5))
        roi_x2 = int(min(w, tcx + roi_w * 0.5))
        roi_y2 = int(min(h, tcy + roi_h * 0.5))
        tracking_dets = []
        for det in drone_dets:
            cx, cy = _center(det['box'])
            if TRACK_ASSOC_MODE == "center":
                # ROI_SCALE=1.0 merkezi +-yarim kutu disindaki tespiti eliyordu; dusuk
                # kare hizinda gercek hedef iliskilendirmeye hic ulasmiyordu.
                if _jump_ratio(TARGET_TRACK_BOX, det['box']) <= TRACK_CENTER_GATE:
                    tracking_dets.append(det)
            elif roi_x1 <= cx <= roi_x2 and roi_y1 <= cy <= roi_y2:
                tracking_dets.append(det)

    now = time.time()
    best_match = None
    best_match_iou = 0.0

    if TARGET_TRACK_BOX is not None and len(tracking_dets) > 0:
        if TRACK_ASSOC_MODE == "center":
            _pw = max(1.0, TARGET_TRACK_BOX[2] - TARGET_TRACK_BOX[0])
            _ph = max(1.0, TARGET_TRACK_BOX[3] - TARGET_TRACK_BOX[1])
            _best_cost = None
            for det in tracking_dets:
                iou = _compute_iou(TARGET_TRACK_BOX, det['box'])
                jump = _jump_ratio(TARGET_TRACK_BOX, det['box'])
                _area = max(1.0, (det['box'][2] - det['box'][0]) * (det['box'][3] - det['box'][1]))
                ratio = _area / (_pw * _ph)
                gated = (iou >= TRACK_IOU_THRESHOLD
                         or (jump <= TRACK_CENTER_GATE
                             and 1.0 / TRACK_AREA_RATIO_MAX <= ratio <= TRACK_AREA_RATIO_MAX))
                if gated and (_best_cost is None or jump < _best_cost):
                    _best_cost, best_match = jump, det
            # Kapidan gecen aday "guclu eslesme" dalina girer (kutu guncellenir, taze)
            best_match_iou = 1.0 if best_match is not None else 0.0
        else:
            for det in tracking_dets:
                iou = _compute_iou(TARGET_TRACK_BOX, det['box'])
                if iou > best_match_iou:
                    best_match_iou = iou
                    best_match = det
        if best_match is not None and _jump_ratio(TARGET_TRACK_BOX, best_match['box']) > MAX_JUMP_RATIO:
            best_match = None
            best_match_iou = 0.0
        if best_match_iou >= TRACK_IOU_THRESHOLD:
            TARGET_TRACK_BOX = best_match['box']
            TARGET_LAST_SEEN = now
            locked_target_box = TARGET_TRACK_BOX
            locked_det = best_match  # Tam detection bilgisini sakla
            TARGET_BOX_FRESH = True
        elif best_match_iou >= TRACK_STABLE_IOU:
            TARGET_LAST_SEEN = now
            if TRACK_MEASURE_ONLY_FRESH:
                # Ayni hedef (sicrama kontrolu gecti) ama kutu cok degisti: guncelle
                TARGET_TRACK_BOX = best_match['box']
                locked_det = best_match
                TARGET_BOX_FRESH = True
        elif now - TARGET_LAST_SEEN > TRACK_TIMEOUT_SEC:
            TARGET_TRACK_ID = None
            TARGET_TRACK_BOX = None

    if TARGET_TRACK_BOX is not None and len(tracking_dets) == 0 and now - TARGET_LAST_SEEN > TRACK_TIMEOUT_SEC:
        TARGET_TRACK_ID = None
        TARGET_TRACK_BOX = None

    if TARGET_TRACK_BOX is None:
        _init_dets = [d for d in tracking_dets if d['conf'] >= TRACK_INIT_CONF]
        if len(_init_dets) > 0:
            best_det = max(_init_dets, key=lambda d: d['conf'])
            if TARGET_CANDIDATE_BOX is not None:
                cand_iou = _compute_iou(TARGET_CANDIDATE_BOX, best_det['box'])
                if cand_iou >= CANDIDATE_IOU_THRESHOLD:
                    TARGET_CANDIDATE_COUNT += 1
                else:
                    TARGET_CANDIDATE_BOX = best_det['box']
                    TARGET_CANDIDATE_COUNT = 1
            else:
                TARGET_CANDIDATE_BOX = best_det['box']
                TARGET_CANDIDATE_COUNT = 1

            if TARGET_CANDIDATE_COUNT >= MIN_CONSEC_FRAMES:
                TARGET_ID_COUNTER += 1
                TARGET_TRACK_ID = TARGET_ID_COUNTER
                TARGET_TRACK_BOX = TARGET_CANDIDATE_BOX
                TARGET_LAST_SEEN = now
                locked_target_box = TARGET_TRACK_BOX
                TARGET_CANDIDATE_BOX = None
                TARGET_CANDIDATE_COUNT = 0
                TARGET_BOX_FRESH = True
                print(f"[Tracking] YENI HEDEF KILITLENDI: ID {TARGET_TRACK_ID} (Guven: {best_det['conf']:.2f})")
                locked_det = best_det  # Yeni kilitli hedefin detection bilgisi
        else:
            TARGET_CANDIDATE_BOX = None
            TARGET_CANDIDATE_COUNT = 0

    if TARGET_TRACK_BOX is not None:
        locked_target_box = TARGET_TRACK_BOX
        # Eğer locked_det hala None ise (eski target kullanılıyorsa), drone_dets'ten bul
        if locked_det is None:
            for det in drone_dets:
                if _compute_iou(det['box'], TARGET_TRACK_BOX) >= 0.7:
                    locked_det = det
                    break
    
    # Kilitli hedefin OBB'sini ayarla
    if locked_det is not None:
        locked_target_obb = locked_det.get('obb')

    for det in drone_dets:
        box = det['box']
        obb = det.get('obb')
        is_locked = locked_target_box is not None and _compute_iou(box, locked_target_box) >= 0.7
        
        if is_locked:
            color = HUD_RED
            if obb is not None:
                cv2.polylines(frame, [obb.reshape(-1, 1, 2)], isClosed=True, color=color, thickness=2)
            else:
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
            hud_tag(frame, f"ID {TARGET_TRACK_ID}  LOCKED  {det['conf']:.2f}", box[0], box[1], HUD_RED)
        else:
            color = HUD_CYAN
            if obb is not None:
                 cv2.polylines(frame, [obb.reshape(-1, 1, 2)], isClosed=True, color=color, thickness=1)
            else:
                 cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 1)
            hud_tag(frame, f"drone {det['conf']:.2f}", box[0], box[1], HUD_CYAN)

    if locked_target_box is None and TARGET_TRACK_ID is not None:
        hud_panel(frame, [(f"searching for target ID {TARGET_TRACK_ID}", HUD_TEXT)], anchor="tr",
                  accent=HUD_RED, title="TARGET LOST")

    return frame, locked_target_box, locked_target_obb

# ==================== KAMERA GÖRÜNTÜSÜ (YENİ - OPTİMİZE EDİLMİŞ) ====================
def camera_frame_done():
    """Isleme dongusunun her karesinin sonunda cagrilir (profil kancasi)."""


def camera_stream_thread(client, vehicle_name="drone1"):
    """
    Stereo kamera görüntülerini paralel ve sıkıştırmasız alır (HIZLI), 
    LightGlue belirli aralıklarla çalışır.
    """
    print("[Camera] Kamera akışı ve özel nesne tespiti başlatılıyor (Optimize)")

    save_dir = "camera_images"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # YOLO modelini yükle
    model = None
    if ULTRALYTICS_AVAILABLE:
        try:
            # Sirayla denenir; ilk bulunan kullanilir. Basa yeni model eklemek
            # yeterli. Hepsi OBB task'i, tespit hatti degismeden calisir.
            model_path = None
            for cand in DETECTOR_CANDIDATES:
                p = os.path.join("drone_detection", cand, "weights", "best.pt")
                if os.path.exists(p):
                    model_path = p
                    break
            if model_path is not None:
                if "rtdetr" in model_path:
                    from ultralytics import RTDETR   # RT-DETR ayri sinifla yuklenir
                    model = RTDETR(model_path)
                else:
                    model = YOLO(model_path)
                print(f"[Object Detection] YOLO modeli yüklendi: {model_path}")
                print(f"[Object Detection] task={model.task}, siniflar={model.names}")
            else:
                print("[Object Detection] HATA: Hicbir model bulunamadi. Denenenler:")
                for cand in DETECTOR_CANDIDATES:
                    print(f"   - drone_detection/{cand}/weights/best.pt")
        except Exception as e:
            print(f"[Object Detection] HATA: Özel YOLO modeli yüklenemedi: {e}")
    else:
        print("[Object Detection] HATA: 'ultralytics' kütüphanesi kurulu olmadığından model yüklenemiyor.")
    if model is None:
        raise RuntimeError(f"Dedektor yuklenemedi: drone_detection/{DEDEKTOR}/weights/best.pt "
                           f"(secenekler: {', '.join(DEDEKTORLER)})")

    # LightGlue/SuperGlue Modelini Yükle
    matching_model = None
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[Glue] Running inference on device "{device}"')
    
    config = {
        'superpoint': {
            'nms_radius': 4,
            'keypoint_threshold': 0.005,
            'max_keypoints': 1024
        },
        'superglue': {
            'weights': 'outdoor',
            'sinkhorn_iterations': 20,
            'match_threshold': 0.2,
        }
    }
    try:
        matching_model = Matching(config).eval().to(device)
        print("[Glue] LightGlue/SuperGlue modeli yüklendi.")
    except Exception as e:
        print(f"[Glue] HATA: Model yüklenemedi: {e}")

    # FPS hesaplamak için
    fps_window_start = time.time()
    fps_counter = 0
    fps_value = 0.0
    # PRE-EKF SMOOTHING KALDIRILDI: ham olcum dogrudan EKF'e gider.
    # z_hint_ema yalnizca STEREO/MONO mode-switch histerezisi icin hafif
    # bir karar sinyali; EKF durum kestirimine GIRMEZ.
    z_hint_ema = None
    glue_frame_counter = 0
    
    # ==================== MODE STATE MACHINE ====================
    mode_state = "STEREO"  # Başlangıç: STEREO (genişlik öğrenimi için)
    stereo_fail_count = 0  # Üst üste stereo fail sayısı
    
    # ATOMIK STEREO CAPTURE (madde 3)
    # Tek client + tek simGetImages cagrisi: sol ve sag goruntu AYNI AirSim
    # tick'inde alinir. Iki ayri client/thread ile cekildiginde drone
    # hareket halindeyken sol/sag farkli anlara denk gelip disparity'ye
    # senkron hatasi (8 m/s'de 30 ms ~ 5+ px) katiyordu — stereo'nun
    # epipolar varsayimi ihlal oluyordu.
    camera_client = airsim.MultirotorClient()
    camera_client.confirmConnection()
    print("[Camera] Atomik stereo capture: tek AirSim baglantisi kuruldu.")

    # Uncompressed (compress=False) -> PNG decode yok.
    # ImageRequest(camera_name, image_type, pixels_as_float=False, compress=False)
    stereo_request = [
        airsim.ImageRequest("left_cam", airsim.ImageType.Scene, False, False),
        airsim.ImageRequest("right_cam", airsim.ImageType.Scene, False, False),
    ]
    mono_request = [
        airsim.ImageRequest("left_cam", airsim.ImageType.Scene, False, False),
    ]
    # Yedek (fallback) kamera ID'leri
    stereo_fallback = [
        airsim.ImageRequest("0", airsim.ImageType.Scene, False, False),
        airsim.ImageRequest("1", airsim.ImageType.Scene, False, False),
    ]
    mono_fallback = [
        airsim.ImageRequest("0", airsim.ImageType.Scene, False, False),
    ]

    def decode_response(response):
        """AirSim ImageResponse -> cv2 BGR (HIZLI)."""
        if response is None or response.width == 0 or response.height == 0:
            return None
        img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
        pixel_count = response.width * response.height
        if pixel_count == 0:
            return None
        channels = img1d.size // pixel_count
        if channels not in (3, 4):
            return None
        img = img1d.reshape(response.height, response.width, channels)
        if channels == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    def fetch_images(want_stereo, rpc_client=None, meta=None):
        """Atomik istek: tek simGetImages cagrisi ile (sol[, sag]) doner.

        want_stereo=False iken sadece sol cekilir (mono / glue-skip frame'de
        FPS icin sag kamera atlanir). Donus: (img_left, img_right|None).
        """
        rpc_client = rpc_client or camera_client
        primary = stereo_request if want_stereo else mono_request
        fb = stereo_fallback if want_stereo else mono_fallback
        try:
            responses = rpc_client.simGetImages(primary, vehicle_name=vehicle_name)
        except Exception:
            try:
                responses = rpc_client.simGetImages(fb, vehicle_name=vehicle_name)
            except Exception:
                return None, None
        if not responses:
            return None, None
        if meta is not None:
            meta["t_ns"] = int(responses[0].time_stamp)
        img_l = decode_response(responses[0])
        img_r = decode_response(responses[1]) if (want_stereo and len(responses) > 1) else None
        return img_l, img_r

    # ==================== PARALEL CAPTURE (PIPELINED_CAPTURE) ====================
    # Capture thread kendi RPC baglantisiyla surekli (sol[, sag]) + ayni anda GT
    # ceker; isleme dongusu her seferinde en taze kareyi alir, eskiler atlanir.
    # Hangi kameralarin cekilecegi isleme dongusunun mod kararindan gelir.
    capture_cond = Condition()
    capture_state = {"frame": None, "seq": 0, "started": 0.0,
                     "want_stereo": mode_state == "STEREO"}
    capture_last_seq = [0]
    stereo_duty = {"last_burst": -1e9, "left": 0, "ref_aspect": None, "last_aspect": None}
    mono_reject_streak = 0
    asl = {"recorder": None, "lock": Lock()}

    def asl_recorder_for(img):
        """Ilk karede (boyut belli olunca) ASL kaydediciyi kurar."""
        with asl["lock"]:
            if asl["recorder"] is None:
                from asl_recorder import AslRecorder
                h_img, w_img = img.shape[:2]
                left = (CAM_OFFSET_X_BODY, CAM_OFFSET_Y_BODY, 0.0)
                right = (CAM_OFFSET_X_BODY, CAM_OFFSET_Y_BODY + STEREO_BASELINE_M, 0.0)
                asl["recorder"] = AslRecorder(ASL_RECORD_DIR, w_img, h_img, CAMERA_FOV,
                                              {"cam0": left, "cam1": right},
                                              grayscale=ASL_GRAYSCALE)
                print(f"[ASL] Kayit: {asl['recorder'].mav0} ({w_img}x{h_img}, FOV {CAMERA_FOV:.3f})")
            return asl["recorder"]

    def capture_worker():
        cap_client = airsim.MultirotorClient()
        cap_client.confirmConnection()
        try:
            while not stop_event.is_set():
                with capture_cond:
                    want = capture_state["want_stereo"]
                recording = ASL_RECORD_DIR is not None
                started = time.perf_counter()
                meta = {}
                img_l, img_r = fetch_images(want or recording, cap_client, meta)
                capture_t = time.time()
                if img_l is not None:
                    tracking_stats["cap_n"] = tracking_stats.get("cap_n", 0) + 1
                    tracking_stats["cap_fetch_s"] = tracking_stats.get("cap_fetch_s", 0.0) + (time.perf_counter() - started)
                    if want or recording:
                        tracking_stats["cap_right_n"] = tracking_stats.get("cap_right_n", 0) + 1
                gt_pair = (None, None, None)
                cap_ego = None
                if img_l is not None:
                    if FUSION_DELAY_COMP or FUSION_FRAME == "world":
                        cap_ego = ego_state_at_image_time(cap_client, meta.get("t_ns"), vehicle_name)
                    if GT_AT_IMAGE_TIME:
                        _g = ground_truth_at_image_time(cap_client, meta.get("t_ns"), vehicle_name, "drone2")
                        gt_pair = _g[:3]
                        if _g[4] is not None:
                            tracking_stats["gt_dt_sum_s"] = tracking_stats.get("gt_dt_sum_s", 0.0) + _g[4]
                            tracking_stats["gt_dt_n"] = tracking_stats.get("gt_dt_n", 0) + 1
                    else:
                        gt_pair = get_ground_truth_metrics(cap_client, vehicle_name, "drone2", return_body=True)
                if recording and img_l is not None and img_r is not None:
                    from asl_recorder import airsim_gt
                    with airsim_lock:
                        gt_f = airsim_gt(cap_client, vehicle_name)
                        gt_t = airsim_gt(cap_client, "drone2")
                    asl_recorder_for(img_l).record(meta.get("t_ns", gt_f[0]), img_l, img_r, gt_f, gt_t)
                    if not want:
                        img_r = None  # MONO modda algoritma sag kareyi gormez (eski davranis)
                with capture_cond:
                    if started > capture_state["started"]:
                        capture_state["frame"] = (img_l, img_r, gt_pair[0], gt_pair[1], gt_pair[2], capture_t, cap_ego)
                        capture_state["started"] = started
                        capture_state["seq"] += 1
                        capture_cond.notify_all()
                if img_l is None:
                    time.sleep(0.05)
        except Exception as e:
            print(f"[Camera] Capture thread hatasi: {e}")
            stop_event.set()
        finally:
            with capture_cond:
                capture_cond.notify_all()

    def take_latest_capture():
        """Yeni kare gelene kadar bekler; durdurulursa None doner."""
        with capture_cond:
            while capture_state["seq"] == capture_last_seq[0] and not stop_event.is_set():
                capture_cond.wait(0.1)
            if capture_state["seq"] == capture_last_seq[0]:
                return None
            capture_last_seq[0] = capture_state["seq"]
            return capture_state["frame"]

    if PIPELINED_CAPTURE:
        for i in range(max(1, CAPTURE_THREADS)):
            Thread(target=capture_worker, name=f"camera_capture_{i}", daemon=True).start()
        print(f"[Camera] Paralel capture: {max(1, CAPTURE_THREADS)} thread baslatildi.")

    # ==================== EKRAN THREAD'I (DISPLAY_IN_THREAD) ====================
    window_name = "Stereo Camera with Object Detection (drone1)"
    display_cond = Condition()
    display_state = {"image": None, "seq": 0}

    def display_worker():
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        shown = 0
        try:
            while not stop_event.is_set():
                with display_cond:
                    if display_state["seq"] == shown:
                        display_cond.wait(0.03)
                    image, seq = display_state["image"], display_state["seq"]
                if image is not None and seq != shown:
                    cv2.imshow(window_name, image)
                    shown = seq
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop_event.set()
                elif shown and cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    stop_event.set()
        except Exception as e:
            print(f"[Camera] Ekran thread'i hatasi: {e}")
            stop_event.set()
        finally:
            cv2.destroyAllWindows()

    display_thread = None
    if DISPLAY_IN_THREAD:
        display_thread = Thread(target=display_worker, name="camera_display", daemon=True)
        display_thread.start()

    try:
        if not DISPLAY_IN_THREAD:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        while not stop_event.is_set():
            loop_start = time.time()
            if tracking_stats.get("_cam_prev_t") is not None:
                tracking_stats["cam_loop_s"] = tracking_stats.get("cam_loop_s", 0.0) + (loop_start - tracking_stats["_cam_prev_t"])
                tracking_stats["cam_loop_n"] = tracking_stats.get("cam_loop_n", 0) + 1
            tracking_stats["_cam_prev_t"] = loop_start
            glue_frame_counter += 1
            fps_counter += 1
            now = time.time()
            if now - fps_window_start >= 1.0:
                fps_value = fps_counter / (now - fps_window_start)
                fps_window_start = now
                fps_counter = 0

            # 1. ATOMIK STEREO CAPTURE — sol+sag tek istekte (senkron).
            # Sag kamera sadece STEREO modda ve LightGlue frame'inde cekilir
            # (mono/skip frame'de FPS icin atlanir).
            if MONO_REQUIRES_STEREO_W and not adaptive_target_width.is_reliable():
                mode_state = "STEREO"  # W ogrenilene kadar stereo denemeye devam
            want_stereo = (
                mode_state == "STEREO"
                and glue_frame_counter % GLUE_INTERVAL_FRAMES == 0
            )
            if (FUSION_SENSORS == "mono_init" and adaptive_target_width.is_reliable()
                    and adaptive_target_width.get_stats()["count"] >= STEREO_DUTY_MIN_W_SAMPLES):
                if want_stereo and not tracking_stats.get("mono_init_done_t"):
                    tracking_stats["mono_init_done_t"] = time.time()
                    print(f"[Yontem] mono_init: ilklendirici stereo tamam "
                          f"(W={adaptive_target_width.get_estimated_width():.3f} m, "
                          f"{adaptive_target_width.get_stats()['count']} ornek) -> yalniz mono")
                want_stereo = False   # ilklendirme sonrasi sag kamera / stereo hic yok
            elif (want_stereo and STEREO_DUTY_CYCLE and adaptive_target_width.is_reliable()
                    and adaptive_target_width.get_stats()["count"] >= STEREO_DUTY_MIN_W_SAMPLES):
                _now_d = time.time()
                _trig = (stereo_duty["ref_aspect"] is not None and stereo_duty["last_aspect"] is not None
                         and _now_d - stereo_duty["last_burst"] >= STEREO_ASPECT_MIN_GAP_S
                         and abs(stereo_duty["last_aspect"] / stereo_duty["ref_aspect"] - 1.0) > STEREO_ASPECT_TRIGGER)
                if stereo_duty["left"] == 0 and (_now_d - stereo_duty["last_burst"] >= STEREO_REFRESH_S or _trig):
                    stereo_duty["left"] = STEREO_BURST_FRAMES
                    stereo_duty["last_burst"] = _now_d
                    stereo_duty["ref_aspect"] = stereo_duty["last_aspect"]
                    tracking_stats["stereo_bursts"] = tracking_stats.get("stereo_bursts", 0) + 1
                    if _trig:
                        tracking_stats["stereo_aspect_triggers"] = tracking_stats.get("stereo_aspect_triggers", 0) + 1
                if stereo_duty["left"] > 0:
                    stereo_duty["left"] -= 1
                else:
                    want_stereo = False  # bu kare mono; sag kamera/SuperGlue atlanir
            if PIPELINED_CAPTURE:
                with capture_cond:
                    capture_state["want_stereo"] = want_stereo
                captured = take_latest_capture()
                if captured is None:
                    continue
                img_left, img_right, gt_dist_3d_cap, gt_range_fwd_cap, gt_body_cap, capture_time, capture_ego = captured
            else:
                img_left, img_right = fetch_images(want_stereo)
                gt_body_cap, capture_time, capture_ego = None, time.time(), None

                # Deşifre edilmiş (decoded) veya None döner

                # GT'yi GORUNTUYLE AYNI ANDA ornekle (zaman-senkron degerlendirme).
                # Ayni thread'in kendi client'i kullanilir; maliyet ~1-2 ms.
                gt_dist_3d_cap, gt_range_fwd_cap = (None, None)
                if img_left is not None:
                    gt_dist_3d_cap, gt_range_fwd_cap = get_ground_truth_metrics(
                        camera_client, vehicle_name, "drone2")

            if img_left is not None:
                # np.frombuffer readonly dondurur, cizim icin copy() sart
                processed_left = img_left.copy()
                processed_right = img_right.copy() if img_right is not None else None
                
                left_box = None
                right_box = None
                est_depth_m = None
                smoothed_coords = None
                s = None

                match_pts_left = None
                match_pts_right = None
                disp_med_value = None
                coords_is_stereo = False
                stereo_disp_sigma = None

                if model is not None:
                    # ==================== ÖLÇEK VE MESAFE HİNT HESAPLA ====================
                    # Mode-switch karari icin hafif filtreli mesafe ipucu
                    z_hint = None
                    if z_hint_ema is not None and np.isfinite(z_hint_ema):
                        z_hint = float(z_hint_ema)
                    
                    _mode_z_scale = (compute_focal_length_px(processed_left.shape[1], CAMERA_FOV)
                                     * STEREO_BASELINE_M
                                     / (MODE_Z_REF_FOCAL_PX * MODE_Z_REF_BASELINE_M))
                    far_z_th = FAR_Z_TH * _mode_z_scale
                    near_z_th = NEAR_Z_TH * _mode_z_scale
                    tiny_th, stereo_scale_th = TINY_SCALE_TH, STEREO_SCALE_TH
                    if STEREO_MATCHER == "zncc":
                        far_z_th, near_z_th = ZNCC_FAR_Z_M, ZNCC_NEAR_Z_M
                        if ZNCC_TINY_SCALE_TH is not None:
                            tiny_th, stereo_scale_th = ZNCC_TINY_SCALE_TH, ZNCC_STEREO_SCALE_TH
                    # ==================== DİNAMİK YOLO ÇÖZÜNÜRLÜĞÜ BELİRLE ====================
                    # Tiny modda yüksek çözünürlük kullan
                    current_imgsz = YOLO_IMG_SIZE_BASE
                    if mode_state == "MONO":
                        # Mono modda ve z_hint uzaksa veya önceki ölçek küçükse yüksek çözünürlük
                        with detection_lock:
                            prev_scale = latest_detection.get("scale_s")
                        if prev_scale is not None and prev_scale < TINY_SCALE_TH:
                            current_imgsz = YOLO_IMG_SIZE_HIGH
                        elif z_hint is not None and z_hint > far_z_th:
                            current_imgsz = YOLO_IMG_SIZE_HIGH
                    
                    # ==================== YOLO TAKİP ====================
                    processed_left, left_box, left_obb = perform_object_tracking(processed_left, model, imgsz=current_imgsz)
                    if TRACK_MEASURE_ONLY_FRESH and not TARGET_BOX_FRESH:
                        left_box, left_obb = None, None  # tutulan (bayat) kutu olcum degildir
                    if left_box is not None:
                        _bw, _bh = left_box[2] - left_box[0], left_box[3] - left_box[1]
                        if _bh > 0:
                            _a = _bw / float(_bh)
                            _prev = stereo_duty["last_aspect"]
                            stereo_duty["last_aspect"] = _a if _prev is None else _prev + STEREO_ASPECT_EMA_ALPHA * (_a - _prev)
                    
                    # ==================== ÖLÇEK (SCALE) HESAPLA ====================
                    s = None  # Normalize ölçek
                    w_eff = None
                    if left_box is not None:
                        w_eff = effective_width_px(left_box, left_obb)
                        if w_eff is not None:
                            s = w_eff / float(processed_left.shape[1])
                    
                    # ==================== HİSTEREZİSLİ MOD GEÇİŞİ ====================
                    # Karar: Tiny ise mono, büyük + yakın ise stereo
                    if mode_state == "STEREO":
                        # STEREO -> MONO geçiş koşulları
                        if (s is not None and s < tiny_th) or (z_hint is not None and z_hint > far_z_th):
                            mode_state = "MONO"
                            stereo_fail_count = 0
                            if int(time.time() * 2) % 10 == 0:
                                _sc = f"{s:.4f}" if s is not None else "N/A"
                                _zh = f"{z_hint:.1f}" if z_hint is not None else "N/A"
                                print(f"[Mode] STEREO -> MONO (scale={_sc}, z={_zh}m)")
                    else:  # MONO
                        # MONO -> STEREO geçiş koşulları
                        if (s is not None and s >= stereo_scale_th) and (z_hint is None or z_hint <= near_z_th):
                            mode_state = "STEREO"
                            stereo_fail_count = 0
                            if int(time.time() * 2) % 10 == 0:
                                _sc = f"{s:.4f}" if s is not None else "N/A"
                                _zh = f"{z_hint:.1f}" if z_hint is not None else "N/A"
                                print(f"[Mode] MONO -> STEREO (scale={_sc}, z={_zh}m)")
                    
                    if MONO_REQUIRES_STEREO_W and not adaptive_target_width.is_reliable():
                        mode_state = "STEREO"  # mono henuz olcum uretemez
                    # ==================== MOD'A GÖRE STEREO/MONO SEÇİMİ ====================
                    coords = None
                    num_glue_inliers = 0
                    coords_is_stereo = False     # coords gercekten stereo'dan mi geldi
                    stereo_disp_sigma = None     # histogram-peak cluster std (px)

                    if mode_state == "STEREO":
                        # STEREO mod: LightGlue ile eşleştirme dene
                        if processed_right is not None and left_box is not None and matching_model is not None:
                            # Frame Skipping condition
                            if glue_frame_counter % GLUE_INTERVAL_FRAMES == 0:
                                (disp_med, right_box,
                                 match_pts_left, match_pts_right,
                                 num_glue_inliers, _disp_std) = (
                                    zncc_match_right_roi(img_left, img_right, left_box, left_obb=left_obb)
                                    if STEREO_MATCHER == "zncc" else
                                    glue_match_right_roi(
                                        matching_model, device,
                                        # HAM goruntuler: processed_left uzerine perform_object_tracking
                                        # kutu/yazi CIZER; cizgiler ROI'ye dusup sahte SuperPoint
                                        # noktalari uretiyordu (ASL karelerinde: temiz 11/12, cizimli
                                        # 0/12 basari). Cizimler yalniz goruntuleme icindir.
                                        img_left, img_right,
                                        left_box, left_obb=left_obb,
                                    ))

                                if disp_med is not None:
                                    disp_med_value = float(disp_med)
                                    
                                    # Stereo kalite kontrolü
                                    stereo_ok = (num_glue_inliers >= MIN_GLUE_INLIERS) and (disp_med_value >= MIN_DISP_MED_PX)
                                    
                                    if stereo_ok:
                                        stereo_fail_count = 0
                                        focal_length_px = compute_focal_length_px(processed_left.shape[1], CAMERA_FOV)
                                        # Temiz histogram-peak disparity'sini DOGRUDAN kullan
                                        # (right_box int kuantizasyonunu baypas et).
                                        coords = stereo_to_metric_coordinates(
                                            left_box, right_box, processed_left.shape[:2],
                                            focal_length_px, disparity_px=disp_med_value)
                                        if coords is not None:
                                            coords_is_stereo = True
                                            stereo_disp_sigma = _disp_std
                                        if (coords is not None and STEREO_MONO_CONSISTENCY > 0
                                                and adaptive_target_width.is_reliable()):
                                            _mono = pixel_to_metric_coordinates(left_box, processed_left.shape[:2], None)
                                            if (_mono is not None and _mono[2] > 0
                                                    and abs(float(coords[2]) - float(_mono[2])) / float(_mono[2])
                                                    > STEREO_MONO_CONSISTENCY):
                                                tracking_stats["stereo_inconsistent"] = tracking_stats.get("stereo_inconsistent", 0) + 1
                                                _pick_mono = True
                                                if z_hint_ema is not None and np.isfinite(z_hint_ema):
                                                    _pick_mono = (abs(float(_mono[2]) - z_hint_ema)
                                                                  < abs(float(coords[2]) - z_hint_ema))
                                                if _pick_mono:
                                                    stereo_fail_count += 1
                                                    coords, coords_is_stereo, stereo_disp_sigma = _mono, False, None
                                                else:
                                                    # Stereo tutarli, mono kutusu bozuk: stereo kalir ama
                                                    # bozuk kutu genisligi W ogrenimine girmez.
                                                    w_eff = None
                                                    tracking_stats["stereo_kept_over_mono"] = tracking_stats.get("stereo_kept_over_mono", 0) + 1
                                        
                                        # ==================== ADAPTİF GENİŞLİK ÖĞRENİMİ ====================
                                        # Stereo başarılı olduğunda hedef genişliğini öğren
                                        if coords_is_stereo and coords is not None and w_eff is not None and w_eff > 10:
                                            z_stereo = float(coords[2])
                                            if z_stereo > 0.5:  # Geçerli derinlik
                                                adaptive_target_width.add_stereo_measurement(
                                                    box_width_px=w_eff,
                                                    z_stereo=z_stereo,
                                                    focal_length=focal_length_px
                                                )
                                    else:
                                        stereo_fail_count += 1
                                        # Stereo kalitesiz -> mono fallback
                                        coords = pixel_to_metric_coordinates(left_box, processed_left.shape[:2], None)
                                else:
                                    stereo_fail_count += 1
                                    # Stereo başarısızsa mono
                                    coords = pixel_to_metric_coordinates(left_box, processed_left.shape[:2], None)
                                
                                # Üst üste stereo fail -> zorla MONO'ya geç
                                if stereo_fail_count >= STEREO_FAIL_COUNT_TH:
                                    mode_state = "MONO"
                                    print(f"[Mode] STEREO -> MONO (üst üste {STEREO_FAIL_COUNT_TH} stereo fail)")
                                    stereo_fail_count = 0
                            else:
                                # LightGlue atlanan frame: MONO fallback KALDIRILDI.
                                # Stereo/mono bias farki olcum dizisinde periyodik
                                # salinim (jitter) uretiyordu. Olcum gonderilmez;
                                # EKF predict-only devam eder.
                                # (GLUE_INTERVAL_FRAMES=1 iken bu dal islemez.)
                                coords = None
                        else:
                            coords = pixel_to_metric_coordinates(left_box, processed_left.shape[:2], None) if left_box is not None else None
                    else:
                        # MONO mod: Stereo tamamen kapalı, sadece mono
                        right_box = None  # Stereo box yok
                        match_pts_left = None
                        match_pts_right = None
                        disp_med_value = None
                        coords = pixel_to_metric_coordinates(left_box, processed_left.shape[:2], None) if left_box is not None else None

                    if (MONO_PLAUSIBILITY_GATE > 0 and coords is not None and not coords_is_stereo
                            and z_hint_ema is not None and np.isfinite(z_hint_ema) and z_hint_ema > 0):
                        if abs(float(coords[2]) - z_hint_ema) / z_hint_ema > MONO_PLAUSIBILITY_GATE:
                            mono_reject_streak += 1
                            if mono_reject_streak <= MONO_REJECT_MAX_STREAK:
                                coords = None
                                stereo_duty["left"] = max(stereo_duty["left"], STEREO_BURST_FRAMES)
                                tracking_stats["mono_rejected"] = tracking_stats.get("mono_rejected", 0) + 1
                            else:
                                mono_reject_streak = 0
                                z_hint_ema = None  # gercek sicrama: kabul et, referansi sifirla
                        else:
                            mono_reject_streak = 0

                    # FUZYON ICIN AYRI OLCUMLER: stereo (bu karede gercekten stereo ise) ve
                    # mono (W guvenilir + taze kutu; fiziksel tutarlilik kapisindan gecen).
                    fusion_stereo = fusion_mono = None
                    fusion_stereo_sigma = fusion_mono_sigma = None
                    fusion_mono_w = adaptive_target_width.get_estimated_width()
                    _fl_f = compute_focal_length_px(processed_left.shape[1], CAMERA_FOV)
                    if coords is not None and coords_is_stereo and np.all(np.isfinite(coords)):
                        fusion_stereo = np.array(coords, dtype=float)
                        fusion_stereo_sigma = measurement_sigma_xyz(float(coords[2]), _fl_f, True,
                                                                    disp_sigma_px=stereo_disp_sigma)
                    if left_box is not None and adaptive_target_width.is_reliable():
                        _m = pixel_to_metric_coordinates(left_box, processed_left.shape[:2], None)
                        _ok = _m is not None and np.all(np.isfinite(_m)) and _m[2] > 0
                        if (_ok and MONO_PLAUSIBILITY_GATE > 0 and coords is None and z_hint_ema is not None
                                and np.isfinite(z_hint_ema) and z_hint_ema > 0
                                and abs(float(_m[2]) - z_hint_ema) / z_hint_ema > MONO_PLAUSIBILITY_GATE):
                            _ok = False   # tutarlilik kapisi bu kareyi zaten reddetti
                        if _ok:
                            fusion_mono = np.array(_m, dtype=float)
                            fusion_mono_sigma = measurement_sigma_xyz(float(_m[2]), _fl_f, False,
                                                                      target_width_m=fusion_mono_w)

                    meas_sigma_xyz_cam = None    # (sx,sy,sz)_cam — EKF anizotropik R
                    if coords is not None and np.all(np.isfinite(coords)):
                        # ===== PRE-EKF SMOOTHING KALDIRILDI (madde 2) =====
                        # EKF zaten optimal durum kestiricisidir. Oncesindeki
                        # median + EMA + 0.5-harman + clip cascade'i (a) adim
                        # yanitinda lag uretiyor, (b) bilesik hata kovaryansini
                        # analitik bilinmez kiliyordu. Ham olcum DOGRUDAN EKF'e
                        # verilir. Tek istisna: fiziksel gecerlilik kontrolu —
                        # menzil disi olcum hatali detection sayilir, o frame
                        # reddedilir (clip ile EKF'i yanlis degere cekmek yerine).
                        z_meas = float(coords[2])
                        if DEPTH_RANGE_MIN <= z_meas <= DEPTH_RANGE_MAX:
                            smoothed_coords = coords.astype(float)   # HAM -> EKF
                            est_depth_m = z_meas
                            # ===== MESAFE-ADAPTIF ANIZOTROPIK SIGMA (madde 4) =====
                            _fl = compute_focal_length_px(processed_left.shape[1], CAMERA_FOV)
                            meas_sigma_xyz_cam = measurement_sigma_xyz(
                                z_meas, _fl,
                                is_stereo=coords_is_stereo,
                                disp_sigma_px=stereo_disp_sigma,
                                target_width_m=adaptive_target_width.get_estimated_width(),
                            )
                            # Mode-switch histerezisi icin hafif EMA referansi
                            # (yalnizca STEREO/MONO karar sinyali; EKF'e girmez).
                            if z_hint_ema is None:
                                z_hint_ema = z_meas
                            else:
                                z_hint_ema += DEPTH_EMA_ALPHA * (z_meas - z_hint_ema)

                    # ==================== LATEST_DETECTION GÜNCELLE (GENİŞLETİLMİŞ) ====================
                    with detection_lock:
                        latest_detection["left_box"] = left_box
                        latest_detection["right_box"] = right_box if mode_state == "STEREO" else None
                        latest_detection["timestamp"] = time.time()
                        latest_detection["frame_shape"] = processed_left.shape[:2]
                        latest_detection["metric_coords"] = smoothed_coords
                        # Yeni alanlar
                        latest_detection["mode"] = mode_state
                        latest_detection["scale_s"] = float(s) if s is not None else None
                        latest_detection["z_hint"] = float(est_depth_m) if est_depth_m is not None else None
                        latest_detection["glue_inliers"] = num_glue_inliers
                        latest_detection["disp_med"] = disp_med_value
                        latest_detection["left_obb"] = left_obb
                        latest_detection["meas_sigma_xyz"] = meas_sigma_xyz_cam
                        latest_detection["gt_dist_3d"] = gt_dist_3d_cap
                        latest_detection["gt_range_fwd"] = gt_range_fwd_cap
                        latest_detection["gt_body"] = gt_body_cap
                        latest_detection["capture_time"] = capture_time
                        latest_detection["capture_ego"] = capture_ego
                        latest_detection["meas_src"] = (
                            "STEREO" if coords_is_stereo
                            else ("MONO" if smoothed_coords is not None else None))
                        latest_detection["fusion_stereo"] = fusion_stereo
                        latest_detection["fusion_stereo_sigma"] = fusion_stereo_sigma
                        latest_detection["fusion_mono"] = fusion_mono
                        latest_detection["fusion_mono_sigma"] = fusion_mono_sigma
                        latest_detection["fusion_mono_w"] = fusion_mono_w
                else:
                    # Model yoksa tespit paylaşımlarını sıfırla
                    left_obb = None
                    with detection_lock:
                        latest_detection["left_box"] = None
                        latest_detection["right_box"] = None
                        latest_detection["timestamp"] = time.time()
                        latest_detection["frame_shape"] = processed_left.shape[:2]
                        latest_detection["metric_coords"] = None
                        latest_detection["mode"] = "MONO"
                        latest_detection["scale_s"] = None
                        latest_detection["z_hint"] = None
                        latest_detection["glue_inliers"] = 0
                        latest_detection["disp_med"] = None
                        latest_detection["left_obb"] = None
                        latest_detection["meas_sigma_xyz"] = None
                        latest_detection["gt_dist_3d"] = gt_dist_3d_cap
                        latest_detection["gt_range_fwd"] = gt_range_fwd_cap
                        latest_detection["meas_src"] = None

                # HUD: goruntu genisligine olcekli, yari saydam, tasmayan paneller
                _right_off = FUSION_SENSORS == "mono_init" and bool(tracking_stats.get("mono_init_done_t"))
                if processed_left is not None:
                    _bc = _du = _dv = None
                    if left_box is not None:
                        lx1, ly1, lx2, ly2 = left_box
                        _bc = ((lx1 + lx2) / 2.0, (ly1 + ly2) / 2.0)
                        _du = int(round(_bc[0] - processed_left.shape[1] / 2.0))
                        _dv = int(round(_bc[1] - processed_left.shape[0] / 2.0))
                    _ws = adaptive_target_width.get_stats()
                    _pos = None
                    if smoothed_coords is not None:   # kamera (sag, asagi, ileri) -> govde (ileri, sag, asagi)
                        _pos = (float(smoothed_coords[2]) + CAM_OFFSET_X_BODY,
                                float(smoothed_coords[0]) + CAM_OFFSET_Y_BODY, float(smoothed_coords[1]))
                    draw_hud_left(processed_left, {
                        "mode": mode_state, "fps": fps_value, "t": now - tracking_stats.setdefault("_hud_t0", now),
                        "du": _du, "dv": _dv, "box_center": _bc,
                        "range_m": est_depth_m, "pos": _pos,
                        "W": adaptive_target_width.get_estimated_width(), "W_n": _ws["count"],
                        "W_cal": bool(_ws["calibrated"]),
                        "src": (("STEREO (" + STEREO_MATCHER.upper() + ")") if coords_is_stereo else "MONO (W learned)")
                               if smoothed_coords is not None else None,
                        "disp": disp_med_value if coords_is_stereo else None,
                        "right_off": _right_off})
                if processed_right is not None:
                    _zst = None
                    if disp_med_value:
                        _zst = compute_focal_length_px(processed_right.shape[1], CAMERA_FOV) * STEREO_BASELINE_M / disp_med_value
                    draw_hud_right(processed_right, {"right_box": right_box, "disp": disp_med_value,
                                                     "disp_sigma": stereo_disp_sigma if disp_med_value else None,
                                                     "z_st": _zst})

                # Çizimler yapıldıktan sonra görüntüleri hizala ve göster
                # Çizimler yapıldıktan sonra görüntüleri hizala ve göster
                if processed_right is not None:
                    h_l, w_l = processed_left.shape[:2]
                    h_r, w_r = processed_right.shape[:2]
                    target_h, target_w = min(h_l, h_r), min(w_l, w_r)
                    
                    display_left = cv2.resize(processed_left, (target_w, target_h))
                    display_right = cv2.resize(processed_right, (target_w, target_h))
                    
                    stereo_image = np.hstack((display_left, display_right))
                    # KLT eşleşme çizgileri (stereo görüntü üzerinde)
                    if match_pts_left is not None and match_pts_right is not None:
                        scl_lx, scl_ly = target_w / float(w_l), target_h / float(h_l)
                        scl_rx, scl_ry = target_w / float(w_r), target_h / float(h_r)
                        for pl, pr in zip(match_pts_left, match_pts_right):
                            lx = int(pl[0] * scl_lx)
                            ly = int(pl[1] * scl_ly)
                            rx = int(pr[0] * scl_rx) + target_w  # sağ panel offset
                            ry = int(pr[1] * scl_ry)
                            cv2.circle(stereo_image, (lx, ly), 2, (0, 255, 0), -1)
                            cv2.circle(stereo_image, (rx, ry), 2, (0, 0, 255), -1)
                            cv2.line(stereo_image, (lx, ly), (rx, ry), (255, 200, 0), 1)
                elif mode_state == "STEREO" or _right_off:
                    # Sag goruntu yok: pencere boyutu sabit kalsin, nedeni yazilsin
                    display_left = processed_left
                    display_right = np.zeros_like(processed_left)
                    draw_hud_right_off(display_right, "init-stereo done -> mono tracking" if _right_off
                                       else "stereo not requested this frame")
                    stereo_image = np.hstack((display_left, display_right))
                else:
                    stereo_image = processed_left

                _snap = os.environ.get("HUD_SNAPSHOT")
                if _snap and stereo_image is not None and time.time() - tracking_stats.get("_snap_t", 0.0) > 5.0:
                    tracking_stats["_snap_t"] = time.time()
                    try:
                        cv2.imwrite(_snap, stereo_image)
                    except Exception:
                        pass
                if DISPLAY_IN_THREAD:
                    with display_cond:
                        display_state["image"] = stereo_image
                        display_state["seq"] += 1
                        display_cond.notify_all()
                else:
                    cv2.imshow(window_name, stereo_image)
            else:
                print("[Camera] Uyarı: Sol kamera görüntüsü alınamadı.")

            if DISPLAY_IN_THREAD:
                camera_frame_done()
            else:
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop_event.set()
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    stop_event.set()
                    break
            
            # Dinamik bekleme
            loop_elapsed = time.time() - now
            sleep_time = max(0.001, (1.0 / CAMERA_UPDATE_RATE) - loop_elapsed)
            time.sleep(sleep_time)
    
    except Exception as e:
        print(f"[Camera] Genel hata: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if display_thread is not None:
            display_thread.join(timeout=2)
        else:
            cv2.destroyAllWindows()
        if asl["recorder"] is not None:
            global ASL_SUMMARY
            time.sleep(0.3)  # capture thread'inin son record() cagrisi
            ASL_SUMMARY = asl["recorder"].close()
            print(f"[ASL] {ASL_SUMMARY['frames']} stereo kare yazildi, "
                  f"{ASL_SUMMARY['dropped']} atlandi, {ASL_SUMMARY['rate_hz']:.1f} Hz -> {ASL_SUMMARY['path']}")
        print("[Camera] Kamera akışı durduruldu.")

# ==================== HIZLI KAPANMA (LANDING YOK) ====================
def quick_shutdown(client):
    """
    Hızlı kapanma - Drone'ları olduğu yerde bırakır, iniş beklemez.
    Yeniden başlatmada simülasyon resetlenir zaten.
    """
    try:
        print("\n[System] Hızlı kapanma...")
        with airsim_lock:
            # Sadece hızları sıfırla (hover)
            client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.5, vehicle_name="drone1")
            client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.5, vehicle_name="drone2")
        
        # API kontrolünü kapat
        with airsim_lock:
            client.enableApiControl(False, "drone1")
            client.enableApiControl(False, "drone2")
        
        print("[System] Kapanma tamamlandı.")
    except Exception as e:
        print(f"[System] Kapanma hatası: {e}")

# ==================== TAM TEMİZLİK VE KAPATMA (Opsiyonel) ====================
def cleanup(client):
    """
    Tam güvenli iniş ve sistem kapatma (opsiyonel, manuel kullanım için)
    """
    try:
        print("\n[System] Güvenli iniş başlatılıyor...")
        with airsim_lock:
            # Dronların mevcut durumunu kontrol et
            state1 = client.getMultirotorState(vehicle_name="drone1")
            state2 = client.getMultirotorState(vehicle_name="drone2")
            
            # Sadece havadaysa iniş komutu gönder
            if state1.landed_state == airsim.LandedState.Landed:
                 print("[System] drone1 zaten inmiş durumda.")
            else:
                client.landAsync(vehicle_name="drone1").join()
                print("[System] drone1 iniş yaptı.")

            if state2.landed_state == airsim.LandedState.Landed:
                 print("[System] drone2 zaten inmiş durumda.")
            else:
                client.landAsync(vehicle_name="drone2").join()
                print("[System] drone2 iniş yaptı.")

        time.sleep(1.0)
        
        print("[System] Motorlar kapatılıyor...")
        with airsim_lock:
            client.armDisarm(False, "drone1")
            client.armDisarm(False, "drone2")
        
        print("[System] API kontrolü kapatılıyor...")
        with airsim_lock:
            client.enableApiControl(False, "drone1")
            client.enableApiControl(False, "drone2")
        
        print("[System] Tüm araçlar emniyete alındı.")
    except Exception as e:
        print(f"[System] Cleanup sırasında hata: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()