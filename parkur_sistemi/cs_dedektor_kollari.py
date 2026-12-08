# -*- coding: utf-8 -*-
"""Takip kodunu (drone vs drone.py) DEGISTIRMEDEN farkli dedektor kollariyla kosturmak icin calisma ani eklentisi
(kullanici istegi 2 Aralik 2026: sistem HBB, OBB ve 3D ile ayri ayri test edilecek; basarim + FPS).

Kollar (ortam degiskeni CS_DEDEKTOR_KOLU; varsayilan hbb):
  hbb      : cs_yolo26l_p2_hbb, imgsz 832  (ana kol; val'de secildi)
  obb      : cs_yolo26l_p2_obb (22. epok), imgsz 800; takip kodu OBB'nin eksen hizali sarmalini kutu olarak kullanir (kendi yolu)
  poz_kutu : cs_yolo26l_poz, imgsz 768; yalniz kutu (9 nokta kullanilmaz)  -> 3D modelin dedektor olarak etkisi
  poz_pnp  : cs_yolo26l_poz, imgsz 768; tek kamera (mono) olcumu kutu genisligi yerine 9 noktadan PnP ile (bilinen kuboid: 0.80 m govde)
             -> 3D modelin asil kullanimi. Stereo yolu degismez (yontem 'both' ise stereo + PnP-mono birlikte).
PnP: model ciktisindaki kutular arasindan takip edilen kutuya (IoU) en yakin olanin 9 noktasi; guven >= 0.5 en az 6 nokta; EPnP + yinelemeli;
cikti takip kodunun mono olcum bicimi: kamera cercevesi (x sag, y asagi, z ileri, m). Basarisizsa ozgun kutu-genisligi mono'ya duser (sayilir).
"""
import math, os, threading
import numpy as np

KOLLAR = {"hbb": ("cs_yolo26l_p2_hbb", 832), "obb": ("cs_yolo26l_p2_obb", 800),
          "poz_kutu": ("cs_yolo26l_poz", 768), "poz_pnp": ("cs_yolo26l_poz", 768),
          "hbb_n": ("cs_yolo26n_hbb", 640),                                                  # 05.12 kucuk dedektor kolu (YOLO26-N, dusuk hesap butcesi)
          "hbb_kapi": ("cs_yolo26l_p2_hbb", 832), "poz_pnp_kapi": ("cs_yolo26l_poz", 768)}   # *_kapi: + yeniden yakalama kapisi
KAPI = {"guven": 0.5, "ardisik": int(os.environ.get("CS_KAPI_ARDISIK", "5")),   # 02.12 21:3x kullanici onerisi: 5 ardisik kare (on test 2 ile yapilmisti)
         "pay_m": 3.0, "hiz_mps": 12.0}
KAPI_SAYAC = {"yeniden_kilit_denemesi": 0, "menzil_reddi": 0, "kabul": 0}
OLCEK = 0.80 / 0.368      # cs_veri_uret.py ile ayni kuboid (govde NED: x ileri, y sag, z asagi); 9. nokta govde kokeni
NESNE_NED = np.vstack([np.array([[sx * 0.184, sy * 0.184, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-0.141, 0.114)]) * OLCEK, np.zeros((1, 3))])
SAYAC = {"pnp_deneme": 0, "pnp_basarili": 0, "pnp_dusuk_nokta": 0, "pnp_eslesme_yok": 0, "pnp_cozum_yok": 0}
_SON = {"kutu": None, "kp": None, "kc": None}
_KILIT = threading.Lock()


def kol_secimi():
    k = os.environ.get("CS_DEDEKTOR_KOLU", "").strip()
    return k if k in KOLLAR else None


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); k = ix * iy
    return k / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k)


class _PozSarmalayici:
    """YOLO poz modelini sarar: predict() sonucunun kutu + 9 noktasini PnP icin saklar; geri kalan her sey asil modele gecer."""
    def __init__(self, gercek):
        self._m = gercek

    def predict(self, *a, **kw):
        r = self._m.predict(*a, **kw)
        try:
            res = r[0]
            with _KILIT:
                _SON["kutu"] = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else None
                _SON["kp"] = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
                _SON["kc"] = res.keypoints.conf.cpu().numpy() if (res.keypoints is not None and res.keypoints.conf is not None) else None
        except Exception:
            pass
        return r

    def __call__(self, *a, **kw):
        return self.predict(*a, **kw)

    def __getattr__(self, ad):
        return getattr(self._m, ad)


def kapi_uygula(teacher):
    """YENIDEN YAKALAMA KAPISI (2 Aralik 2026; D10 L3'te kayip sonrasi 0.27-0.44 guvenli yanlis tespitlere kilitlenme goruldu).
    Ilk kilitten SONRAKI her yeni kilit icin: (1) guven >= KAPI.guven ve KAPI.ardisik ardisik kare (ozgun: 0.25 esik, 1 kare);
    (2) menzil tutarliligi: kutu genisliginden menzil (f W / w), son guvenilir menzilden en cok pay + hiz * gecen_sure kadar sapabilir;
    saparsa kilit geri alinir. Ilk kilit ve kilitliyken iliskilendirme DEGISMEZ."""
    import time
    asil = teacher.perform_object_tracking
    d = {"R": None, "t": 0.0, "ini": (teacher.TRACK_INIT_CONF, teacher.MIN_CONSEC_FRAMES)}

    def menzil(kutu, w_kare):
        w = float(kutu[2] - kutu[0])
        W = teacher.adaptive_target_width.get_estimated_width() if teacher.adaptive_target_width.is_reliable() else None
        return (teacher.compute_focal_length_px(w_kare, teacher.CAMERA_FOV) * W / w) if (W and w > 0) else None

    def sarili(frame, model, *a, **kw):
        kayip = teacher.TARGET_TRACK_BOX is None and teacher.TARGET_ID_COUNTER >= 1
        teacher.TRACK_INIT_CONF, teacher.MIN_CONSEC_FRAMES = (KAPI["guven"], KAPI["ardisik"]) if kayip else d["ini"]
        once = teacher.TARGET_ID_COUNTER
        fr, kutu, obb = asil(frame, model, *a, **kw)
        simdi = time.time()
        if kutu is not None and frame is not None:
            R = menzil(kutu, frame.shape[1])
            if teacher.TARGET_ID_COUNTER > once and once >= 1:              # yeni kilit (ilk kilit degil)
                KAPI_SAYAC["yeniden_kilit_denemesi"] += 1
                if R is not None and d["R"] is not None and abs(R - d["R"]) > KAPI["pay_m"] + KAPI["hiz_mps"] * (simdi - d["t"]):
                    KAPI_SAYAC["menzil_reddi"] += 1
                    teacher.TARGET_TRACK_BOX = None; teacher.TARGET_TRACK_ID = None
                    teacher.TARGET_CANDIDATE_BOX = None; teacher.TARGET_CANDIDATE_COUNT = 0; teacher.TARGET_BOX_FRESH = False
                    return fr, None, None
                KAPI_SAYAC["kabul"] += 1
            if R is not None:
                d["R"], d["t"] = R, simdi
        return fr, kutu, obb

    teacher.perform_object_tracking = sarili
    return {"kapi": dict(KAPI), "kapi_sayac": KAPI_SAYAC}


ZNCC_SAYAC = {"baslangic_cagri": 0, "baslangic_kabul": 0}


def baslangic_zncc_uygula(teacher, esik):
    """STEREO BASLANGIC ESIGI (3 Aralik 2026): hedef genisligi OGRENILENE KADAR ZNCC kabul esigi 0.75 yerine `esik`.
    Neden: takipci hedefe yukaridan bakarken sablonun icinde (govde alti, ayak arasi) yakin ve karisik zemin goruluyor; zeminin paralaksi skoru
    0.53-0.71'e dusuruyor, disparite ise dogru (58 arizali kosu, 174 kare: skor >= 0.60 olanlarin 121/121'i GT'ye 2 px icinde).
    Genislik ogrenildikten sonra ozgun esik (takip davranisi degismez). Ortam degiskeni CS_ZNCC_BASLANGIC ile acilir."""
    asil = teacher.zncc_match_right_roi

    def sarili(img_left, img_right, left_box, *a, **kw):
        if kw.get("min_score") is None and not teacher.adaptive_target_width.is_reliable():
            ZNCC_SAYAC["baslangic_cagri"] += 1
            kw["min_score"] = esik
            r = asil(img_left, img_right, left_box, *a, **kw)
            ZNCC_SAYAC["baslangic_kabul"] += r[0] is not None
            return r
        return asil(img_left, img_right, left_box, *a, **kw)

    teacher.zncc_match_right_roi = sarili
    return {"zncc_baslangic_esik": esik, "zncc_sayac": ZNCC_SAYAC}


def uygula(teacher, kol):
    """teacher modulu yuklendikten SONRA cagrilir. Donus: outcome'a yazilacak ozet sozlugu."""
    import cv2
    ozet = {"kol": kol, "dedektor": KOLLAR[kol][0], "imgsz": KOLLAR[kol][1]}
    if os.environ.get("CS_ZNCC_BASLANGIC"):
        ozet.update(baslangic_zncc_uygula(teacher, float(os.environ["CS_ZNCC_BASLANGIC"])))
    if kol.endswith("_kapi"):
        ozet.update(kapi_uygula(teacher)); kol = kol[:-5]
    if kol != "poz_pnp":
        return ozet
    asil_yolo = teacher.YOLO
    teacher.YOLO = lambda yol, *a, **kw: _PozSarmalayici(asil_yolo(yol, *a, **kw))
    asil = teacher.pixel_to_metric_coordinates
    # NED govde -> kamera optik cercevesine donusum PnP'nin kendisi tarafindan kestirilir (nesne cercevesi serbest)
    nesne = NESNE_NED.astype(np.float64)

    def pnp_mono(bbox, frame_shape, focal_length=None):
        if bbox is None or frame_shape is None:
            return asil(bbox, frame_shape, focal_length)
        # mono yalniz stereo W guvenilirken kullanilir (takip kodunun kurali korunur)
        if getattr(teacher, "MONO_REQUIRES_STEREO_W", False) and not teacher.adaptive_target_width.is_reliable():
            return asil(bbox, frame_shape, focal_length)
        SAYAC["pnp_deneme"] += 1
        with _KILIT:
            kutu, kp, kc = _SON["kutu"], _SON["kp"], _SON["kc"]
        if kutu is None or kp is None or len(kutu) == 0:
            SAYAC["pnp_eslesme_yok"] += 1; return asil(bbox, frame_shape, focal_length)
        b = [float(v) for v in bbox[:4]]; iou = [_iou(b, k) for k in kutu]; j = int(np.argmax(iou))
        if iou[j] < 0.5:
            SAYAC["pnp_eslesme_yok"] += 1; return asil(bbox, frame_shape, focal_length)
        sec = np.where(kc[j] >= 0.5)[0] if kc is not None else np.arange(9)
        if len(sec) < 6:
            SAYAC["pnp_dusuk_nokta"] += 1; return asil(bbox, frame_shape, focal_length)
        h, w = frame_shape
        f = focal_length or teacher.compute_focal_length_px(w, teacher.CAMERA_FOV)
        K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
        o = nesne[sec]; p = kp[j][sec].astype(np.float64)
        ok, rv, tv = cv2.solvePnP(o, p, K, None, flags=cv2.SOLVEPNP_EPNP)
        if ok:
            ok, rv, tv = cv2.solvePnP(o, p, K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
        if not ok or not np.all(np.isfinite(tv)) or tv[2, 0] <= 0.3:
            SAYAC["pnp_cozum_yok"] += 1; return asil(bbox, frame_shape, focal_length)
        SAYAC["pnp_basarili"] += 1
        return np.array([tv[0, 0], tv[1, 0], tv[2, 0]], dtype=float)

    teacher.pixel_to_metric_coordinates = pnp_mono
    ozet["pnp_sayac"] = SAYAC
    return ozet
