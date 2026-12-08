# -*- coding: utf-8 -*-
"""DENEY BILGI SERIDI (3 Aralik 2026): canli kamera penceresinin USTUNE, pencereye bakan birinin deneyi anlamasi icin serit ekler:
hangi YONTEM kosuyor (onerilen kol / rakip), hangi PARKUR (aile, zorluk, tekrar, ne sinaniyor), hangi ASAMA (hazirlik / takip / sonuc),
sure, mesafe, hedef kamerada mi, takip kaybi sayaci.
- Yalniz GOSTERIM: serit goruntunun ustune EKLENIR (kamera pikselleri ortulmez); kayda (ASL), dedektore ve olcumlere girmez.
- Takip kodu kosularinda teacher.cv2.imshow sarilir (ekran thread'i; isleme dongusunu yavaslatmaz).
- Rakip (harici) kosuda takip kodu yuklenmez; durum /dev/shm/cs_deney_hud.json'a yazilir, dedektor_yayinci.py ayni seridi kendi penceresinde cizer.
- Her sey try/except icinde: serit hatasi kosuyu ASLA bozmaz. CS_HUD=0 ile kapatilir.
"""
import json, os, re, threading, time
import numpy as np

DURUM_DOSYA = "/dev/shm/cs_deney_hud.json"
AILE = {"D1": "Düz seyir", "D2": "Hız patlaması + ani fren", "D3": "Ani yanal kaçış", "D4": "Zikzak", "D5": "Ani tırmanış / dalış",
        "D6": "Havada asılı kalma + ani kalkış", "D7": "Geri gelme (takipçiye doğru)", "D8": "Tırmanış / alçalma / tepe",
        "D9": "Kavşakta 90° dönüş", "D9O": "Köşede örtülme", "D10": "Kombine manevra"}
# (etiket, yontem adi, serit rengi BGR)
YONTEM = {"hbb": ("ÖNERİLEN YÖNTEM", "Stereo + mono takip · HBB dedektör (yatay kutu)", (150, 90, 20)),
          "obb": ("ÖNERİLEN YÖNTEM", "Stereo + mono takip · OBB dedektör (eğik kutu)", (140, 110, 0)),
          "poz_pnp": ("ÖNERİLEN YÖNTEM", "Stereo + mono takip · 3B poz dedektörü + PnP", (130, 60, 110)),
          "poz_kutu": ("ÖNERİLEN YÖNTEM", "Stereo + mono takip · 3B poz dedektörü (kutu)", (130, 60, 110)),
          "hbb_kapi": ("ÖNERİLEN YÖNTEM", "HBB dedektör + yeniden yakalama kapısı", (120, 100, 40)),
          "poz_pnp_kapi": ("ÖNERİLEN YÖNTEM", "3B poz + PnP + yeniden yakalama kapısı", (120, 70, 90)),
          "elastic": ("RAKİP YÖNTEM", "Elastic-Tracker · rakip planlayıcı · aynı HBB dedektör", (30, 60, 170)),
          "survey": ("KEŞİF UÇUŞU", "Yalnız hedef uçuyor (takip yok)", (90, 90, 90))}
FONT = next((p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                         os.path.expanduser("~/anaconda3/fonts/DejaVuSans.ttf")) if os.path.exists(p)), None)


def bilgi_olustur(route_id, route, yontem):
    """Kosu boyunca degismeyen metinler."""
    et, ad, renk = YONTEM.get(yontem, ("YÖNTEM", str(yontem), (90, 90, 90)))
    aile = route.get("aile") or ""
    acik = re.sub(r"^\[[^\]]*\]\s*", "", route.get("description") or "")
    acik = re.sub(r"\s*Tekrar \d+/\d+\.?\s*$", "", acik)
    if aile:
        parkur = f"{aile} · {AILE.get(aile, '')} · Zorluk L{route.get('duzey', '?')}/4 · Tekrar {route.get('tekrar', '?')}/5"
    else:
        parkur = route_id
    return {"etiket": et, "yontem": ad, "renk": list(renk), "parkur": parkur, "aciklama": acik, "id": route_id,
            "plan_s": float(route.get("duration_s") or 0), "istenen_m": float(route.get("safe_distance_m") or 6.0)}


class Hud:
    def __init__(self, bilgi, dosyaya_yaz=False):
        self.bilgi, self.dosyaya_yaz, self.kilit = bilgi, dosyaya_yaz, threading.Lock()
        self.durum = {"asama": "hazirlik", "t": 0.0, "mesafe": None, "gorus": None, "kayip_s": 0.0, "kayip_neden": "", "sonuc": ""}
        self._fontlar = {}
        if dosyaya_yaz:
            self._yaz()

    def guncelle(self, **kw):
        try:
            with self.kilit:
                self.durum.update(kw)
            if self.dosyaya_yaz:
                self._yaz()
        except Exception:
            pass

    def _yaz(self):
        with self.kilit:
            veri = {"bilgi": self.bilgi, "durum": dict(self.durum), "zaman": time.time()}
        with open(DURUM_DOSYA + ".tmp", "w", encoding="utf-8") as f:
            json.dump(veri, f, ensure_ascii=False)
        os.replace(DURUM_DOSYA + ".tmp", DURUM_DOSYA)

    def _font(self, px):
        from PIL import ImageFont
        if px not in self._fontlar:
            self._fontlar[px] = ImageFont.truetype(FONT, px) if FONT else ImageFont.load_default()
        return self._fontlar[px]

    def ciz(self, img):
        """img (BGR) -> ustune bilgi seridi eklenmis YENI goruntu. Kamera pikselleri degismez."""
        from PIL import Image, ImageDraw
        with self.kilit:
            d = dict(self.durum)
        b = self.bilgi
        W = img.shape[1]
        anahtar = (W, d["asama"], round(d["t"]), None if d.get("mesafe") is None else round(float(d["mesafe"]), 1), d.get("gorus"),
                   round(d.get("kayip_s", 0), 1), d.get("sonuc"))
        if getattr(self, "_onbellek", (None, None))[0] != anahtar:
            self._onbellek = (anahtar, self._serit(W, d))
        if img.ndim == 2:
            img = np.stack([img] * 3, -1)
        return np.vstack([self._onbellek[1], img[:, :, :3]])

    def _serit(self, W, d):
        from PIL import Image, ImageDraw
        b = self.bilgi
        s = max(0.75, min(1.6, W / 1100.0))                    # 752 px tek kamera ... 1504 px stereo cift
        H = int(118 * s)
        serit = Image.new("RGB", (W, H), (24, 24, 28))
        g = ImageDraw.Draw(serit)
        rgb = lambda c: (int(c[2]), int(c[1]), int(c[0]))
        yaz = lambda x, y, m, px, renk=(235, 235, 235): g.text((x, y), m, font=self._font(int(px * s)), fill=renk)
        gen = lambda m, px: g.textlength(m, font=self._font(int(px * s)))
        p = int(10 * s)
        # 1. satir: yontem etiketi (renkli kutu) + yontem adi; sagda asama rozeti
        ew = int(gen(b["etiket"], 17) + 2 * p)
        g.rectangle([0, 0, W, int(38 * s)], fill=rgb(b["renk"]))
        g.rectangle([p // 2, int(5 * s), p // 2 + ew, int(33 * s)], fill=(250, 250, 250))
        yaz(p // 2 + p, int(8 * s), b["etiket"], 17, rgb(b["renk"]))
        if d["asama"] == "hazirlik":
            rozet, rr = "HAZIRLIK · dronlar yerleşiyor, hedef öğreniliyor", (200, 150, 0)
        elif d["asama"] == "takip":
            if d.get("kayip_s", 0) > 0.3:
                ne = "HEDEF KAMERA DIŞINDA" if d.get("kayip_neden") == "gorus_disi" else "HEDEF ÇOK UZAK (>30 m)"
                rozet, rr = f"{ne} · {d['kayip_s']:.1f} / 5 s", (210, 60, 40)
            else:
                rozet, rr = "TAKİP EDİYOR", (30, 150, 60)
        else:
            rozet, rr = d.get("sonuc") or "BİTTİ", ((30, 150, 60) if (d.get("sonuc") or "").startswith("BAŞARILI") else (210, 40, 40))
        rw = int(gen(rozet, 17) + 2 * p)
        g.rectangle([W - rw - p // 2, int(5 * s), W - p // 2, int(33 * s)], fill=rr)
        yaz(W - rw - p // 2 + p, int(8 * s), rozet, 17, (255, 255, 255))
        ad = b["yontem"]
        while ad and gen(ad, 21) > W - rw - ew - 4 * p:
            ad = ad[:-2]
        yaz(p // 2 + ew + p, int(6 * s), ad if ad == b["yontem"] else ad.rstrip(" ·") + "…", 21, (255, 255, 255))
        # 2. satir: parkur + ne sinaniyor
        yaz(p, int(43 * s), "PARKUR", 14, (150, 150, 160))
        x = p + int(gen("PARKUR", 14) + p)
        yaz(x, int(40 * s), b["parkur"], 18, (255, 255, 255))
        x += int(gen(b["parkur"], 18) + 2 * p)
        acik = b["aciklama"]
        while acik and gen(acik, 15) > W - x - p:
            acik = acik[:-2]
        if acik != b["aciklama"] and acik:
            acik = acik[:-1] + "…"
        yaz(x, int(43 * s), acik, 15, (190, 190, 200))
        # 3. satir: sure cubugu + mesafe + gorus
        y = int(70 * s)
        plan = b["plan_s"] or 1.0
        cub_w = int(W * 0.30)
        yaz(p, y, "SÜRE", 14, (150, 150, 160))
        cx = p + int(gen("SÜRE", 14) + p)
        g.rectangle([cx, y + int(3 * s), cx + cub_w, y + int(16 * s)], outline=(120, 120, 130))
        g.rectangle([cx, y + int(3 * s), cx + int(cub_w * max(0.0, min(1.0, d["t"] / plan))), y + int(16 * s)], fill=(90, 170, 240))
        yaz(cx + cub_w + p, y - int(1 * s), f"{d['t']:.0f} / {plan:.0f} s", 16)
        x = cx + cub_w + p + int(gen("000 / 000 s", 16) + 2 * p)
        if d.get("mesafe") is not None:
            m = float(d["mesafe"]); iyi = abs(m - b["istenen_m"]) <= 3.0
            yaz(x, y, "MESAFE", 14, (150, 150, 160)); x += int(gen("MESAFE", 14) + p)
            mt = f"{m:.1f} m"
            yaz(x, y - int(1 * s), mt, 16, (120, 230, 140) if iyi else (255, 170, 60)); x += int(gen(mt, 16) + p // 2)
            ist = f"(istenen {b['istenen_m']:.0f} m)"
            yaz(x, y, ist, 14, (150, 150, 160)); x += int(gen(ist, 14) + 2 * p)
        if d.get("gorus") is not None:
            yaz(x, y, "HEDEF KAMERADA", 14, (150, 150, 160)); x += int(gen("HEDEF KAMERADA", 14) + p)
            yaz(x, y - int(1 * s), "EVET" if d["gorus"] else "HAYIR", 16, (120, 230, 140) if d["gorus"] else (255, 90, 70))
        # 4. satir: kural hatirlatmasi
        yaz(p, int(95 * s), "Başarı: süre tamamlanır, çarpışma yok, hedef 5 s'den uzun kamera dışında ya da 30 m'den uzak kalmaz.  ·  " + b["id"],
            13, (130, 130, 140))
        return np.ascontiguousarray(np.asarray(serit)[:, :, ::-1])


def kur(teacher, hud):
    """teacher.cv2.imshow'u sar: gosterilen goruntuye serit ekle. Hata olursa ozgun goruntu gosterilir."""
    asil = teacher.cv2.imshow

    def sarili(ad, img, *a, **kw):
        try:
            if img is not None and getattr(img, "ndim", 0) >= 2 and img.shape[1] >= 600:
                img = hud.ciz(img)
        except Exception:
            pass
        return asil(ad, img, *a, **kw)

    teacher.cv2.imshow = sarili


def dosyadan_hud():
    """Rakip kosu penceresi icin: runtime'in yazdigi durumu okuyup Hud dondurur (yoksa None)."""
    try:
        v = json.load(open(DURUM_DOSYA, encoding="utf-8"))
        if time.time() - v["zaman"] > 15:
            return None
        h = Hud(v["bilgi"]); h.durum.update(v["durum"])
        return h
    except Exception:
        return None
