# -*- coding: utf-8 -*-
"""TAKIP KAYBI etiketi (kullanici karari 2 Aralik 2026: egitim yok; takibin basarisiz oldugunu anlayan yapi kosuyu basarisiz diye etiketlesin).
Kural (yer gercegine dayanir; butun kollar ve Elastic-Tracker icin AYNI):
  hedef takipcinin gorus alani DISINDA kesintisiz >= SURE_S saniye   -> neden 'gorus_disi'
  ya da takipci-hedef mesafesi > UZAK_M kesintisiz >= SURE_S saniye  -> neden 'uzak'
Ortulme (gorus alaninda ama gorus hatti kapali) kayip SAYILMAZ (D9O ailesi bunu bilerek sinar).
Ayni sinif hem canli kosuda (parkur_runtime: kosu erken biter) hem olcutte (cs_takip_olcut: eski tam kosular sonradan kesilir) kullanilir;
boylece erken biten ve tam kosan kosular ayni tanimla degerlendirilir. CS_TAKIP_KAYBI=0 canli erken bitirmeyi kapatir."""
SURE_S = 5.0
UZAK_M = 30.0


class TakipKaybi:
    def __init__(self, sure_s=SURE_S, uzak_m=UZAK_M):
        self.sure_s, self.uzak_m = sure_s, uzak_m
        self._bas = {"gorus_disi": None, "uzak": None}

    def guncelle(self, t, gorus_alaninda, mesafe_m):
        """Donus: None ya da {'neden', 't_s' (kaybin kesinlestigi an), 'baslangic_s' (kesintisiz ihlalin basladigi an)}."""
        for neden, ihlal in (("gorus_disi", not gorus_alaninda), ("uzak", mesafe_m > self.uzak_m)):
            if not ihlal:
                self._bas[neden] = None
            elif self._bas[neden] is None:
                self._bas[neden] = t
            elif t - self._bas[neden] >= self.sure_s:
                return {"neden": neden, "t_s": round(float(t), 2), "baslangic_s": round(float(self._bas[neden]), 2),
                        "sure_s": self.sure_s, "uzak_m": self.uzak_m}
        return None


def telemetriden(rows):
    """telemetry.csv satirlarindan ilk kayip (yoksa None)."""
    if not rows or "gt_in_fov" not in rows[0]:
        return None
    k = TakipKaybi()
    for r in rows:
        s = k.guncelle(float(r["t"]), str(r["gt_in_fov"]).strip().lower() in ("true", "1"), float(r["gap_m"]))
        if s:
            return s
    return None
