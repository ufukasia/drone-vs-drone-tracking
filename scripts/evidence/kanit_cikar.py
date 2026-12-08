# -*- coding: utf-8 -*-
"""Kanit defteri ureticisi: yazilimin degerlendirme ciktilarindan evidence/evidence.json.
Kaynak dosyalar yalniz OKUNUR; hicbir sayi elle girilmez. Kosum gerektirmez (yalniz ayristirma).
Kullanim: ~/anaconda3/bin/python3 evidence/scripts/kanit_cikar.py   (once istatistik_y7.py kosulmus olmali)
Cikti: evidence/evidence.json ; cache_dir/evidence_base.json (ayni kayitlar)."""
import json, os, sys, glob, csv, statistics as st, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ortak import *

CACHE = ""                                  # repository version: no cache copy
KAY = []; ANAHTAR = {}
ONK, KES = "on kayitli", "kesif"


def ek(anahtar, metrik, yontem, veri_seti, deger, birim, payda, dosya, konum, statu, bulgu, uyari=None, **ekalan):
    if deger is None: return
    if isinstance(deger, float): deger = float(deger)
    assert anahtar not in ANAHTAR, anahtar
    r = {"id": f"E{len(KAY) + 1:04d}", "anahtar": anahtar, "metrik": metrik, "yontem": yontem, "veri_seti": veri_seti, "deger": deger,
         "birim": birim, "payda": payda, "kaynak": "yazilim", "kaynak_dosya": dosya, "kaynak_konum": konum, "statu": statu,
         "akademik_not_bulgu": bulgu, "atif": None, "durum": "gecerli"}
    if uyari: r["uyari"] = uyari
    r.update(ekalan); KAY.append(r); ANAHTAR[anahtar] = r


def med(v, nd=4):
    v = [float(x) for x in v if x is not None]
    return round(st.median(v), nd) if v else None


def ort(v, nd=4):
    v = [float(x) for x in v if x is not None]
    return round(st.fmean(v), nd) if v else None


AD = {"yama-y7": "Onerilen (Y7, yamali)", "hbb": "Yamasiz taban (HBB)", "et11": "Elastic-Tracker 11 m/s (ayni dedektor)",
      "etkahin11": "Elastic-Tracker 11 m/s (kahin hedef)", "elastic": "Elastic-Tracker 6 m/s (ayni dedektor)",
      "visdis11": "visPlanner 11 m/s (ayni dedektor)", "viskahin11": "visPlanner 11 m/s (kahin hedef)",
      "obb": "Yamasiz, OBB dedektor", "poz_pnp": "Yamasiz, 3B kuboid + PnP", "hbb_kapi": "Yamasiz + yeniden yakalama kapisi",
      "abl-stereo": "Yamasiz, yalniz stereo", "abl-mono": "Yamasiz, stereo ilklendirmeli yalniz mono",
      "hbb_n": "Yamasiz, kucuk dedektor (YOLO26-N)", "yama-y7n": "Y7, kucuk dedektor (YOLO26-N)"}
for h in (8, 5, 3):
    AD[f"butce-hbb{h}"] = f"Yamasiz, {h} Hz butce"; AD[f"yama-y7b{h}"] = f"Y7, {h} Hz butce"; AD[f"butce-et{h}"] = f"Elastic-Tracker 11 m/s, {h} Hz algi"
for i, t in enumerate(["iki kapi kapali", "FUSION_Q_PSD=4", "VEL_SLEW_RATE=8", "GAP_RHO_S=1.2", "Y3+Y4", "GAP_D0_SLOW_M=10"], 1):
    AD[f"yama-y{i}"] = f"Yama adayi Y{i} ({t})"


def kol_ozet(on, kol, HAMk, Gk, sec, veri_seti, dosya, statu, bulgu, kume_ad, uyari=None, tam=True):
    """Bir kolun bir kumedeki toplu olcutleri. on = anahtar oneki."""
    hucre = [p for p in HAMk if sec(p)]; S = [Gk[p] for p in sorted(Gk) if sec(p)]
    if not hucre: return
    n = len(S); kon0 = f"satirlar: kosu dizin eki -> kol '{kol}', kume {kume_ad}; "
    y = AD.get(kol, kol)
    E = lambda a, m, d, b, pay, alan, **kw: ek(f"{on}.{kol}.{a}", m, y, veri_seti, d, b, pay, dosya, kon0 + alan, statu, bulgu, uyari, **kw)
    E("hucre", "hucre sayisi (kosulan)", len(hucre), "adet", None, "satir sayimi")
    E("gecerli", "gecerli kosu sayisi", n, "adet", len(hucre), "hata / gecersiz_hedef / GECERSIZ olmayan satirlar")
    E("baslamadi", "baslamayan kosu (hata alani dolu)", sum(1 for p in hucre if HAMk[p].get("hata")), "adet", len(hucre), "alan hata")
    E("gecersiz_hedef", "hedef rota disi (gecersiz) kosu", sum(1 for p in hucre if HAMk[p].get("gecersiz_hedef")), "adet", len(hucre), "alan gecersiz_hedef")
    b = sum(bool(r["basari"]) for r in S)
    E("basari", "basari (tamamlandi, carpisma yok, takip kaybi yok)", b, "adet", n, "alan basari")
    E("basari_oran", "basari orani (gecerli paydasi)", round(100 * b / n, 1), "%", n, "alan basari")
    E("basari_hucre_paydasi", "basari, baslamayan = basarisiz", b, "adet", len(hucre), "alan basari; payda kosulan hucre")
    s3 = [son3(r) for r in S]
    E("basari_son3", "son 3 saniye haric basari", sum(bool(x) if x is not None else bool(r["basari"]) for x, r in zip(s3, S)), "adet", n, "alanlar basari, plan_s, sure_s, carpisma, takip_kaybi_t_s (cs_son3.py kurali)")
    E("takip_kaybi", "takip kaybi ile biten kosu", sum(bool(r.get("takip_kaybi")) for r in S), "adet", n, "alan takip_kaybi")
    E("kayip_gorus_disi", "takip kaybi nedeni: gorus disi", sum(r.get("takip_kaybi_neden") == "gorus_disi" for r in S), "adet", n, "alan takip_kaybi_neden")
    E("kayip_uzak", "takip kaybi nedeni: uzak", sum(r.get("takip_kaybi_neden") == "uzak" for r in S), "adet", n, "alan takip_kaybi_neden")
    E("carpisma_hedef", "hedefle carpisma (kayip oncesi)", sum(bool(r.get("carpisma")) and bool(r.get("carpisma_hedefle")) for r in S), "adet", n, "alanlar carpisma, carpisma_hedefle")
    E("carpisma_cevre", "cevreyle carpisma (kayip oncesi)", sum(bool(r.get("carpisma")) and not r.get("carpisma_hedefle") for r in S), "adet", n, "alanlar carpisma, carpisma_hedefle")
    if not tam: return S
    for alan, ad_, br in (("gorus_alani_plan", "goruste tutma (plan suresine gore)", "oran"), ("takip_orani_aralik_plan", "aralikta tutma 3-12 m (plan suresine gore)", "oran"),
                          ("en_uzun_gorus_disi_s", "en uzun gorus disi sure", "s"), ("mesafe_ort_m", "ortalama uzaklik", "m"), ("mesafe_min_m", "en kucuk uzaklik", "m"),
                          ("mesafe_rmse_m", "uzakligin 6 m'ye gore RMSE'si", "m"), ("tamamlanan_oran", "tamamlanan oran", "oran"), ("canli_fps", "kare hizi", "Hz"),
                          ("tespit_orani", "tespit orani", "oran")):
        v = [r.get(alan) for r in S]; nn = sum(x is not None for x in v)
        if not nn: continue
        E(f"{alan}.medyan", ad_ + " (medyan)", med(v), br, nn, f"alan {alan}, medyan")
        if alan != "canli_fps": E(f"{alan}.ortalama", ad_ + " (ortalama)", ort(v), br, nn, f"alan {alan}, ortalama")
    v = [r.get("kestirim_rmse_m") for r in S if r["basari"]]; nn = sum(x is not None for x in v)
    if nn: E("kestirim_rmse_m.medyan_basarili", "kestirim 3B RMSE (basarili kosularin medyani)", med(v), "m", nn, "alan kestirim_rmse_m, basari=True satirlar")
    return S


def kirilim(on, kol, Gk, sec, veri_seti, dosya, statu, bulgu, kume_ad, aile_duzey=False, uyari=None):
    y = AD.get(kol, kol); P = [p for p in Gk if sec(p)]
    for anahtar, f, ad_ in (("aile", aile, "aile"), ("duzey", duzey, "duzey")) + ((("ailexduzey", lambda p: aile(p) + "_" + duzey(p), "aile x duzey"),) if aile_duzey else ()):
        for g in sorted({f(p) for p in P}):
            pp = [p for p in P if f(p) == g]
            ek(f"{on}.{kol}.{anahtar}.{g}", f"basari, {ad_} {g}", y, veri_seti, sum(bool(Gk[p]["basari"]) for p in pp), "adet", len(pp), dosya,
               f"kol '{kol}', kume {kume_ad}, {ad_} = {g}; alan basari", statu, bulgu, uyari)


def cift(on, a, b, Ga, Gb, sec, veri_seti, dosya, statu, bulgu, kume_ad, uyari=None, payda_hepsi=None):
    """eslesmis kesin McNemar: a x b."""
    if payda_hepsi is None: P = sorted(p for p in set(Ga) & set(Gb) if sec(p))
    else: P = sorted(p for p in payda_hepsi if sec(p))
    if not P: return
    xa = [bool(Ga.get(p, {}).get("basari")) for p in P]; xb = [bool(Gb.get(p, {}).get("basari")) for p in P]
    ya = sum(i and not j for i, j in zip(xa, xb)); yb = sum(j and not i for i, j in zip(xa, xb))
    y = f"{AD.get(a, a)} x {AD.get(b, b)}"; k0 = f"eslesmis hucreler: kol '{a}' x '{b}', kume {kume_ad}; alan basari"
    for an, m, d, br in (("n", "eslesmis hucre sayisi", len(P), "adet"), ("a", f"basari ({a})", sum(xa), "adet"), ("b", f"basari ({b})", sum(xb), "adet"),
                         ("yalniz_a", f"yalniz {a} basarili", ya, "adet"), ("yalniz_b", f"yalniz {b} basarili", yb, "adet"),
                         ("p", "iki yonlu kesin McNemar p", mcnemar(ya, yb), "p")):
        ek(f"{on}.{a}__{b}.{an}", m, y, veri_seti, d, br, len(P), dosya, k0, KES if an == "p" else statu, bulgu, uyari)


# =====================================================================================================================
HAM, G = yukle_sc(); HB, GB = yukle_bc()
T = "parkur_sonuclari/cs_parkur_v2/tum_olcut.json"; TB = "parkur_sonuclari/cs_parkur_bc/bc_olcut.json"
VS = "City Sample Small City, D1-D10 x L1-L4"
tum = lambda p: True; t12 = lambda p: tekrar(p) <= 2; t13 = lambda p: tekrar(p) <= 3
GEL = "200 hucrenin 16'si (D4/D7, tekrar 1-2) yamanin secildigi gelistirme kumesidir; yanliliksiz kanit ayrik kumedir (tekrar 3-5)."
SEC = "SECIM KUMESI: yama bu hucrelerde (D4/D7, tekrar 1-2) secildi; yanliliksiz kanit degildir."

# ---- 1. Ana karsilastirma: ayrik kume (tekrar 3-5) ve 200 hucre
for kol, bulgu, statu in (("yama-y7", "B22", ONK), ("hbb", "B22", ONK), ("et11", "B20/B22", ONK), ("etkahin11", "B20/B22", ONK), ("elastic", "B19/B20", ONK)):
    kol_ozet("sc.ayrik", kol, HAM[kol], G[kol], ayrik, VS + ", ayrik kume (tekrar 3-5)", T, statu, bulgu, "tekrar 3-5")
    kirilim("sc.ayrik", kol, G[kol], ayrik, VS + ", ayrik kume (tekrar 3-5)", T, statu, bulgu, "tekrar 3-5", aile_duzey=True)
for kol, bulgu, statu in (("yama-y7", "B29", KES), ("hbb", "B19/B20", ONK), ("et11", "B20", ONK), ("etkahin11", "B20", ONK), ("elastic", "B19", ONK),
                          ("obb", "B19/B24", ONK), ("poz_pnp", "B19/B24", ONK), ("hbb_kapi", "B19/B24", ONK)):
    u = GEL if kol == "yama-y7" else None
    kol_ozet("sc.tum", kol, HAM[kol], G[kol], tum, VS + ", 200 hucre (tekrar 1-5)", T, statu, bulgu, "tekrar 1-5", uyari=u)
    kirilim("sc.tum", kol, G[kol], tum, VS + ", 200 hucre (tekrar 1-5)", T, statu, bulgu, "tekrar 1-5", aile_duzey=True, uyari=u)
# Y7'nin gecerli oldugu hucrelerle sinirli (eslesmis) taban ve rakip ozetleri: akademik not B22 bu paydayi kullanir
for kol in ("hbb", "et11", "etkahin11"):
    Ge = {p: r for p, r in G[kol].items() if p in G["yama-y7"]}
    kol_ozet("sc.ayrik_es", kol, Ge, Ge, ayrik, VS + ", ayrik kume, Y7 ile ortak gecerli hucreler", T, ONK, "B22", "tekrar 3-5, yama-y7 gecerli hucreler")
    kirilim("sc.ayrik_es", kol, Ge, ayrik, VS + ", ayrik kume, Y7 ile ortak gecerli hucreler", T, ONK, "B22", "tekrar 3-5, yama-y7 gecerli hucreler")
# tekrar 1-2 (visPlanner, butce, Big City eslenigi icin ortak kume)
for kol, bulgu, statu in (("yama-y7", "B29/B34", KES), ("hbb", "B29", ONK), ("et11", "B29", ONK), ("etkahin11", "B31", ONK), ("visdis11", "B32", ONK), ("viskahin11", "B31", ONK),
                          ("hbb_n", "B29", ONK), ("yama-y7n", "B34", ONK)) + tuple((f"{o}{h}", bb, ONK) for h in (8, 5, 3) for o, bb in (("butce-hbb", "B29"), ("yama-y7b", "B34"), ("butce-et", "B29"))):
    u = "Tekrar 1-2 yama gelistirme kumesini (D4/D7) icerir." if kol.startswith("yama-y7") else None
    kol_ozet("sc.t12", kol, HAM[kol], G[kol], t12, VS + ", tekrar 1-2 (80 hucre)", T, statu, bulgu, "tekrar 1-2", uyari=u)
    kirilim("sc.t12", kol, G[kol], t12, VS + ", tekrar 1-2 (80 hucre)", T, statu, bulgu, "tekrar 1-2", uyari=u)

# ---- 2. Eslesmis McNemar (basari)
for a, b, bulgu in (("yama-y7", "et11", "B22"), ("yama-y7", "hbb", "B22"), ("yama-y7", "etkahin11", "B22"), ("hbb", "et11", "B22"), ("hbb", "etkahin11", "B22"), ("etkahin11", "et11", "B20")):
    cift("mc.ayrik", a, b, G[a], G[b], ayrik, VS + ", ayrik kume (tekrar 3-5)", T, ONK, bulgu, "tekrar 3-5")
for a, b, bulgu in (("yama-y7", "et11", "B29"), ("yama-y7", "hbb", "B29"), ("yama-y7", "etkahin11", "B29"), ("hbb", "et11", "B20/B24"), ("hbb", "etkahin11", "B20/B24"),
                    ("hbb", "elastic", "B24"), ("et11", "elastic", "B20"), ("hbb", "obb", "B24"), ("hbb", "poz_pnp", "B24"), ("hbb", "hbb_kapi", "B24"), ("etkahin11", "et11", "B20")):
    cift("mc.tum", a, b, G[a], G[b], tum, VS + ", 200 hucre (tekrar 1-5)", T, KES if a == "yama-y7" else ONK, bulgu, "tekrar 1-5", uyari=GEL if a == "yama-y7" else None)
for a, b, bulgu in (("yama-y7", "visdis11", "B32"), ("yama-y7", "viskahin11", "B31"), ("hbb", "visdis11", "B32"), ("hbb", "viskahin11", "B31"), ("hbb_n", "visdis11", "B32"), ("hbb_n", "viskahin11", "B31"),
                    ("et11", "visdis11", "B32"), ("et11", "viskahin11", "B31"), ("etkahin11", "visdis11", "B32"), ("etkahin11", "viskahin11", "B31"), ("viskahin11", "visdis11", "B32"),
                    ("yama-y7", "et11", "B29"), ("yama-y7", "hbb", "B29"),
                    # butce (B29)
                    ("hbb", "butce-hbb8", "B29"), ("hbb", "butce-hbb5", "B29"), ("hbb", "butce-hbb3", "B29"), ("et11", "butce-et8", "B29"), ("et11", "butce-et5", "B29"), ("et11", "butce-et3", "B29"),
                    ("butce-hbb8", "butce-et8", "B29"), ("butce-hbb5", "butce-et5", "B29"), ("butce-hbb3", "butce-et3", "B29"), ("hbb_n", "hbb", "B29"), ("hbb_n", "et11", "B29"),
                    # Y7 butce (B34)
                    ("yama-y7b8", "yama-y7", "B34"), ("yama-y7b5", "yama-y7", "B34"), ("yama-y7b3", "yama-y7", "B34"), ("yama-y7n", "yama-y7", "B34"),
                    ("yama-y7b8", "butce-hbb8", "B34"), ("yama-y7b5", "butce-hbb5", "B34"), ("yama-y7b3", "butce-hbb3", "B34"), ("yama-y7n", "hbb_n", "B34"),
                    ("yama-y7b8", "butce-et8", "B34"), ("yama-y7b5", "butce-et5", "B34"), ("yama-y7b3", "butce-et3", "B34"), ("yama-y7b8", "yama-y7b3", "B34")):
    cift("mc.t12", a, b, G[a], G[b], t12, VS + ", tekrar 1-2 (80 hucre)", T, ONK, bulgu, "tekrar 1-2")

# ---- 3. Y7 istatistigi (kesif, sonradan hesaplandi): istatistik_y7.json
IY = json.load(open(os.environ.get("IY_GIRDI") or os.path.join(WS, "evidence", "istatistik_y7.json")))
for kume, D in IY["kumeler"].items():
    for c, o in D.items():
        yy = f"{AD.get(o['kol_a'], o['kol_a'])} x {AD.get(o['kol_b'], o['kol_b'])}"; vs = ("City Sample Big City" if kume.startswith("bigcity") else VS) + f", kume {kume}"
        for m, v in o.items():
            if not isinstance(v, dict): continue
            for alan, d in v.items():
                if alan in ("iyi_yon", "not", "holm_aile_boyu"): continue
                ek(f"iy.{kume}.{c}.{m}.{alan}", f"{m}: {alan}", yy, vs, d, "p" if alan.endswith("_p") else "", o["n"], "evidence/istatistik_y7.json",
                   f"kumeler.{kume}.{c}.{m}.{alan} (betik evidence/scripts/istatistik_y7.py; girdi {T if not kume.startswith('bigcity') else TB})",
                   "kesif / sonradan hesaplandi (on kayitta yoktu)", "B22/B29/B35 eki")
# on kayitli istatistik (yamasiz taban): istatistik.json'dan dogrudan
IS = json.load(open(SON + "/cs_parkur_v2/istatistik.json"))
for c, o in IS["eslesmis"].items():
    a, b = c.split("__")
    for m, v in o.items():
        if not isinstance(v, dict): continue
        for alan, d in v.items():
            if alan in ("iyi_yon", "not") or isinstance(d, str): continue
            ek(f"is.{c}.{m}.{alan}", f"{m}: {alan}", f"{AD.get(a, a)} x {AD.get(b, b)}", VS + ", 200 hucre", d, "p" if alan.endswith("_p") else "", o["n"],
               "parkur_sonuclari/cs_parkur_v2/istatistik.json", f"eslesmis.{c}.{m}.{alan}", ONK + (" (McNemar ve Holm analiz sirasinda eklendi: kesif)" if ("mcnemar" in alan or "holm" in alan) else ""), "B24")
for k, v in IS["kirilma"].items():
    for D_, L in v.items():
        ek(f"is.kirilma.{k}.{D_}", "kirilma duzeyi (basari < %80 olan ilk duzey)", AD.get(k, k), VS + ", 200 hucre", L, "duzey", 5, "parkur_sonuclari/cs_parkur_v2/istatistik.json", f"kirilma.{k}.{D_}", ONK, "B24")
for D_, s in IS["aile_ici_hbb_et11"].items():
    for m in ("takip_orani_aralik_plan", "gorus_alani_plan"):
        for alan, d in s[m].items():
            ek(f"is.aile_ici.{D_}.{m}.{alan}", f"aile ici {m}: {alan}", "Yamasiz taban (HBB) x Elastic-Tracker 11 m/s", VS + f", aile {D_}", d, "p" if alan.endswith("_p") else "oran", s["n"],
               "parkur_sonuclari/cs_parkur_v2/istatistik.json", f"aile_ici_hbb_et11.{D_}.{m}.{alan}", ONK, "B24")

# ---- 4. Algi ablasyonu (yamasiz taban; tekrar 1-3) + dedektor basliklari
for kol in ("abl-stereo", "abl-mono", "hbb"):
    u = "Yalniz stereo kipi kendiliginden uc ayar degistirir (GM sigma 0,25 deg, NIS kapisi 25, q 2,0): tek degiskenli ablasyon degildir." if kol == "abl-stereo" else None
    kol_ozet("abl.t13", kol, HAM[kol], G[kol], t13, VS + ", tekrar 1-3 (120 hucre)", T, ONK, "B20/B24", "tekrar 1-3", uyari=u)
for a, b in (("hbb", "abl-stereo"), ("hbb", "abl-mono"), ("abl-stereo", "abl-mono")):
    cift("mc.t13", a, b, G[a], G[b], t13, VS + ", tekrar 1-3", T, ONK, "B20", "tekrar 1-3")
for kol in ("abl-stereo", "abl-mono"):   # eslesmis hucrelerde hbb'nin kestirim RMSE'si ile ayni tabanda
    P = sorted(p for p in set(G["hbb"]) & set(G[kol]) if G["hbb"][p]["basari"] and G[kol][p]["basari"])
    for k2 in ("hbb", kol):
        ek(f"abl.ortak_basarili.{kol}.{k2}.kestirim_rmse_medyan", "kestirim 3B RMSE medyani (iki kolun da basardigi hucreler)", AD[k2], VS + ", tekrar 1-3", med([G[k2][p].get("kestirim_rmse_m") for p in P]), "m", len(P), T,
           f"kol 'hbb' ve '{kol}' ikisi de basari=True olan hucreler; alan kestirim_rmse_m", KES, "B20")

# ---- 5. Yama bilesenleri (gelistirme kumesi = secim kumesi) ve yamanin bedeli
gel = lambda p: t12(p) and aile(p) in ("D4", "D7")
for kol in ("hbb", "yama-y1", "yama-y2", "yama-y3", "yama-y4", "yama-y5", "yama-y6", "yama-y7"):
    for D_ in ("D4", "D7"):
        f = lambda p, D_=D_: t12(p) and aile(p) == D_
        P = [p for p in G[kol] if f(p)]
        if not [p for p in HAM[kol] if f(p)]: continue
        ek(f"yama.gel.{kol}.{D_}.basari", f"basari, {D_}", AD[kol], VS + f", gelistirme kumesi ({D_}, tekrar 1-2)", sum(bool(G[kol][p]["basari"]) for p in P), "adet", len(P), T,
           f"kol '{kol}', aile {D_}, tekrar 1-2; alan basari", "kesif (secim kumesi)", "B21", SEC)
        ek(f"yama.gel.{kol}.{D_}.gorus", f"goruste tutma ortalamasi, {D_}", AD[kol], VS + f", gelistirme kumesi ({D_}, tekrar 1-2)", ort([G[kol][p]["gorus_alani_plan"] for p in P]), "oran", len(P), T,
           f"kol '{kol}', aile {D_}, tekrar 1-2; alan gorus_alani_plan", "kesif (secim kumesi)", "B21", SEC)
        v = [G[kol][p].get("kestirim_rmse_m") for p in P if G[kol][p]["basari"]]
        if any(x is not None for x in v):
            ek(f"yama.gel.{kol}.{D_}.kestirim_rmse_min", f"kestirim RMSE en kucuk (basarili), {D_}", AD[kol], VS + f", gelistirme kumesi ({D_})", min(x for x in v if x is not None), "m", len(v), T, f"kol '{kol}', aile {D_}, tekrar 1-2, basari=True; alan kestirim_rmse_m", "kesif (secim kumesi)", "B21", SEC)
            ek(f"yama.gel.{kol}.{D_}.kestirim_rmse_max", f"kestirim RMSE en buyuk (basarili), {D_}", AD[kol], VS + f", gelistirme kumesi ({D_})", max(x for x in v if x is not None), "m", len(v), T, f"kol '{kol}', aile {D_}, tekrar 1-2, basari=True; alan kestirim_rmse_m", "kesif (secim kumesi)", "B21", SEC)
# bedel: iki kolun da basardigi hucreler (ayrik ve 200)
for kume, sec_, vs in (("ayrik", ayrik, "ayrik kume (tekrar 3-5)"), ("tum", tum, "200 hucre")):
    P = sorted(p for p in set(G["hbb"]) & set(G["yama-y7"]) if sec_(p) and G["hbb"][p]["basari"] and G["yama-y7"][p]["basari"])
    ek(f"bedel.{kume}.n", "iki kolun da basardigi hucre sayisi", "Y7 x yamasiz", VS + ", " + vs, len(P), "adet", len([p for p in set(G['hbb']) & set(G['yama-y7']) if sec_(p)]), T, "kol 'hbb' ve 'yama-y7' ikisi de basari=True", KES, "B29 eki (kullanici karari 6 Aralik)")
    for alan, ad_, br in (("takip_orani_aralik_plan", "aralikta tutma", "oran"), ("gorus_alani_plan", "goruste tutma", "oran"), ("takip_orani_aralik", "aralikta tutma (kosu suresine gore, plansiz)", "oran"),
                          ("gorus_alani_orani", "goruste tutma (kosu suresine gore, plansiz)", "oran"), ("mesafe_ort_m", "ortalama uzaklik", "m"),
                          ("mesafe_rmse_m", "uzaklik RMSE (6 m'ye gore)", "m"), ("mesafe_min_m", "en kucuk uzaklik", "m"), ("kestirim_rmse_m", "kestirim 3B RMSE", "m")):
        for kol in ("hbb", "yama-y7"):
            v = [G[kol][p].get(alan) for p in P]
            ek(f"bedel.{kume}.{kol}.{alan}.ortalama", ad_ + " (ortalama; iki kolun da basardigi hucreler)", AD[kol], VS + ", " + vs, ort(v), br, len(P), T, f"kol '{kol}', ikisi de basarili hucreler; alan {alan}", KES, "B29 eki")
            ek(f"bedel.{kume}.{kol}.{alan}.medyan", ad_ + " (medyan; iki kolun da basardigi hucreler)", AD[kol], VS + ", " + vs, med(v), br, len(P), T, f"kol '{kol}', ikisi de basarili hucreler; alan {alan}", KES, "B29 eki")
        ek(f"bedel.{kume}.y7_kotu.{alan}", f"{ad_}: Y7'nin daha kucuk oldugu hucre sayisi", "Y7 x yamasiz", VS + ", " + vs, sum(1 for p in P if (G['yama-y7'][p].get(alan) or 0) < (G['hbb'][p].get(alan) or 0)), "adet", len(P), T, f"ikisi de basarili hucreler; alan {alan}", KES, "B29 eki")
    Y = sorted(p for p in set(G["hbb"]) & set(G["yama-y7"]) if sec_(p) and G["hbb"][p]["basari"] and not G["yama-y7"][p]["basari"])
    ek(f"bedel.{kume}.yalniz_yamasiz_hucreler", "yalniz yamasizin basardigi hucreler", "Y7 x yamasiz", VS + ", " + vs, " ".join(p.replace("cs2_", "") for p in Y), "liste", len(Y), T, "hbb basari=True, yama-y7 basari=False", KES, "B29 eki")

# ---- 6. Bilesen sure dokumu (B30)
PR = sorted(glob.glob(SON + "/*_GECERSIZ-profil/pipeline_profile.json")); V = collections.defaultdict(list)
for p in PR:
    j = json.load(open(p))["groups_by_camera_count"]; g = j["1"]["metrics"]
    for m in ("period_ms", "frame_ms", "detection_ms"): V[m].append(g[m]["median"])
    V["capture_ms"].append(j["capture_thread"]["2"]["median"])
for m, ad_ in (("period_ms", "kare periyodu"), ("capture_ms", "goruntu alma is parcacigi (iki kamera)"), ("frame_ms", "algoritma karesi"), ("detection_ms", "tespit")):
    ek(f"sure.{m}", ad_ + " (10 kosu medyanlarinin medyani)", AD["hbb"], VS + ", her aileden L2 t1 (10 kosu)", round(st.median(V[m]), 1), "ms", len(V[m]),
       "parkur_sonuclari/*_GECERSIZ-profil/pipeline_profile.json", f"groups_by_camera_count.{'capture_thread.2' if m == 'capture_ms' else '1.metrics.' + m}.median", ONK, "B30")
ek("sure.kalan_ms", "algoritma karesi - tespit (stereo + suzgec + diger)", AD["hbb"], VS + ", 10 kosu", round(st.median(V["frame_ms"]) - st.median(V["detection_ms"]), 1), "ms", 10,
   "parkur_sonuclari/*_GECERSIZ-profil/pipeline_profile.json", "turetilmis: medyan(frame_ms) - medyan(detection_ms)", ONK, "B30")
ek("sure.goruntu_alma_payi", "goruntu alma / kare periyodu", AD["hbb"], VS + ", 10 kosu", round(100 * st.median(V["capture_ms"]) / st.median(V["period_ms"]), 1), "%", 10,
   "parkur_sonuclari/*_GECERSIZ-profil/pipeline_profile.json", "turetilmis: medyan(capture) / medyan(period)", ONK, "B30")

# ---- 7. Big City (B35): iki payda
VB = "City Sample Big City, D1-D10 x L1-L4, tekrar 1-2 (80 hucre)"
for kol in ("yama-y7", "hbb", "et11"):
    kol_ozet("bc", kol, HB[kol], GB[kol], tum, VB, TB, ONK, "B35", "80 hucre")
    kirilim("bc", kol, GB[kol], tum, VB, TB, ONK, "B35", "80 hucre")
    for D_ in sorted({aile(p) for p in HB[kol]}):
        ek(f"bc.{kol}.aile80.{D_}", f"basari, aile {D_} (baslamayan = basarisiz)", AD[kol], VB, sum(bool(GB[kol].get(p, {}).get("basari")) for p in HB[kol] if aile(p) == D_), "adet", sum(aile(p) == D_ for p in HB[kol]), TB, f"kol '{kol}', aile {D_}; payda kosulan hucre", ONK, "B35")
    for L in ("L1", "L2", "L3", "L4"):
        ek(f"bc.{kol}.duzey80.{L}", f"basari, duzey {L} (baslamayan = basarisiz)", AD[kol], VB, sum(bool(GB[kol].get(p, {}).get("basari")) for p in HB[kol] if duzey(p) == L), "adet", sum(duzey(p) == L for p in HB[kol]), TB, f"kol '{kol}', duzey {L}; payda kosulan hucre", ONK, "B35")
    ek(f"bc.{kol}.baslamayan_hucreler", "baslamayan hucreler", AD[kol], VB, " ".join(sorted(p.replace("bc2_", "") for p in HB[kol] if HB[kol][p].get("hata"))), "liste", 80, TB, "alan hata dolu satirlar", ONK, "B35")
for a, b in (("yama-y7", "et11"), ("yama-y7", "hbb"), ("hbb", "et11")):
    cift("mc.bc_gecerli", a, b, GB[a], GB[b], tum, VB + ", ikisi de gecerli", TB, ONK, "B35", "ortak gecerli hucre")
    cift("mc.bc_80", a, b, GB[a], GB[b], tum, VB + ", baslamayan = basarisiz", TB, ONK, "B35", "80 hucre (baslamayan = basarisiz)", payda_hepsi=set(HB[a]) | set(HB[b]))
# Small City ayni hucreler (v2_kaynak eslemesi)
BJ = json.load(open(PARKUR_BC))["parkurlar"]
for kol in ("yama-y7", "hbb", "et11"):
    es = [(p, BJ[p]["v2_kaynak"]) for p in HB[kol] if BJ[p]["v2_kaynak"] in G[kol]]
    ek(f"bc.sc_eslenik.{kol}.basari", "Small City'de ayni rotalarda basari", AD[kol], VS + ", Big City'ye tasinan 80 hucrenin kaynagi", sum(bool(G[kol][q]["basari"]) for _, q in es), "adet", len(es), T, f"cs_parkurlar_bc.json v2_kaynak eslemesi; kol '{kol}'", ONK, "B35")
    for alan in ("tespit_orani", "canli_fps"):
        ek(f"bc.sc_eslenik.{kol}.{alan}.medyan", f"Small City'de ayni rotalarda {alan} medyani", AD[kol], VS + ", Big City'ye tasinan hucrelerin kaynagi", med([G[kol][q].get(alan) for _, q in es]), "oran" if alan == "tespit_orani" else "Hz", len(es), T, f"v2_kaynak eslemesi; kol '{kol}'; alan {alan}", ONK, "B35")

# ---- 8. ADPD
def adpd(f): return json.load(open(os.path.join(ADPD, f)))
VA = "ADPD (gercek goruntu, sabit stereo kamera, cevrimdisi)"
for b in ("test", "val"):
    for durum, dosya, statu, bulgu in (("egitimsiz", f"dedektor_egitimsiz_{b}.json", ONK, "B23"), ("inceayar", f"dedektor_inceayar_{b}.json", ONK, "B23")):
        j = adpd(dosya)
        for alan, br in (("goruntu", "adet"), ("gt", "adet"), ("ap50", "AP50"), ("geri_cagirma_conf025", "oran"), ("kesinlik_conf025", "oran"), ("kutusuz_goruntu_conf025", "adet"), ("medyan_iou", "IoU")):
            ek(f"adpd.dedektor.{durum}.{b}.{alan}", f"dedektor aktarimi: {alan}", "HBB dedektor (sentetik egitim)" if durum == "egitimsiz" else "HBB dedektor (ADPD'de ince ayarli)", VA + f", {b}", j.get(alan), br, j.get("gt"), "adpd/islem/" + dosya, alan, statu, bulgu)
    for tur, dosya, statu, bulgu in (("oldugu_gibi", f"kestirim_{b}_oldugu_gibi.json", ONK, "B23/B33"), ("bh", f"kestirim_{b}_bh.json", "kesif (beklentiler sonuctan once yazildi)", "B36"), ("d0", f"kestirim_{b}_d0.json", KES, "B23")):
        j = adpd(dosya)
        ek(f"adpd.{tur}.{b}.dizi_sayisi", "dizi sayisi", "-", VA + f", {b}", len(j["dizi"]), "adet", None, "adpd/islem/" + dosya, "dizi anahtar sayisi", statu, bulgu)
        ek(f"adpd.{tur}.{b}.d0_px", "uygulanan sabit kayiklik duzeltmesi", "-", VA + f", {b}", j["d0_px"], "px", None, "adpd/islem/" + dosya, "d0_px", statu, bulgu)
        for kol, v in j["toplam"].items():
            for alan, br in (("n", "kare"), ("kapsama", "oran"), ("rmse3d_m", "m"), ("medyan3d_m", "m"), ("menzil_hata_yuzde_medyan", "%")):
                ek(f"adpd.{tur}.{b}.{kol}.{alan}", f"3B kestirim: {alan}", kol, VA + f", {b}, kalibrasyon: {tur}", v[alan], br, v["n"], "adpd/islem/" + dosya, f"toplam.{kol}.{alan}", statu, bulgu)
            ek(f"adpd.{tur}.{b}.{kol}.yanlilik_z_m", "derinlik (Z) yanliligi", kol, VA + f", {b}, kalibrasyon: {tur}", v["yanlilik_xyz_m"][2] if kol.endswith("ham") else v["yanlilik_xyz_m"][0], "m", v["n"], "adpd/islem/" + dosya,
               f"toplam.{kol}.yanlilik_xyz_m[{2 if kol.endswith('ham') else 0}] (ham kollar kamera ekseni Z; suzgec kollari govde ekseni x)", statu, bulgu)
    j = adpd("kestirim_dizi_ici_d0_kesif.json")[b]
    for alan in ("n", "stereo_rmse3d_m", "mono_ayni_kareler_rmse3d_m"):
        ek(f"adpd.dizi_ici.{b}.{alan}", f"dizi ici kalibrasyon (yer dogrusu kullanir, ust sinir): {alan}", "stereo (dizi ici d0)", VA + f", {b}", j[alan], "kare" if alan == "n" else "m", j["n"], "adpd/islem/kestirim_dizi_ici_d0_kesif.json", f"{b}.{alan}", KES, "B23")
RJ = adpd("rakip_R1R3.json"); R2 = adpd("rakip_R2_g3.json"); RG1 = adpd("rakip_R1R3_g1.json")
for rk, v in RJ["rakip"].items():
    for b in ("test", "val", "varsayilan_test"):
        ek(f"adpd.rakip.{rk}.{b}.rmse3d_m", "3B RMSE", rk + (" (R2: ikinci izgara)" if rk.startswith("R2") else ""), VA + f", {b}", v[b]["rmse3d_m"], "m", v[b]["n"], "adpd/islem/rakip_R1R3.json", f"rakip.{rk}.{b}.rmse3d_m", ONK, "B33")
        ek(f"adpd.rakip.{rk}.{b}.kapsama", "kapsama", rk, VA + f", {b}", v[b]["kapsama"], "oran", v[b]["n"], "adpd/islem/rakip_R1R3.json", f"rakip.{rk}.{b}.kapsama", ONK, "B33")
for b in ("test", "val"):
    ek(f"adpd.rakip.R2_g3.{b}.rmse3d_m", "3B RMSE", "R2_ning2024 (ucuncu izgara, secilen)", VA + f", {b}", R2[b]["rmse3d_m"], "m", R2[b]["n"], "adpd/islem/rakip_R2_g3.json", f"{b}.rmse3d_m", "on kayitli (izgara genisletmesi kesif)", "B33",
       "R2'nin secilen ilk boy tahmini l0 = 0,2 m gercek boya (0,182 m) yakin: boy sizintisi; boyu bilinmeyen hedef iddiasini sinamaz.")
    ek(f"adpd.rakip.R2_g1.{b}.rmse3d_m", "3B RMSE", "R2_ning2024 (ilk izgara)", VA + f", {b}", RG1["rakip"]["R2_ning2024"][b]["rmse3d_m"], "m", RG1["rakip"]["R2_ning2024"][b]["n"], "adpd/islem/rakip_R1R3_g1.json", f"rakip.R2_ning2024.{b}.rmse3d_m", ONK, "B33")
ek("adpd.rakip.R2_g3.l0", "R2 secilen ilk boy tahmini", "R2_ning2024", VA, R2["secilen"]["l0"], "m", None, "adpd/islem/rakip_R2_g3.json", "secilen.l0", ONK, "B33")
ek("adpd.W_egitim_m", "hedef boyu (egitim dizilerinden)", "-", VA, RJ["W_egitim_m"], "m", adpd("kestirim_test_oldugu_gibi.json")["W_egitim_n"], "adpd/islem/rakip_R1R3.json", "W_egitim_m", ONK, "B23")
EO = adpd("etiket_ozet.json")
for b in ("train", "val", "test"):
    ek(f"adpd.veri.{b}.dizi", "dizi sayisi", "-", VA + f", {b}", EO["bolme"][b]["dizi"], "adet", None, "adpd/islem/etiket_ozet.json", f"bolme.{b}.dizi", ONK, "B17")
    ek(f"adpd.veri.{b}.kare", "stereo cift sayisi", "-", VA + f", {b}", EO["bolme"][b]["kare"], "adet", None, "adpd/islem/etiket_ozet.json", f"bolme.{b}.kare", ONK, "B17")
    ek(f"adpd.veri.{b}.menzil_min", "en kucuk menzil", "-", VA + f", {b}", EO["bolme"][b]["menzil_m"][0], "m", None, "adpd/islem/etiket_ozet.json", f"bolme.{b}.menzil_m[0]", ONK, "B17")
    ek(f"adpd.veri.{b}.menzil_max", "en buyuk menzil", "-", VA + f", {b}", EO["bolme"][b]["menzil_m"][-1], "m", None, "adpd/islem/etiket_ozet.json", f"bolme.{b}.menzil_m[-1]", ONK, "B17")
# kayma - arka plan iliskisi: dizi basina yer dogrulu kayma (kareler/*.csv: medyan(disp - f*b/gt_Z)) x arka plan kaymasi
AKJ = adpd("arkaplan_kayma.json"); AK = AKJ["diziler"]; REF = AKJ["ref"]; UY = adpd("arkaplan_kayma_uyum.json"); KJ = adpd("kestirim_test_oldugu_gibi.json"); fb = KJ["f_px"] * KJ["taban_m"]
SAT = []
for ad_, v in sorted(AK.items()):
    yol = os.path.join(ADPD, "kareler", ad_ + ".csv")
    if not os.path.exists(yol) or v["kayma_px"] is None: continue
    d = [float(r["disp"]) - fb / float(r["gt_Z"]) for r in csv.DictReader(open(yol)) if r["disp"] not in ("", "nan") and r["gt_Z"] not in ("", "nan") and float(r["gt_Z"]) > 0 and np.isfinite(float(r["disp"]))]
    if d: SAT.append((ad_, v["kayma_px"], float(np.median(d)), v["ortak"], len(d)))
x = np.array([s[1] for s in SAT]); y = np.array([s[2] for s in SAT]); tr = np.array([s[0].startswith("train") for s in SAT])
ek("adpd.kayma.referans_dizi", "referans dizi (en erken kayit)", "-", VA, REF, "ad", None, "adpd/islem/arkaplan_kayma.json", "ref", KES, "B36")
ek("adpd.kayma.dizi_sayisi", "kayma analizi dizi sayisi", "-", VA, len(SAT), "adet", len(AK), "adpd/islem/arkaplan_kayma.json + kareler/*.csv", "kayma_px ve kare CSV'si olan diziler", KES, "B36")
ek("adpd.kayma.pearson_r", "arka plan kaymasi x yer dogrulu kayiklik kaymasi, Pearson r", "-", VA + ", 41 dizi", round(float(np.corrcoef(x, y)[0, 1]), 4), "r", len(SAT), "adpd/islem/arkaplan_kayma.json + kareler/*.csv",
   "x = diziler.<ad>.kayma_px; y = medyan(disp - f*b/gt_Z) (sutunlar disp, gt_Z; f_px ve taban_m kestirim_test_oldugu_gibi.json)", KES, "B36")
eg, ks = np.polyfit(x[tr], y[tr], 1); art = y[tr] - (eg * x[tr] + ks)
ek("adpd.kayma.egim_yeniden", "dogrusal uyum egimi (29 egitim dizisi; yeniden hesap)", "-", VA, round(float(eg), 4), "px/px", int(tr.sum()), "adpd/islem/arkaplan_kayma.json + kareler/train_*.csv", "np.polyfit(kayma_px, yer dogrulu kayma)", KES, "B36")
ek("adpd.kayma.kesim_yeniden", "dogrusal uyum kesimi (yeniden hesap)", "-", VA, round(float(ks), 4), "px", int(tr.sum()), "adpd/islem/arkaplan_kayma.json + kareler/train_*.csv", "np.polyfit", KES, "B36")
ek("adpd.kayma.artik_std_yeniden", "uyum artik standart sapmasi (yeniden hesap)", "-", VA, round(float(art.std(ddof=0)), 4), "px", int(tr.sum()), "adpd/islem/arkaplan_kayma.json + kareler/train_*.csv", "std(y - uyum)", KES, "B36")
ek("adpd.kayma.egim", "dogrusal uyum egimi (kayitli)", "-", VA, round(UY["egim"], 4), "px/px", UY["n"], "adpd/islem/arkaplan_kayma_uyum.json", "egim", KES, "B36")
ek("adpd.kayma.kesim", "dogrusal uyum kesimi (kayitli)", "-", VA, round(UY["kesim"], 4), "px", UY["n"], "adpd/islem/arkaplan_kayma_uyum.json", "kesim", KES, "B36")
ek("adpd.kayma.ortak_min", "dizi basina ortak arka plan noktasi (en az)", "-", VA, int(min(s[3] for s in SAT if s[0] != REF)), "adet", len(SAT) - 1, "adpd/islem/arkaplan_kayma.json", "diziler.*.ortak (referans dizi haric)", KES, "B36")
ek("adpd.kayma.ortak_max", "dizi basina ortak arka plan noktasi (en cok)", "-", VA, int(max(s[3] for s in SAT if s[0] != REF)), "adet", len(SAT) - 1, "adpd/islem/arkaplan_kayma.json", "diziler.*.ortak (referans dizi haric)", KES, "B36")
ek("adpd.kayma.gt_min_px", "yer dogrulu kayiklik kaymasi (en kucuk)", "-", VA, round(float(y.min()), 2), "px", len(SAT), "adpd/islem/kareler/*.csv", "medyan(disp - f*b/gt_Z)", KES, "B23/B36")
ek("adpd.kayma.gt_max_px", "yer dogrulu kayiklik kaymasi (en buyuk)", "-", VA, round(float(y.max()), 2), "px", len(SAT), "adpd/islem/kareler/*.csv", "medyan(disp - f*b/gt_Z)", KES, "B23/B36")
os.makedirs(os.path.join(BUILD, "figures_data"), exist_ok=True)
with open(os.path.join(BUILD, "figures_data", "adpd_kayma.dat"), "w") as fo:
    fo.write("# dizi arkaplan_kayma_px gt_kayma_px bolme(0=train,1=val,2=test) ortak_nokta kare\n")
    for s in SAT: fo.write(f"{s[0]} {s[1]:.4f} {s[2]:.4f} {0 if s[0].startswith('train') else 1 if s[0].startswith('val') else 2} {s[3]} {s[4]}\n")

# ---- 9. Tutmayan beklentiler (on kayit: $DVD_DATA/onetest_beklentiler.md; olculen = kanit kaydi)
TB_ = [("AW3 (kahin)", "Kahin hedefli Elastic D4/D7'de < %30 beklenmisti", ["sc.tum.etkahin11.aile.D4", "sc.tum.etkahin11.aile.D7"], "B20"),
       ("AW4 (mono)", "Yalniz mono yamasizdan >= 15 puan dusuk beklenmisti", ["mc.t13.hbb__abl-mono.a", "mc.t13.hbb__abl-mono.b", "mc.t13.hbb__abl-mono.n"], "B20"),
       ("melez > yalniz stereo (basari)", "Kapali dongude melezin yalniz stereodan anlamli iyi olmasi beklenmisti", ["mc.t13.hbb__abl-stereo.p"], "B20"),
       ("AZ3/AZ6", "Tek parametreli yamalarin (Y4 genis pay; Y6 10 m duragan uzaklik) D7'yi duzeltmesi beklenmisti", ["yama.gel.yama-y4.D7.basari", "yama.gel.yama-y6.D7.basari"], "B21"),
       ("AY3", "ADPD stereo test RMSE <= 0,10 m beklenmisti", ["adpd.oldugu_gibi.test.stereo_ham.rmse3d_m"], "B23"),
       ("AY4", "ADPD'de mono stereodan >= 2 kat kotu beklenmisti", ["adpd.oldugu_gibi.test.mono_ham.rmse3d_m", "adpd.oldugu_gibi.test.stereo_ham.rmse3d_m"], "B23"),
       ("AY3 (sabit duzeltme)", "Sabit kayiklik duzeltmesiyle <= 0,10 m beklenmisti", ["adpd.d0.test.stereo_ham.rmse3d_m"], "B23"),
       ("AR1/AR2", "Yamasiz tabanin D4'te L1-L2'de %100, kirilmanin L3-L4'te olmasi beklenmisti", ["sc.tum.hbb.ailexduzey.D4_L1", "sc.tum.hbb.ailexduzey.D4_L2", "is.kirilma.hbb.D4"], "B24"),
       ("BB1", "Yamasiz 3 Hz butcede <= 30/80 beklenmisti", ["sc.t12.butce-hbb3.basari", "sc.t12.butce-hbb3.gecerli"], "B29"),
       ("BB4", "Rakibin 8 Hz'de 22-30 basari vermesi beklenmisti", ["sc.t12.butce-et8.basari", "sc.t12.butce-et8.gecerli"], "B29"),
       ("BA3", "Kucuk dedektorun kapali dongude 10-25 puan dusuk olmasi beklenmisti", ["sc.t12.hbb_n.basari", "mc.t12.hbb_n__hbb.p"], "B29"),
       ("B30 goruntu alma payi", "Goruntu almanin kare periyodunun %40-60'i olmasi beklenmisti", ["sure.goruntu_alma_payi"], "B30"),
       ("AY6 (R1)", "ADPD'de melezin R1'den iyi olmasi beklenmisti (oldugu gibi kalibrasyon)", ["adpd.oldugu_gibi.test.melez_suzgec.rmse3d_m", "adpd.rakip.R1_vrba2020.test.rmse3d_m"], "B33"),
       ("AY6b", "R2'nin 0,5 m ustunde kalmasi beklenmisti", ["adpd.rakip.R2_g3.test.rmse3d_m", "adpd.rakip.R2_g3.val.rmse3d_m"], "B33"),
       ("BG1 (anlamlilik)", "Big City'de Y7 x yamasiz p < 0,05 beklenmisti", ["mc.bc_gecerli.yama-y7__hbb.p", "mc.bc_80.yama-y7__hbb.p"], "B35"),
       ("BG2 (/80 paydasi)", "Big City'de Y7 x Elastic p < 1e-6 beklenmisti (baslamayan = basarisiz paydasinda tutmadi)", ["mc.bc_80.yama-y7__et11.p", "mc.bc_gecerli.yama-y7__et11.p"], "B35"),
       ("yama: her olcutte iyi", "Yamanin aralikta tutmayi ve kestirim dogrulugunu bozmamasi beklenirdi (bedel)", ["sc.ayrik.hbb.takip_orani_aralik_plan.ortalama", "sc.ayrik.yama-y7.takip_orani_aralik_plan.ortalama", "sc.ayrik.hbb.kestirim_rmse_m.medyan_basarili", "sc.ayrik.yama-y7.kestirim_rmse_m.medyan_basarili"], "B22"),
       ("yama: kucuk dedektorle kazanc", "Yamanin kucuk dedektorle de kazanc getirmesi beklenirdi", ["mc.t12.yama-y7n__hbb_n.a", "mc.t12.yama-y7n__hbb_n.b", "mc.t12.yama-y7n__hbb_n.p"], "B34")]
tutmayan = []
for kim, bek, anahtarlar, bulgu in TB_:
    for a in anahtarlar: assert a in ANAHTAR, a
    tutmayan.append({"beklenti": kim, "aciklama": bek, "olculen_kanit_id": [ANAHTAR[a]["id"] for a in anahtarlar], "olculen": {a: ANAHTAR[a]["deger"] for a in anahtarlar},
                     "akademik_not_bulgu": bulgu, "beklenti_kaynagi": "$DVD_DATA/onetest_beklentiler.md (on kayit) ve akademik not"})

# ---- 10. Vitrin kayitlari (vitrin_sec.py ciktisi) birlestirilir
for dosya, vs_ek in (("vitrin.json", ""), ("vitrin_200.json", "")):
    yol = os.path.join(WS, "evidence", dosya)
    if os.path.exists(yol):
        for r in json.load(open(yol))["kayitlar"]:
            r = dict(r); r["anahtar"] = f"vitrin.{dosya}.{r['id']}"; r["statu"] = "kesif (manset secimi; vitrin_sec.py)"; r["akademik_not_bulgu"] = "B22/B29"; r["payda"] = None
            assert r["id"] not in {k["id"] for k in KAY}; KAY.append(r); ANAHTAR[r["anahtar"]] = r

# ---- 10b. Esleme tabani denetimi (SANITY I-eslestirme tabani): dort ana kolun HEPSINDE gecerli hucrelerde McNemar
_ANA = ["yama-y7", "hbb", "et11", "etkahin11"]
_KS = set.intersection(*[set(G[k]) for k in _ANA]); _ks = lambda p: ayrik(p) and p in _KS
for _b in ("et11", "hbb", "etkahin11"):
    cift("mc.ayrik_kesisim", "yama-y7", _b, G["yama-y7"], G[_b], _ks, VS + ", ayrik kume, dort ana kolun hepsinde gecerli hucreler", T, KES, "B22", "tekrar 3-5, dort kol kesisimi")
_KB = set.intersection(*[set(GB[k]) for k in ("yama-y7", "hbb", "et11")]); _kb = lambda p: p in _KB
for _a, _b in (("yama-y7", "et11"), ("yama-y7", "hbb"), ("hbb", "et11")):
    cift("mc.bc_kesisim", _a, _b, GB[_a], GB[_b], _kb, VB + ", uc kolun hepsinde gecerli hucreler", TB, KES, "B35", "uc kol kesisimi")

# ---- 11. Manset panelleri: secilen hucrelerde rakibin takip kaybi zamani ve plan suresi (tum_olcut.json satirindan)
_me = os.path.join(RES, "paper", "figures_data", "manset_etiket.json")
if os.path.exists(_me):
    _OL = {r["kosu"]: r for r in json.load(open(TUM))}
    for p in json.load(open(_me))["paneller"]:
        oe, oy = _OL[p["kosu_et"]], _OL[p["kosu_y7"]]; vs = f"Small City, hucre {p['hucre']} (ayrik kume)"
        ek(f"manset.{p['hucre']}.et11.takip_kaybi_t_s", "takip kaybi zamani", "Elastic-Tracker 11 m/s (ayni dedektor)", vs, round(float(oe["takip_kaybi_t_s"]), 2), "s", None,
           "parkur_sonuclari/cs_parkur_v2/tum_olcut.json", f"kosu={p['kosu_et']}; alan takip_kaybi_t_s (neden: {oe.get('takip_kaybi_neden')})", "kesif (manset hucresi)", "B22")
        ek(f"manset.{p['hucre']}.plan_s", "parkur plan suresi", "hedef rotasi", vs, round(float(oy["plan_s"]), 1), "s", None,
           "parkur_sonuclari/cs_parkur_v2/tum_olcut.json", f"kosu={p['kosu_y7']}; alan plan_s", "kesif (manset hucresi)", "B22")

# ---- 12. SANITY K1 ara katman (k1_ara_katman.py ciktisi; kosumsuz, sonradan hesaplandi). Yeni bolumler HEP sona eklenir (kimlikler kaymasin).
_k1 = os.path.join(WS, "evidence", "k1_ara_katman.json")
if os.path.exists(_k1):
    _O = json.load(open(_k1))["ozet"]; _vs = "Small City ayrik kume (tekrar 3-5), rakip kolu et11"; _st = "kesif / sonradan hesaplandi"
    _dk = "parkur_sonuclari/<kosu>/{dedektor_sure.csv,telemetry.csv,elastic_log.txt} (ozet: makale_workspace/dron_takip_tr/evidence/k1_ara_katman.json)"
    def _k(an, metrik, deger, birim, payda, konum, yontem="Elastic-Tracker 11 m/s (ayni dedektor)"):
        ek("k1." + an, metrik, yontem, _vs, deger, birim, payda, _dk, konum, _st, "B22 (SANITY K1)")
    _nK = _O["kayip_gorus_disi"]
    _k("hucre", "incelenen hucre", _O["verisi_tam"], "adet", _O["hucre"], "ozet.verisi_tam")
    _k("kayip_gorus_disi", "gorus disi nedenli takip kaybi", _nK, "adet", _O["verisi_tam"], "ozet.kayip_gorus_disi")
    for an, ad, pay in (("bulundu_tum", "dedektor bulma orani, tum kosu (hucre medyani)", "verisi_tam"), ("bulundu_tum_basarili", "dedektor bulma orani, basarili kosular (medyan)", "basarili"),
                        ("bulundu_tum_kayip", "dedektor bulma orani, kayipli kosular tum kosu (medyan)", "kayip_gorus_disi"), ("gorus_tum", "hedefin gorus alaninda oldugu ornek orani (medyan)", "verisi_tam"),
                        ("bulundu_kayba_kadar", "dedektor bulma orani, takip kaybina kadar (medyan)", "kayip_gorus_disi"), ("bulundu_cikisa_kadar", "dedektor bulma orani, gorus cikisina kadar (medyan)", "kayip_gorus_disi"),
                        ("bulundu_kayip_oncesi_2s", "dedektor bulma orani, takip kaybindan onceki 2 s (medyan)", "kayip_gorus_disi"),
                        ("bulundu_cikis_oncesi_2s", "dedektor bulma orani, gorus cikisindan onceki 2 s (medyan)", "kayip_gorus_disi"),
                        ("kenar_reddi_orani_kosu_basarili", "hedef suzgeci kenar reddi / bulunan kare, basarili kosular (medyan)", "basarili"),
                        ("kenar_reddi_orani_cikisa_kadar_kayip", "kenar reddi / bulunan kare, gorus cikisina kadar (medyan)", "kayip_gorus_disi"),
                        ("kenar_reddi_orani_cikis_oncesi_2s_kayip", "kenar reddi / bulunan kare, cikistan onceki 2 s (medyan)", "kayip_gorus_disi")):
        _k(an + ".medyan", ad, _O[an]["medyan"], "oran", _O[pay], f"ozet.{an}.medyan")
    for an, ad, br in (("cikis_eksi_son_tespit_s", "gorus cikisi - son tespit (medyan; + ise dedektor once birakti)", "s"), ("uzaklik_cikista_m", "gorus cikisinda takipci-hedef uzakligi (medyan)", "m"),
                       ("cikis_yukselis_deg", "gorus cikisinda kamera cercevesinde yukselis acisi (medyan; + asagi)", "derece"),
                       ("cikis_irtifa_farki_m", "gorus cikisinda takipcinin hedeften yuksekligi (medyan)", "m"),
                       ("irtifa_farki_medyan_m_basarili", "kosu boyu takipcinin hedeften yuksekligi, basarili kosular (medyan)", "m"),
                       ("irtifa_farki_medyan_m_kayip", "kosu boyu takipcinin hedeften yuksekligi, kayipli kosular (medyan)", "m")):
        _k(an + ".medyan", ad, _O[an]["medyan"], br, _O[an]["n"], f"ozet.{an}.medyan")
    for an, ad in (("dedektor_once_0p5s", "dedektorun hedefi gorus cikisindan > 0,5 s once biraktigi kosu"), ("es_zamanli", "son tespit ile gorus cikisi +-0,5 s icinde"),
                   ("gorus_cikisi_once_0p5s", "gorus cikisindan > 0,5 s sonra hala tespit olan kosu"), ("cikis_oncesi_2s_tespit_ge_0p8", "cikistan onceki 2 s'de bulma orani >= 0,8 olan kosu"),
                   ("cikis_oncesi_2s_tespit_lt_0p5", "cikistan onceki 2 s'de bulma orani < 0,5 olan kosu")):
        _k("sira." + an, ad, _O["sira"][an], "adet", _nK, f"ozet.sira.{an}")
    _k("kenar_reddi_cikis_oncesi_2s_ge_0p5", "cikistan onceki 2 s'de kenar reddi orani >= 0,5 olan kosu", _O["kenar_reddi_orani_cikis_oncesi_2s_ge_0p5"], "adet", _nK, "ozet.kenar_reddi_orani_cikis_oncesi_2s_ge_0p5")
    for q in ("dikey", "yatay", "ikisi"): _k("cikis_yonu." + q, f"gorus cikis yonu: {q}", _O["cikis_yonu"][q], "adet", _nK, f"ozet.cikis_yonu.{q}")
    _k("cikis_asagi_yonlu", "hedefin goruntunun alt kenarindan ciktigi kosu (yukselis > +27,75 derece)", _O["cikis_asagi_yonlu"], "adet", _nK, "ozet.cikis_asagi_yonlu")
    for q in ("hiz_reddi", "sifirlama", "suzgec_sessiz_s"):
        _k(f"olay_cikis_oncesi_2s.{q}.hucre", f"cikistan onceki 2 s'de '{q}' gorulen kosu", _O["olay_cikis_oncesi_2s"][q]["hucre_sayisi"], "adet", _nK, f"ozet.olay_cikis_oncesi_2s.{q}.hucre_sayisi")
    for kol, ad in (("et11", "Elastic-Tracker 11 m/s (ayni dedektor)"), ("etkahin11", "Elastic-Tracker (yer dogrusu hedef)"), ("yama-y7", "Onerilen (Y7, yamali)"), ("hbb", "Yamasiz taban")):
        _q = _O["kol_irtifa"][kol]
        _k(f"kol_irtifa.{kol}.medyan", "kosu boyu takipcinin hedeften yuksekligi (hucre medyanlarinin medyani)", _q["irtifa_farki_medyan_m"]["medyan"], "m", _q["irtifa_farki_medyan_m"]["n"], f"ozet.kol_irtifa.{kol}.irtifa_farki_medyan_m.medyan", yontem=ad)
        _k(f"kol_yukselis.{kol}.medyan", "kosu boyu kamera cercevesinde yukselis acisi (hucre medyanlarinin medyani)", _q["yukselis_medyan_deg"]["medyan"], "derece", _q["yukselis_medyan_deg"]["n"], f"ozet.kol_irtifa.{kol}.yukselis_medyan_deg.medyan", yontem=ad)
    for an in ("y7_tespit_orani", "y7_telemetri_detected"):
        _k(an + ".medyan", "onerilen yontemde tespit orani, ayni hucreler (medyan)", _O[an]["medyan"], "oran", _O[an]["n"], f"ozet.{an}.medyan", yontem="Onerilen (Y7, yamali)")

# ---- 13. Ek kollar (ek_kollar_topla.py ciktisi; kosular bittikce yeniden uretilir). Veri yoksa bolum atlanir.
_ekf = os.environ.get("EK_KOLLAR_JSON") or os.path.join(WS, "evidence", "ek_kollar_olcut.json")
if os.path.exists(_ekf) and json.load(open(_ekf)).get("satirlar"):
    import collections as _c
    _HE = _c.defaultdict(dict); _GE = _c.defaultdict(dict)
    for _r in json.load(open(_ekf))["satirlar"]:
        _HE[_r["ek_kol"]][_r["parkur"]] = _r
        if gecerli(_r): _GE[_r["ek_kol"]][_r["parkur"]] = _r
    # tamlik kapisi: bir kol, beklenen hucre sayisina ulasmadan deftere girmez (yarim kol tabloya sizmasin). Ara bakis icin EK_KISMI=1.
    _BEK = {"yama-y7xnis": 36, "yama-y7xmono": 36, "yama-y7xd0": 36, "yama-y7xslew": 36, "yama-y7abls": 80, "yama-y7ablm": 80, "bc-etkahin11": 80}
    for _k in list(_HE):
        if len(_HE[_k]) < _BEK.get(_k, 0) and os.environ.get("EK_KISMI") != "1":
            print(f"ek kol '{_k}': {len(_HE[_k])}/{_BEK[_k]} hucre; tamamlanmadigi icin deftere ALINMADI"); _HE.pop(_k); _GE.pop(_k, None)
    _DE = "makale_workspace/dron_takip_tr/evidence/ek_kollar_olcut.json (parkur_sistemi/cs_takip_olcut.py ile kosu dizinlerinden)"
    _BLG = "B38"; _ST = "on kayitli (ek deney T1-T3)"
    AD.update({"yama-y7xnis": "Y7, yenilik kapisi geri acik", "yama-y7xmono": "Y7, mono akla yatkinlik kapisi geri acik", "yama-y7xd0": "Y7, yavaslama uzakligi varsayilan",
               "yama-y7xslew": "Y7, hiz degisim siniri varsayilan", "yama-y7abls": "Y7, yalniz stereo", "yama-y7ablm": "Y7, stereo ilklendirmeli yalniz mono",
               "bc-etkahin11": "Elastic-Tracker 11 m/s (yer dogrusu hedef)"})
    # (a) yama bilesenleri: ayrik kume, D4 + D7 + D10 (36 hucre). Karsilastirma tabani: ayni hucrelerde Y7.
    _s36 = lambda p: ayrik(p) and aile(p) in ("D4", "D7", "D10"); _vs36 = VS + ", ayrik kume, D4 + D7 + D10 (36 hucre)"
    _xk = [k for k in ("yama-y7xnis", "yama-y7xmono", "yama-y7xd0", "yama-y7xslew") if _HE.get(k)]
    if _xk:
        kol_ozet("ek.ayrik36", "yama-y7", HAM["yama-y7"], G["yama-y7"], _s36, _vs36, T, ONK, "B22", "tekrar 3-5, D4/D7/D10"); kirilim("ek.ayrik36", "yama-y7", G["yama-y7"], _s36, _vs36, T, ONK, "B22", "tekrar 3-5, D4/D7/D10")
        for _k in _xk:
            kol_ozet("ek.ayrik36", _k, _HE[_k], _GE[_k], _s36, _vs36, _DE, _ST, _BLG, "tekrar 3-5, D4/D7/D10"); kirilim("ek.ayrik36", _k, _GE[_k], _s36, _vs36, _DE, _ST, _BLG, "tekrar 3-5, D4/D7/D10")
            cift("mc.ek_ayrik36", "yama-y7", _k, G["yama-y7"], _GE[_k], _s36, _vs36, _DE, _ST, _BLG, "tekrar 3-5, D4/D7/D10")
    # (b) ana surumde algi ablasyonu: tekrar 1-2 (80 hucre). Karsilastirma tabani: ayni hucrelerde Y7 (sc.t12.yama-y7.* zaten var).
    for _k in ("yama-y7abls", "yama-y7ablm"):
        if _HE.get(_k):
            kol_ozet("ek.t12", _k, _HE[_k], _GE[_k], t12, VS + ", tekrar 1-2 (80 hucre)", _DE, _ST, _BLG, "tekrar 1-2", uyari=GEL)
            cift("mc.ek_t12", "yama-y7", _k, G["yama-y7"], _GE[_k], t12, VS + ", tekrar 1-2 (80 hucre)", _DE, _ST, _BLG, "tekrar 1-2", uyari=GEL)
    if _HE.get("yama-y7abls") and _HE.get("yama-y7ablm"):
        cift("mc.ek_t12", "yama-y7abls", "yama-y7ablm", _GE["yama-y7abls"], _GE["yama-y7ablm"], t12, VS + ", tekrar 1-2 (80 hucre)", _DE, _ST, _BLG, "tekrar 1-2", uyari=GEL)
    # (c) Big City'de yer dogrusu hedefli Elastic-Tracker
    _k = "bc-etkahin11"
    if _HE.get(_k):
        kol_ozet("bc", _k, _HE[_k], _GE[_k], tum, VB, _DE, _ST, _BLG, "80 hucre"); kirilim("bc", _k, _GE[_k], tum, VB, _DE, _ST, _BLG, "80 hucre")
        for _a in ("yama-y7", "et11"):
            cift("mc.bc_gecerli", _a, _k, GB[_a], _GE[_k], tum, VB + ", ikisi de gecerli", _DE, _ST, _BLG, "ortak gecerli hucre")
            cift("mc.bc_80", _a, _k, GB[_a], _GE[_k], tum, VB + ", baslamayan = basarisiz", _DE, _ST, _BLG, "80 hucre (baslamayan = basarisiz)", payda_hepsi=set(HB[_a]) | set(_HE[_k]))

# ---- 14. Rakip denetimleri §BJ (bj_sonuc.py ciktisi): T5a kopru hiz kirpmasi 11 m/s, T5b rakip kestirim tanisi, T4 gosterim envanteri.
_bjf = os.path.join(WS, "evidence", "bj_sonuc.json")
if os.path.exists(_bjf):
    _BJ = json.load(open(_bjf))["sonuc"]; _DJ = "makale_workspace/dron_takip_tr/evidence/bj_sonuc.json (betik evidence/scripts/bj_sonuc.py)"
    _VJ = VS + ", D2 + D10, L4, tekrar 1-5 (10 hucre; hedef 11 m/s'ye cikiyor)"
    _ADJ = {"yama-y7": "Onerilen (Y7, yamali)", "hbb": "Onerilen (yamasiz)", "et11": "Elastic-Tracker 11 m/s + dedektor (kopru 10 m/s)", "et11v11": "Elastic-Tracker 11 m/s + dedektor (kopru 11 m/s)",
            "etkahin11": "Elastic-Tracker 11 m/s yer dogrusu hedef (kopru 10 m/s)", "etkahin11v11": "Elastic-Tracker 11 m/s yer dogrusu hedef (kopru 11 m/s)"}
    for _k, _v in _BJ["T5a"].items():
        if "_x_" in _k:
            for _a in ("n", "yalniz_a", "yalniz_b", "p"):
                ek(f"t5a.mc.{_k}.{_a}", f"eslesmis McNemar {_a}", _k, _VJ, _v[_a], "p" if _a == "p" else "adet", _v["n"], _DJ, f"sonuc.T5a.{_k}.{_a}", ONK + " (BJ)", "B39")
        else:
            ek(f"t5a.{_k}.basari", "basari (hucre)", _ADJ[_k], _VJ, _v["basari"], "adet", _v["gecerli"], _DJ, f"sonuc.T5a.{_k}.basari", ONK + " (BJ)", "B39")
    for _p, _v in _BJ["T5b"].items():
        for _a, _d in _v.items():
            if isinstance(_d, (int, float)) and not isinstance(_d, bool):
                ek(f"t5b.{_p}.{_a}", f"rakip tani: {_a}", "Elastic-Tracker 11 m/s + dedektor (tani tekrari, kopru 10 m/s)", VS + f", {_p} (tani tekrari, tabloya girmez)", _d,
                   "s" if _a.endswith(("_s", "_t")) or "yas" in _a else "m" if _a not in ("satir",) else "adet", None, _DJ, f"sonuc.T5b.{_p}.{_a}", KES, "B39")
            elif isinstance(_d, bool):
                ek(f"t5b.{_p}.{_a}", f"rakip tani: {_a}", "Elastic-Tracker 11 m/s + dedektor (tani tekrari)", VS + f", {_p}", int(_d), "0/1", None, _DJ, f"sonuc.T5b.{_p}.{_a}", KES, "B39")
    for _p, _v in _BJ["T4"].items():
        for _k, _d in _v.items():
            ek(f"t4.{_p}.{_k}.kare", "gosterim kamera kare sayisi", _k, VS + f", {_p} (gosterim tekrari)", _d["kare"], "adet", None, _DJ, f"sonuc.T4.{_p}.{_k}.kare", KES, "B39")
            if _d.get("basari") is not None:
                ek(f"t4.{_p}.{_k}.basari", "gosterim tekrari basari", _k, VS + f", {_p} (gosterim tekrari)", int(bool(_d["basari"])), "0/1", None, _DJ, f"sonuc.T4.{_p}.{_k}.basari", KES, "B39")

# ---- 15. (sona eklenir; kimlikler kaymasin) T5a basarisizlik nedenleri
if os.path.exists(_bjf):
    for _k, _v in _BJ["T5a"].items():
        if "_x_" in _k: continue
        for _n, _c in sorted(_v.get("basarisizlik", {}).items()):
            ek(f"t5a.{_k}.basarisizlik.{_n}", f"basarisizlik nedeni: {_n} (hucre)", _ADJ[_k], _VJ, _c, "adet", _v["gecerli"] - _v["basari"], _DJ, f"sonuc.T5a.{_k}.basarisizlik.{_n}", ONK + " (BJ)", "B39")

# ---- 16. (sona eklenir; kimlikler kaymasin) Hakem tur 1 kosumsuz analizleri E0 (e0_analiz.py ciktisi) + ablasyon Holm duzeltmesi
_e0f = os.path.join(WS, "evidence", "e0_sonuc.json")
if os.path.exists(_e0f):
    _E0 = json.load(open(_e0f)); _DE0 = "makale_workspace/dron_takip_tr/evidence/e0_sonuc.json (betik evidence/scripts/e0_analiz.py)"; _KE0 = KES + " (E0, sonradan hesaplandi)"
    _A1 = _E0["A1_B1_algi_ablasyonu_sayaclar"]; _h = _A1["small_city_t1-2"]["hbb"]
    for _m in ("nis_ret_orani_stereo", "nis_ret_orani_mono", "mono_akla_yatkinlik_ret_orani"):
        ek(f"e0.b1.t12.hbb.{_m}.medyan", f"{_m} (kosu basina oran, medyan)", AD["hbb"], VS + ", tekrar 1-2 (kosu dizini olanlar)", _h[_m]["medyan"], "oran", _h[_m]["n"], _DE0, f"A1_B1_algi_ablasyonu_sayaclar.small_city_t1-2.hbb.{_m}.medyan", _KE0, "B40")
    ek("e0.b1.t12.hbb.dizini_olmayan", "kosu dizini silinmis hucre", AD["hbb"], VS + ", tekrar 1-2", _h["dizini_olmayan"], "adet", _h["gecerli_hucre"], _DE0, "A1_B1_algi_ablasyonu_sayaclar.small_city_t1-2.hbb.dizini_olmayan", _KE0, "B40")
    _m = _A1["small_city_t1-2"]["abl-mono"]["mono_akla_yatkinlik_ret_orani"]
    ek("e0.b1.t12.abl-mono.mono_akla_yatkinlik_ret_orani.medyan", "mono akla yatkinlik ret orani (medyan)", AD["abl-mono"], VS + ", tekrar 1-2", _m["medyan"], "oran", _m["n"], _DE0, "A1_B1_algi_ablasyonu_sayaclar.small_city_t1-2.abl-mono.mono_akla_yatkinlik_ret_orani.medyan", _KE0, "B40")
    _o = _A1["abl_stereo_on_ayar_dogrulama"]; _n = list(_o["summary_controller"].values())[0]
    for _a, _v in (("nis_kapisi", 25.0), ("q_psd", 2.0), ("gm_sigma_deg", 0.25)):
        ek(f"e0.b1.abl-stereo.on_ayar.{_a}", f"yalniz stereo kolunun kendiliginden uyguladigi on ayar: {_a} (summary.json'da {_n}/{_o['payda']} kosu)", AD["abl-stereo"], VS + ", tekrar 1-3",
           _v, "-", _o["payda"], _DE0, "A1_B1_algi_ablasyonu_sayaclar.abl_stereo_on_ayar_dogrulama (" + list(_o["summary_controller"].keys())[0] + ")", _KE0, "B40", kosu_sayisi=_n)
    _A3 = _E0["A3_B3_T5a_hiz"]["kollar"]
    for _k, _v in _A3.items():
        for _a in ("hedef_v_maks", "takipci_v_maks"):
            ek(f"e0.b3.{_k}.{_a}.medyan", f"{_a} (telemetri, m/s; hucre medyani)", _k, VS + ", D2 + D10, L4, tekrar 1-5", _v["ozet"][_a]["medyan"], "m/s", _v["ozet"][_a]["n"], _DE0, f"A3_B3_T5a_hiz.kollar.{_k}.ozet.{_a}.medyan", _KE0, "B40")
    for _kume, _v0 in _E0["A4_rota_duzeyi"].items():
        if not isinstance(_v0, dict) or _kume in ("tanim",): continue
        for _c, _v in _v0.items():
            if not isinstance(_v, dict) or "rota_a_iyi" not in _v: continue
            for _a in ("rota", "rota_a_iyi", "rota_b_iyi", "rota_esit", "isaret_testi_p"):
                ek(f"e0.rota.{_kume}.{_c}.{_a}", f"rota duzeyi: {_a}", _c, _kume, _v[_a], "p" if _a.endswith("_p") else "adet", _v["rota"], _DE0, f"A4_rota_duzeyi.{_kume}.{_c}.{_a}", _KE0, "B40")
            _g = _v.get("gee_logit") or {}
            if _g:
                ek(f"e0.rota.{_kume}.{_c}.gee_or", "rota kumeli GEE lojit OR", _c, _kume, _g["OR"], "OR", _v["hucre"], _DE0, f"A4_rota_duzeyi.{_kume}.{_c}.gee_logit.OR", _KE0, "B40")
                ek(f"e0.rota.{_kume}.{_c}.gee_or_alt", "GEE OR %95 GA alt", _c, _kume, _g["OR_%95GA"][0], "OR", _v["hucre"], _DE0, f"A4_rota_duzeyi.{_kume}.{_c}.gee_logit.OR_%95GA[0]", _KE0, "B40")
                ek(f"e0.rota.{_kume}.{_c}.gee_or_ust", "GEE OR %95 GA ust", _c, _kume, _g["OR_%95GA"][1], "OR", _v["hucre"], _DE0, f"A4_rota_duzeyi.{_kume}.{_c}.gee_logit.OR_%95GA[1]", _KE0, "B40")
    _A5 = _E0["A5_B2_kucuk_dedektor"]
    for _c, _v in _A5["eslesmis_basari"].items():
        for _a in ("n", "a", "b", "yalniz_a", "yalniz_b", "mcnemar_p"):
            ek(f"e0.b2.mc.{_c}.{_a}", f"eslesmis basari {_a}", _c, VS + ", tekrar 1-2", _v[_a], "p" if _a.endswith("_p") else "adet", _v["n"], _DE0, f"A5_B2_kucuk_dedektor.eslesmis_basari.{_c}.{_a}", _KE0, "B40")
    for _k, _v in _A5["kollar"].items():
        for _a in ("tespit_orani(tum_olcut)", "kutu_w_ardisik_goreli_sapma_medyan"):
            ek(f"e0.b2.{_k}.{_a.split('(')[0]}.medyan", f"{_a} (kosu medyani)", AD.get(_k, _k), VS + ", tekrar 1-2", _v[_a]["medyan"], "oran", _v[_a]["n"], _DE0, f"A5_B2_kucuk_dedektor.kollar.{_k}.{_a}.medyan", _KE0, "B40")
    _A2 = _E0["A2_ogrenilen_genislik"]["ayrik_t3-5"]["tum"]
    for _a in ("W_son_m", "W_son_goreli_hata"):
        ek(f"e0.w.ayrik.{_a}.medyan", f"ogrenilen genislik {_a} (medyan; gercek {_E0['A2_ogrenilen_genislik']['W_gercek_m']} m)", AD["yama-y7"], VS + ", ayrik kume", _A2[_a]["medyan"], "m" if _a == "W_son_m" else "oran", _A2[_a]["n"], _DE0, f"A2_ogrenilen_genislik.ayrik_t3-5.tum.{_a}.medyan", _KE0, "B40")
# Ablasyon panelleri icin Holm (panel ici basari sinamalari; tablo renk kurali B6 ile ayni aile)
for _on, _cs in (("mc.ek_t12", ("yama-y7__yama-y7abls", "yama-y7__yama-y7ablm")), ("mc.t13", ("hbb__abl-stereo", "hbb__abl-mono"))):
    _ps = [(c, ANAHTAR[f"{_on}.{c}.p"]["deger"]) for c in _cs if f"{_on}.{c}.p" in ANAHTAR]
    if len(_ps) == len(_cs):
        _ps.sort(key=lambda t: t[1]); _m = len(_ps); _onc = 0.0
        for _i, (_c, _p) in enumerate(_ps):
            _onc = max(_onc, min(1.0, (_m - _i) * _p))
            ek(f"{_on}.{_c}.holm_p", f"Holm duzeltmeli p (panel ici {_m} basari sinamasi)", _c, ANAHTAR[f"{_on}.{_c}.p"]["veri_seti"], round(_onc, 6), "p", ANAHTAR[f"{_on}.{_c}.p"]["payda"],
               "turetilmis: " + ", ".join(f"{_on}.{x}.p" for x in _cs), "Holm (1979) adim asagi", KES + " (sonradan hesaplandi)", "B40")

# ---- 17. (sona eklenir) E0 A3: Elastic-Tracker hedef ongorusu gecersiz ("no way") ve acil durdurma kosu sayilari
if os.path.exists(_e0f):
    for _k, _v in _E0["A3_B3_T5a_hiz"]["kollar"].items():
        for _a in ("prediction_no_way_kosu", "acil_durus_kosu"):
            if _a in _v["ozet"]:
                ek(f"e0.b3.{_k}.{_a}", f"{_a} (kosu sayisi; elastic_log)", _k, VS + ", D2 + D10, L4, tekrar 1-5", _v["ozet"][_a], "adet", _v["ozet"]["payda"], _DE0, f"A3_B3_T5a_hiz.kollar.{_k}.ozet.{_a}", _KE0, "B40")

# ---- 18. (sona eklenir; kimlikler kaymasin) Hakem tur 1 kosumsuz analizleri E0b (e0b_analiz.py ciktisi): 5.1 ogrenilen W ve kapi,
#          3.2 kosullu goruste tutma, 4.6 en uzun gorus disi araligin yeri, 5.4 Big City baslamayan kosular, 5.6 kayip aninda engel acikligi, 7.2 ADPD r
_e0bf = os.path.join(WS, "evidence", "e0b_analiz.json")
if os.path.exists(_e0bf):
    _X = json.load(open(_e0bf)); _DX = "makale_workspace/dron_takip_tr/evidence/e0b_analiz.json (betik evidence/scripts/e0b_analiz.py)"; _KX = KES + " (E0b, sonradan hesaplandi)"
    _VB = "City Sample Big City, 80 hucre (tekrar 1-2)"
    def _ex(an, metrik, yontem, vs, deger, birim, payda, konum, **kw):
        ek("e0b." + an, metrik, yontem, vs, deger, birim, payda, _DX, konum, _KX, "B42", **kw)
    _W = _X["W_5.1"]
    for _k, _vs in (("sc_ayrik", VS + ", ayrik kume"), ("sc_t12", VS + ", tekrar 1-2"), ("bc_baslayan", _VB + ", baslayan kosular")):
        _D = _W[_k]; _n = _D["payda_kosu"]
        _ex(f"w.{_k}.kapi_acilmayan", "guven kapisi acilmayan baslayan kosu", AD["yama-y7"], _vs, _D["kapi_acilmayan_kosu"], "adet", _n, f"W_5.1.{_k}.kapi_acilmayan_kosu")
        _ex(f"w.{_k}.W_son_0.80_ustu", "son pencere W > 0,80 m olan kosu", AD["yama-y7"], _vs, _D["W_son_0.80_ustu"], "adet", _n, f"W_5.1.{_k}.W_son_0.80_ustu")
        for _a, _br in (("W_son_m", "m"), ("W_son_goreli_hata", "oran"), ("W_bas_goreli_hata", "oran"), ("W_kayma_m", "m"), ("W_kayma_mutlak_goreli", "oran"), ("oz_kalibrasyon_s", "s")):
            for _s in ("medyan", "c1", "c3", "max"):
                _ex(f"w.{_k}.{_a}.{_s}", f"{_a} ({_s}; gercek W 0,80 m)", AD["yama-y7"], _vs, _D[_a][_s], _br, _D[_a]["n"], f"W_5.1.{_k}.{_a}.{_s}")
    _D = _W["bc_baslamayan"]
    _ex("w.bc.baslamayan", "baslamayan kosu (onerilen)", AD["yama-y7"], _VB, _D["baslamayan"], "adet", _D["payda_hucre"], "W_5.1.bc_baslamayan.baslamayan")
    _ex("w.bc.baslamayan_kapi_acilmayan", "baslamayan kosularda kapisi acilmayan", AD["yama-y7"], _VB, _D["kapi_acilmayan"], "adet", _D["baslamayan"], "W_5.1.bc_baslamayan.kapi_acilmayan")
    _ex("w.bc.baslamayan_W_ornegi_sifir", "baslamayan kosularda hic W ornegi olmayan", AD["yama-y7"], _VB, _D["W_ornegi_sifir"], "adet", _D["baslamayan"], "W_5.1.bc_baslamayan.W_ornegi_sifir")
    _K = _X["K_3.2"]
    for _m in ("K_kayba_kadar", "K_kayip_oncesi"):
        for _alt, _sfx in (("y7_x_et11", ""), ("y7_x_et11|et11_kaybetti", ".et11_kaybetti")):
            _D = _K[_m][_alt]; _vs = VS + ", ayrik kume" + (" (dedektorlu rakibin kaybettigi hucreler)" if _sfx else "")
            for _a in ("a_medyan", "b_medyan", "a_iyi", "b_iyi", "esit", "wilcoxon_p"):
                _ex(f"k.{_m}{_sfx}.{_a}", f"kosullu goruste tutma {_m}: {_a} (a = onerilen, b = Elastic-Tracker 11 m/s ayni dedektor)", "yama-y7 x et11", _vs, _D[_a],
                    "p" if _a.endswith("_p") else ("adet" if _a in ("a_iyi", "b_iyi", "esit") else "oran"), _D["hucre"], f"K_3.2.{_m}.{_alt}.{_a}")
    _GD = _X["G_4.6"]
    for _kume, _vs in (("ayrik", VS + ", ayrik kume"), ("tum200", VS + ", 200 hucre"), ("t12", VS + ", tekrar 1-2")):
        for _k in ("etkahin11", "et11", "yama-y7"):
            _D = _GD[_kume][_k]
            _ex(f"g.{_kume}.{_k}.tum_olcut_ile_ayni", "yeniden hesaplanan en uzun gorus disi = tum_olcut.json (dogrulama)", AD[_k], _vs, _D["tum_olcut_ile_ayni"], "adet", _D["kosu"], f"G_4.6.{_kume}.{_k}.tum_olcut_ile_ayni")
            _ex(f"g.{_kume}.{_k}.ilk3s_baslar", "en uzun gorus disi aralik ilk 3 s icinde baslar", AD[_k], _vs, _D["en_uzun_aralik_ilk_3s_icinde_baslar"], "adet", _D["kosu"], f"G_4.6.{_kume}.{_k}.en_uzun_aralik_ilk_3s_icinde_baslar")
            _ex(f"g.{_kume}.{_k}.bas_s.medyan", "en uzun gorus disi araligin baslangic ani (medyan)", AD[_k], _vs, _D["en_uzun_aralik_bas_s"]["medyan"], "s", _D["en_uzun_aralik_bas_s"]["n"], f"G_4.6.{_kume}.{_k}.en_uzun_aralik_bas_s.medyan")
            for _N in ("N3", "N5"):
                _ex(f"g.{_kume}.{_k}.en_{_N}.medyan", f"en uzun gorus disi, ilk {_N[1:]} s dislanarak (medyan)", AD[_k], _vs, _D[f"en_{_N}"]["medyan"], "s", _D[f"en_{_N}"]["n"], f"G_4.6.{_kume}.{_k}.en_{_N}.medyan")
    _ex("g.telemetri_adim_s.medyan", "telemetri ornekleme adimi (medyan)", AD["etkahin11"], VS + ", ayrik kume", _GD["telemetri_adim_s_etkahin11_ayrik"]["medyan"], "s", _GD["telemetri_adim_s_etkahin11_ayrik"]["n"], "G_4.6.telemetri_adim_s_etkahin11_ayrik.medyan")
    _ex("g.ayrik.etkahin11.farkli_deger", "en uzun gorus disi surenin farkli deger sayisi", AD["etkahin11"], VS + ", ayrik kume", _GD["etkahin11_ayrik_farkli_deger_sayisi"], "adet", _GD["ayrik"]["etkahin11"]["kosu"], "G_4.6.etkahin11_ayrik_farkli_deger_sayisi")
    _O = _X["O_5.6"]
    for _k in ("et11", "yama-y7"):
        _D = _O[_k]
        _ex(f"o.{_k}.kayip", "takip kaybi (ayrik kume)", AD[_k], VS + ", ayrik kume", _D["kayip"], "adet", None, f"O_5.6.{_k}.kayip")
        _ex(f"o.{_k}.olculen", "aciklik olculen kayip", AD[_k], VS + ", ayrik kume", _D["olculen"], "adet", _D["kayip"], f"O_5.6.{_k}.olculen")
        for _a in ("c0", "cmin3", "cmed", "c0_cmed_orani"):
            _ex(f"o.{_k}.{_a}.medyan", f"kayip baslangicinda takipci engel acikligi: {_a} (medyan)", AD[_k], VS + ", ayrik kume", _D[_a]["medyan"], "oran" if _a == "c0_cmed_orani" else "m", _D[_a]["n"], f"O_5.6.{_k}.{_a}.medyan")
        for _a in ("c0<3m", "c0<5m", "cmin3<3m", "c0<cmed"):
            _ex(f"o.{_k}.{_a}", f"kayip sayisi: {_a}", AD[_k], VS + ", ayrik kume", _D[_a], "adet", _D["olculen"], f"O_5.6.{_k}.{_a}")
    _ex("o.et11.c0_min", "kayip baslangicinda en kucuk aciklik", AD["et11"], VS + ", ayrik kume", _O["et11"]["c0_min"], "m", _O["et11"]["olculen"], "O_5.6.et11.c0_min")
    _ex("o.et11.c0<cmed_isaret_p", "c0 < kosu medyani isaret sinamasi", AD["et11"], VS + ", ayrik kume", round(_O["et11"]["c0<cmed_isaret_p"], 4), "p", _O["et11"]["olculen"], "O_5.6.et11.c0<cmed_isaret_p")
    _E = _O["et11"]["es_y7"]
    for _a in ("hucre", "et11_daha_dar", "y7_daha_dar", "wilcoxon_p"):
        _ex(f"o.et11.es_y7.{_a}", f"ayni hucrede ayni anda onerilen takipcinin acikligiyla eslesme: {_a}", "et11 x yama-y7", VS + ", ayrik kume", _E[_a] if _a != "wilcoxon_p" else round(_E[_a], 4), "p" if _a == "wilcoxon_p" else "adet", _E["hucre"], f"O_5.6.et11.es_y7.{_a}")
    for _a in ("et11_c0", "y7_c"):
        _ex(f"o.et11.es_y7.{_a}.medyan", f"eslesmis aciklik {_a} (medyan)", "et11 x yama-y7", VS + ", ayrik kume", _E[_a]["medyan"], "m", _E[_a]["n"], f"O_5.6.et11.es_y7.{_a}.medyan")
    _ex("o.cerceve.hedef_aciklik_4.5m_orani", "cerceve denetimi: hedef konumunda aciklik >= 4,5 m orani (rota tasarimi >= 5 m)", "-", VS + ", ayrik kume", _O["cerceve_denetimi"]["hedef_aciklik_>=4.5m_orani"], "oran", _O["cerceve_denetimi"]["hedef_aciklik_ornek"], "O_5.6.cerceve_denetimi")
    _B = _X["B_5.4"]
    for _g in ("baslamayan", "baslayan"):
        _D = _B[_g]; _y = "Onerilen + yamasiz taban (stereo kullanan kollar)"
        _ex(f"b.{_g}.kosu", f"{_g} kosu", _y, _VB, _D["kosu"], "adet", 160, f"B_5.4.{_g}.kosu")
        _ex(f"b.{_g}.zncc_kabul_sifir", "baslangic ZNCC eslemesi hic kabul edilmeyen kosu", _y, _VB, _D["zncc_kabul_sifir"], "adet", _D["kosu"], f"B_5.4.{_g}.zncc_kabul_sifir")
        _ex(f"b.{_g}.W_ornek_sifir", "hic genislik ornegi olmayan kosu", _y, _VB, _D["W_ornek_sifir"], "adet", _D["kosu"], f"B_5.4.{_g}.W_ornek_sifir")
        _ex(f"b.{_g}.kilit_var", "dedektorun hedefe kilitlendigi kosu", _y, _VB, _D["kilit_var"], "adet", _D["kosu"], f"B_5.4.{_g}.kilit_var")
        for _a in ("zncc_cagri", "zncc_kabul"):
            for _s in ("medyan", "min", "max"):
                _ex(f"b.{_g}.{_a}.{_s}", f"{_a} ({_s})", _y, _VB, _D[_a][_s], "adet", _D[_a]["n"], f"B_5.4.{_g}.{_a}.{_s}")
        for _a, _br in (("d0_m", "m"), ("dz_m", "m"), ("kutu_px_beklenen", "px"), ("hedef_yuzey_ustu_m", "m"), ("arka_plan_m", "m")):
            _ex(f"b.{_g}.{_a}.medyan", f"baslangic geometrisi {_a} (medyan)", _y, _VB, _D[_a]["medyan"], _br, _D[_a]["n"], f"B_5.4.{_g}.{_a}.medyan")
    _ex("b.baslamayan.hata_algi_hazir_olmadi", "hata: 'Algi hazir olmadi' (60 s icinde 3 metrik olcum yok)", "Onerilen + yamasiz taban", _VB, _B["baslamayan"]["hata"].get("Algi hazir olmadi; hareketli test baslatilmadi", 0), "adet", _B["baslamayan"]["kosu"], "B_5.4.baslamayan.hata")
    for _a, _v in _B["mann_whitney_p"].items():
        _ex(f"b.mw_p.{_a}", f"baslamayan x baslayan Mann-Whitney p: {_a}", "-", _VB, round(_v, 4), "p", 160, f"B_5.4.mann_whitney_p.{_a}")
    for _a in ("ikisi_de_baslamadi", "yalniz_biri"):
        _ex(f"b.hucre.{_a}", f"ayni hucrede iki kol: {_a}", "-", _VB, _B["hucre_iki_kol"][_a], "adet", _B["hucre_iki_kol"]["hucre"], f"B_5.4.hucre_iki_kol.{_a}")
    _ex("b.d3.baslamayan", "D3 ailesinde baslamayan", "-", _VB, _B["d3_aile"]["baslamayan"], "adet", _B["d3_aile"]["d3_kosu"], "B_5.4.d3_aile")
    _ex("b.et11.ayni_hucre_baslamayan", "baslamayan hucrelerde rakibin baslamayan kosusu", AD["et11"], _VB, _B["et11_ayni_hucrelerde_baslamayan"], "adet", None, "B_5.4.et11_ayni_hucrelerde_baslamayan")
    _R = _X["R_7.2"]
    _ex("adpd.r_vt", "arka plan x yer dogrulu kayma Pearson r, yalniz dogrulama + test", "-", VA + ", dogrulama + test", _R["r_vt"], "r", _R["dizi_vt"], "R_7.2.r_vt")
    _ex("adpd.kalinti_rmse_vt_px", "egitim uyumunun dogrulama + test kalinti RMSE'si", "-", VA + ", dogrulama + test", _R["kalinti_rmse_vt_px"], "px", _R["dizi_vt"], "R_7.2.kalinti_rmse_vt_px")
    _ex("adpd.kalinti_maks_vt_px", "egitim uyumunun dogrulama + test en buyuk mutlak kalintisi", "-", VA + ", dogrulama + test", _R["kalinti_maks_vt_px"], "px", _R["dizi_vt"], "R_7.2.kalinti_maks_vt_px")
    for _k, _vs in (("sc_ayrik", VS + ", ayrik kume"), ("sc_t12", VS + ", tekrar 1-2"), ("bc_baslayan", _VB + ", baslayan kosular")):
        _D = _W[_k]["bant"]
        for _a, _pay in (("bant_disi", _W[_k]["payda_kosu"]), ("bant_disi_basari", _D["bant_disi"]), ("bant_ici", _W[_k]["payda_kosu"]), ("bant_ici_basari", _D["bant_ici"]),
                         ("bant_disi_W_bas_esit_W_son", _D["bant_disi"])):
            _ex(f"w.{_k}.{_a}", f"son pencere W gorunur genislik bandi 0,80-1,13 m: {_a}", AD["yama-y7"], _vs, _D[_a], "adet", _pay, f"W_5.1.{_k}.bant.{_a}")

# ---- 19. (sona eklenir; kimlikler kaymasin) Hakem tur 1 ek kosulari §BK (bk_sonuc.py ciktisi): E1 rakip istenen takip uzakligi 6 -> 11 m
#          (ayrik kume, 120 hucre), E1b rakip hedef ongoru hiz siniri 11 -> 16 m/s (D2 + D10 L4, 10 hucre). E2 anahtari yoksa atlanir (ayri bolum eklenecek).
_bkf = os.path.join(WS, "evidence", "bk_sonuc.json")
if os.path.exists(_bkf):
    _BK = json.load(open(_bkf))["sonuc"]; _DK = "makale_workspace/dron_takip_tr/evidence/bk_sonuc.json (betik evidence/scripts/bk_sonuc.py)"
    _ADK = {"yama-y7": "Onerilen (Y7, yamali; ana yapilandirma)", "et11": "Elastic-Tracker 11 m/s + dedektor (istenen uzaklik 6 m, ongoru siniri 11 m/s)",
            "et11td11": "Elastic-Tracker 11 m/s + dedektor (istenen uzaklik 11 m)", "etkahin11": "Elastic-Tracker 11 m/s yer dogrusu hedef (istenen uzaklik 6 m, ongoru siniri 11 m/s)",
            "etkahin11td11": "Elastic-Tracker 11 m/s yer dogrusu hedef (istenen uzaklik 11 m)", "et11pv16": "Elastic-Tracker 11 m/s + dedektor (hedef ongoru hiz siniri 16 m/s)",
            "etkahin11pv16": "Elastic-Tracker 11 m/s yer dogrusu hedef (hedef ongoru hiz siniri 16 m/s)"}
    for _E, _vs, _blg, _st in (("E1", VS + ", ayrik kume (tekrar 3-5, 120 hucre)", "B43", ONK + " (BK0-BK3)"),
                               ("E1b", VS + ", D2 + D10, L4, tekrar 1-5 (10 hucre)", "B44", ONK + " (BK4-BK6)")):
        if _E not in _BK: continue
        _on = "bk." + _E.lower()
        for _k, _v in _BK[_E].items():
            _kon = f"sonuc.{_E}.{_k}"
            if isinstance(_v, bool):
                ek(f"{_on}.onkayit.{_k}", f"on kayit beklentisi tuttu mu: {_k}", "-", _vs, int(_v), "0/1", None, _DK, _kon, _st, _blg)
            elif "_x_" in _k:
                for _a in ("n", "a", "b", "yalniz_a", "yalniz_b", "p", "rota", "rota_a_iyi", "rota_b_iyi", "rota_isaret_p"):
                    ek(f"{_on}.mc.{_k}.{_a}", f"eslesmis basari {_a} (a = ilk kol, b = ikinci kol; p kesin McNemar, rota_isaret_p rota duzeyi isaret)", _k, _vs, _v[_a],
                       "p" if _a.endswith("p") and _a != "rota" else "adet", _v["rota"] if _a.startswith("rota_") else _v["n"], _DK, f"{_kon}.{_a}", _st, _blg)
            else:
                _y = _ADK.get(_k, _k); _g = _v["gecerli"]
                ek(f"{_on}.{_k}.basari", "basari (hucre)", _y, _vs, _v["basari"], "adet", _g, _DK, f"{_kon}.basari", _st, _blg)
                ek(f"{_on}.{_k}.gecerli", "gecerli kosu", _y, _vs, _g, "adet", _g + _v["baslamayan_ya_da_yok"], _DK, f"{_kon}.gecerli", _st, _blg)
                ek(f"{_on}.{_k}.baslamayan_ya_da_yok", "baslamayan ya da olmayan kosu", _y, _vs, _v["baslamayan_ya_da_yok"], "adet", _g + _v["baslamayan_ya_da_yok"], _DK, f"{_kon}.baslamayan_ya_da_yok", _st, _blg)
                ek(f"{_on}.{_k}.mesafe_ort.medyan", "takipci-hedef ortalama uzakligi (gecerli kosularin medyani)", _y, _vs, _v["mesafe_ort_medyan_m"], "m", _g, _DK, f"{_kon}.mesafe_ort_medyan_m", _st, _blg)
                ek(f"{_on}.{_k}.fps.medyan", "kare hizi (medyan)", _y, _vs, _v.get("fps_medyan"), "Hz", _g, _DK, f"{_kon}.fps_medyan", _st, _blg)
                for _n, _c in sorted(_v.get("basarisizlik", {}).items()):
                    ek(f"{_on}.{_k}.basarisizlik.{_n}", f"basarisizlik nedeni: {_n} (hucre)", _y, _vs, _c, "adet", _g - _v["basari"], _DK, f"{_kon}.basarisizlik.{_n}", _st, _blg)
                for _gr in ("aile", "duzey"):
                    for _a, _s in _v.get(_gr, {}).items():
                        _b, _p = (int(x) for x in _s.split("/"))
                        if _p: ek(f"{_on}.{_k}.{_gr}.{_a}.basari", f"basari, {_gr} {_a}", _y, _vs, _b, "adet", _p, _DK, f"{_kon}.{_gr}.{_a}", _st, _blg)
                for _a in ("kosu", "prediction_no_way_kosu", "acil_durus_kosu"):
                    if _v.get("kosu") and _E == "E1b": ek(f"{_on}.{_k}.{_a}", f"{_a} (elastic_log kosu sayisi)", _y, _vs, _v[_a], "adet", _g, _DK, f"{_kon}.{_a}", _st, _blg)

# ---- 20. (sona eklenir; kimlikler kaymasin) §BK E2 capraz zincir: Elastic-Tracker planlayicisi + bizim algi/kestirim zincirimiz (etbizim11;
#          ayrik kume, 120 hucre; bk_sonuc.py) ve kesif ekleri (e2_kesif.py: planlayici olumu, planlayicisi olmeyen alt kume; alt kume yanli).
if os.path.exists(_bkf) and "E2" in _BK:
    _vs = VS + ", ayrik kume (tekrar 3-5, 120 hucre)"; _st = ONK + " (BK7-BK10)"; _on = "bk.e2"
    _ADK["etbizim11"] = "Elastic-Tracker 11 m/s + bizim algi/kestirim zinciri (capraz zincir)"
    for _k, _v in _BK["E2"].items():
        _kon = f"sonuc.E2.{_k}"
        if isinstance(_v, bool):
            ek(f"{_on}.onkayit.{_k}", f"on kayit beklentisi tuttu mu: {_k}", "-", _vs, int(_v), "0/1", None, _DK, _kon, _st, "B45")
        elif "_x_" in _k:
            for _a in ("n", "a", "b", "yalniz_a", "yalniz_b", "p", "rota", "rota_a_iyi", "rota_b_iyi", "rota_isaret_p"):
                ek(f"{_on}.mc.{_k}.{_a}", f"eslesmis basari {_a} (a = ilk kol, b = ikinci kol; p kesin McNemar, rota_isaret_p rota duzeyi isaret)", _k, _vs, _v[_a],
                   "p" if _a.endswith("p") and _a != "rota" else "adet", _v["rota"] if _a.startswith("rota_") else _v["n"], _DK, f"{_kon}.{_a}", _st, "B45")
        elif _k == "kopru_bizim":
            for _a, _x in _v.items(): ek(f"{_on}.kopru.{_a}", f"kopru bizim hedef yayini: {_a}", _ADK["etbizim11"], _vs, _x, "adet", None, _DK, f"{_kon}.{_a}", _st, "B45")
        elif _k == "kesif_planlayici_olmeyen":
            continue                                                    # e2_kesif.json ayni sayilari ve fazlasini verir
        else:
            if _k != "etbizim11" and f"bk.e1.{_k}.basari" not in ANAHTAR: continue
            _y = _ADK.get(_k, _k); _g = _v["gecerli"]; _st2 = _st if _k == "etbizim11" else KES + " (ET yazar kodu gunlugu)"
            if _k == "etbizim11":
                ek(f"{_on}.{_k}.basari", "basari (hucre)", _y, _vs, _v["basari"], "adet", _g, _DK, f"{_kon}.basari", _st, "B45")
                ek(f"{_on}.{_k}.gecerli", "gecerli kosu", _y, _vs, _g, "adet", _g + _v["baslamayan_ya_da_yok"], _DK, f"{_kon}.gecerli", _st, "B45")
                ek(f"{_on}.{_k}.mesafe_ort.medyan", "takipci-hedef ortalama uzakligi (gecerli kosularin medyani)", _y, _vs, _v["mesafe_ort_medyan_m"], "m", _g, _DK, f"{_kon}.mesafe_ort_medyan_m", _st, "B45")
                ek(f"{_on}.{_k}.fps.medyan", "kare hizi (medyan)", _y, _vs, _v.get("fps_medyan"), "Hz", _g, _DK, f"{_kon}.fps_medyan", _st, "B45")
                for _n, _c in sorted(_v.get("basarisizlik", {}).items()):
                    ek(f"{_on}.{_k}.basarisizlik.{_n}", f"basarisizlik nedeni: {_n} (hucre)", _y, _vs, _c, "adet", _g - _v["basari"], _DK, f"{_kon}.basarisizlik.{_n}", _st, "B45")
                for _gr in ("aile", "duzey"):
                    for _a, _s in _v.get(_gr, {}).items():
                        _b, _p = (int(x) for x in _s.split("/"))
                        if _p: ek(f"{_on}.{_k}.{_gr}.{_a}.basari", f"basari, {_gr} {_a}", _y, _vs, _b, "adet", _p, _DK, f"{_kon}.{_gr}.{_a}", _st, "B45")
            for _a in ("kosu", "prediction_no_way_kosu", "acil_durus_kosu", "env_bellek_tasmasi_kosu", "planlayici_oldu_kosu"):
                if _v.get("kosu"): ek(f"{_on}.{_k}.{_a}", f"{_a} (elastic_log kosu sayisi; planlayici_oldu = 'Bond broken' ya da 'is he dead')", _y, _vs, _v[_a], "adet", _v["kosu"], _DK, f"{_kon}.{_a}", _st2, "B45")
    for _k, _v in _BK.get("E1", {}).items():                           # E1 kollarinda ET gunluk sayaclari (bolum 19 yalniz E1b icin yaziyordu)
        if isinstance(_v, dict) and _v.get("kosu"):
            for _a in ("kosu", "prediction_no_way_kosu", "acil_durus_kosu", "env_bellek_tasmasi_kosu", "planlayici_oldu_kosu"):
                ek(f"bk.e1.{_k}.{_a}", f"{_a} (elastic_log kosu sayisi; planlayici_oldu = 'Bond broken' ya da 'is he dead')", _ADK.get(_k, _k), _vs, _v[_a], "adet", _v["kosu"], _DK,
                   f"sonuc.E1.{_k}.{_a}", KES + " (ET yazar kodu gunlugu)", "B45")
    _ekf = os.path.join(WS, "evidence", "e2_kesif.json")
    if os.path.exists(_ekf):
        _X2 = json.load(open(_ekf))["sonuc"]; _DX = "makale_workspace/dron_takip_tr/evidence/e2_kesif.json (betik evidence/scripts/e2_kesif.py)"
        _KX = KES + " (alt kume etbizim11 sonucuna gore secildi; yanli)"
        for _gk, _gv in _X2.items():
            if not isinstance(_gv, dict): continue
            for _a, _x in _gv.items():
                _br = "m" if _a.endswith("_m") else ("p" if _a == "p" else ("oran" if "orani" in _a else "adet"))
                ek(f"{_on}.kesif.{_gk}.{_a}", f"E2 kesif {_gk}: {_a}", _ADK["etbizim11"] if "etbizim11" in _gk or not _gk.startswith("olmeyen_") else _ADK.get(_gk[8:], _gk[8:]),
                   _vs, _x, _br, _gv.get("kosu") or _gv.get("gecerli") or _gv.get("n"), _DX, f"sonuc.{_gk}.{_a}", _KX, "B45")
    for kim, bek, anahtarlar in (("BK7", "Capraz zincirde (ET planlayicisi + bizim zincir) >= 85/120 basari beklenmisti", ["bk.e2.etbizim11.basari", "bk.e2.etbizim11.gecerli"]),
                                 ("BK8", "Capraz zincirin ET'nin kendi zincirini eslesmis p < 1e-6 ile gecmesi beklenmisti", ["bk.e2.mc.etbizim11_x_et11.a", "bk.e2.mc.etbizim11_x_et11.b", "bk.e2.mc.etbizim11_x_et11.p"]),
                                 ("BK9", "Capraz zincirin ana yapilandirmadan en cok 15 hucre geride kalmasi beklenmisti", ["bk.e2.mc.yama-y7_x_etbizim11.a", "bk.e2.mc.yama-y7_x_etbizim11.b"])):
        for a in anahtarlar: assert a in ANAHTAR, a
        tutmayan.append({"beklenti": kim, "aciklama": bek, "olculen_kanit_id": [ANAHTAR[a]["id"] for a in anahtarlar], "olculen": {a: ANAHTAR[a]["deger"] for a in anahtarlar},
                         "akademik_not_bulgu": "B45", "beklenti_kaynagi": "$DVD_DATA/onetest_beklentiler.md §BK E2 (on kayit)"})

meta = {"donanim": "simulator RTX 3090, dedektor RTX 4060 Ti (akademik not B12, B30)", "tarih": "2026-12-07", "tekrar_sayisi": 5,
        "kosul": "Colosseum + UE 5.6 City Sample; kapali dongu; hucre = parkur x tekrar; hucre-kol basina son gecerli kosu; kol adi kosu dizin ekinden (kolu())",
        "takip_kodu_sha256_on_ek": "55e3f9b8bdaa888a", "kaynak_kok": YK, "adpd_kok": ADPD,
        "uretici": "evidence/scripts/kanit_cikar.py (+ istatistik_y7.py, figures/scripts/manset_csv.py, vitrin_sec.py)",
        "not": "anahtar alani tablo/figur ureticilerinin kullandigi kararli addir; kaynak_konum toplu degerlerde satir kumesini ve alani verir."}
cikti = {"deney_meta": meta, "kayitlar": KAY, "tutmayan_beklentiler": tutmayan}
if os.environ.get("KANIT_CIKTI"):                                   # deneme: baska yola yaz, defteri ve onbellegi degistirme
    json.dump(cikti, open(os.environ["KANIT_CIKTI"], "w"), ensure_ascii=False, indent=1)
else:
    os.makedirs(BUILD, exist_ok=True); json.dump(cikti, open(os.path.join(BUILD, "evidence.json"), "w"), ensure_ascii=False, indent=1)
    if os.path.isdir(CACHE): json.dump(cikti, open(os.path.join(CACHE, "evidence_base.json"), "w"), ensure_ascii=False, indent=1)
print("kayit", len(KAY), "tutmayan", len(tutmayan))
