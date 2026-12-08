# -*- coding: utf-8 -*-
"""Ortak okuma islevleri: Small City / Big City hucre olcutleri. Kaynak dosyalar yalniz OKUNUR."""
import json, re, os, math, collections

# Repository version: every input is read from results/ (override with DVD_RESULTS); outputs go to build/ (DVD_BUILD).
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.environ.get("DVD_RESULTS") or os.path.join(REPO, "results")
BUILD = os.environ.get("DVD_BUILD") or os.path.join(REPO, "build")
YK = RES                                   # software root in the original layout; result folders live under results/
PARKUR_BC = os.path.join(REPO, "cs_parkurlar_bc.json")
SON = YK + "/parkur_sonuclari"
TUM = SON + "/cs_parkur_v2/tum_olcut.json"
BC = SON + "/cs_parkur_bc/bc_olcut.json"
ADPD = RES + "/adpd/islem"
WS = RES                                    # results/evidence/ holds the summary JSONs and the ledger
PEN = 3.0


def kolu(r):
    """parkur_sistemi/cs_son3.py icindeki kolu() ile ayni kural (kol, dizin ekinden turetilir)."""
    ad = r["kosu"]
    if "_yama-" in ad: return "yama-" + ad.split("_yama-")[1]
    if "_butce-" in ad: return "butce-" + ad.split("_butce-")[1]
    for ek, k in (("_harici-viskahin11", "viskahin11"), ("_harici-visdis11", "visdis11"), ("_harici-etkahin11", "etkahin11"),
                  ("_harici-et11", "et11"), ("_abl-stereo", "abl-stereo"), ("_abl-mono", "abl-mono"), ("_harici", "elastic")):
        if ad.endswith(ek): return k
    return r.get("kol") or (ad.split("_kol-")[1] if "_kol-" in ad else "hbb")


def bc_kolu(r):
    for ek, k in (("_yama-y7", "yama-y7"), ("_kol-hbb", "hbb"), ("_harici-et11", "et11")):
        if r["kosu"].endswith(ek): return k
    raise ValueError(r["kosu"])


def son3(r):
    """cs_son3.py: carpisma/kayip plan suresinin son 3 s'sinde ise basari sayilir. None = hesaplanamaz."""
    if r.get("basari"): return True
    if r.get("plan_s") is None or r.get("sure_s") is None: return None
    esik = float(r["plan_s"]) - PEN
    m = re.search(r"@([0-9.]+)s", r.get("carpisma") or "")
    if m and float(m.group(1)) < esik: return False
    if r.get("takip_kaybi") and (r.get("takip_kaybi_t_s") is None or float(r["takip_kaybi_t_s"]) < esik): return False
    return float(r["sure_s"]) >= esik - 0.5


def gecerli(r):
    return not (r.get("hata") or r.get("gecersiz_hedef") or "GECERSIZ" in r["kosu"])


def yukle_sc():
    """-> (HAM[kol][parkur] = (satir_indeksi, satir) butun satirlar, G[kol][parkur] = gecerli satir)."""
    R = json.load(open(TUM))
    HAM = collections.defaultdict(dict); G = collections.defaultdict(dict)
    for i, r in enumerate(R):
        k = kolu(r); r["_i"] = i
        HAM[k][r["parkur"]] = r                      # dosya sirasi: son kosu kalir
    for k in HAM:
        for p, r in HAM[k].items():
            if gecerli(r): G[k][p] = r
    return HAM, G


def yukle_bc():
    R = json.load(open(BC))
    HAM = collections.defaultdict(dict); G = collections.defaultdict(dict)
    for i, r in enumerate(R):
        k = bc_kolu(r); r["_i"] = i; HAM[k][r["parkur"]] = r
    for k in HAM:
        for p, r in HAM[k].items():
            if gecerli(r): G[k][p] = r
    return HAM, G


def tekrar(p): return int(p.rsplit("_t", 1)[1])
def aile(p): return p.split("_")[1]
def duzey(p): return re.search(r"_(L\d)_", p).group(1)
def ayrik(p): return tekrar(p) >= 3


def mcnemar(b, c):
    """iki yonlu kesin (binom) McNemar; cs_bc_tablo.py ile ayni."""
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n)


def holm(ps):
    """Holm duzeltmesi; girdi sirasi korunur."""
    m = len(ps); sira = sorted(range(m), key=lambda i: ps[i]); out = [None] * m; onceki = 0.0
    for j, i in enumerate(sira):
        v = min(1.0, (m - j) * ps[i]); v = max(v, onceki); out[i] = v; onceki = v
    return out
