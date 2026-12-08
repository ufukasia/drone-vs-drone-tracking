# -*- coding: utf-8 -*-
"""Ek sutun (§BD, 05.12.2026): rota sonundaki son 3 saniyedeki carpisma/kayip sayilmadan basari. Asil olcut degismez.
Girdi: parkur_sonuclari/cs_parkur_v2/tum_olcut.json. Kullanim: python3 parkur_sistemi/cs_son3.py [pencere_s=3]"""
import json, re, sys, collections
PEN = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
R = json.load(open("parkur_sonuclari/cs_parkur_v2/tum_olcut.json"))


def kolu(r):
    ad = r["kosu"]
    if "_yama-" in ad: return "yama-" + ad.split("_yama-")[1]
    if "_butce-" in ad: return "butce-" + ad.split("_butce-")[1]
    for ek, k in (("_harici-viskahin11", "viskahin11"), ("_harici-visdis11", "visdis11"), ("_harici-etkahin11", "etkahin11"), ("_harici-et11", "et11"), ("_abl-stereo", "abl-stereo"), ("_abl-mono", "abl-mono"), ("_harici", "elastic")):
        if ad.endswith(ek): return k
    return r.get("kol") or (ad.split("_kol-")[1] if "_kol-" in ad else "hbb")


def son3(r):
    if r.get("basari"): return True
    if r.get("plan_s") is None or r.get("sure_s") is None: return None          # alan eksik: hesaplanamaz
    esik = float(r["plan_s"]) - PEN
    m = re.search(r"@([0-9.]+)s", r.get("carpisma") or "")
    if m and float(m.group(1)) < esik: return False
    if r.get("takip_kaybi") and (r.get("takip_kaybi_t_s") is None or float(r["takip_kaybi_t_s"]) < esik): return False
    return float(r["sure_s"]) >= esik - 0.5


T = collections.defaultdict(lambda: [0, 0, 0, 0, []])
for r in R:
    if r.get("hata") or r.get("gecersiz_hedef"): continue
    k = kolu(r); s = son3(r); t = T[k]; t[0] += 1; t[1] += bool(r["basari"])
    if s is None: t[3] += 1; s = bool(r["basari"])
    t[2] += bool(s)
    if s and not r["basari"]: t[4].append(r["parkur"].replace("cs2_", ""))
print(f"pencere {PEN:g} s | kol | gecerli | basari | basari_son{PEN:g} | fark | hesaplanamayan | degisen hucreler")
for k, (n, b, s, e, d) in sorted(T.items()):
    print(k, n, b, s, s - b, e, " ".join(d[:12]))
