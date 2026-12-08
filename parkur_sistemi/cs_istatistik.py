# -*- coding: utf-8 -*-
"""On kayitli istatistik analizi (§AR): eslestirilmis Wilcoxon (hucre = parkur x tekrar), aile/duzey medyanlari, kirilma duzeyi.
Girdi: parkur_sonuclari/cs_parkur_v2/tum_olcut.json (+ yama_y7_ayrik.json varsa). Cikti: cs_parkur_v2/istatistik.json + ozet.
Kullanim (scipy gerekir): ~/anaconda3/bin/python3 parkur_sistemi/cs_istatistik.py"""
import json, re, collections, os
import numpy as np
from scipy import stats

K = "parkur_sonuclari/cs_parkur_v2/"
R = json.load(open(K + "tum_olcut.json"))


def kolu(r):
    ad = r["kosu"]
    if "_yama-" in ad: return "yama-" + ad.split("_yama-")[1]
    for ek, k in (("_harici-etkahin11", "etkahin11"), ("_harici-et11", "et11"), ("_abl-stereo", "abl-stereo"), ("_abl-mono", "abl-mono"), ("_harici", "elastic")):
        if ad.endswith(ek): return k
    return r.get("kol") or (ad.split("_kol-")[1] if "_kol-" in ad else "hbb")


G = collections.defaultdict(dict)                      # kol -> parkur -> satir (yalniz gecerli)
for r in R:
    if r.get("hata") or r.get("gecersiz_hedef"): continue
    G[kolu(r)][r["parkur"]] = r
aile = lambda p: re.search(r"cs2_(D\d+)_", p).group(1)
duzey = lambda p: re.search(r"_(L\d)_t", p).group(1)
OLCUT = [("takip_orani_aralik_plan", "aralikta tutma (3-12 m, plan suresine gore)", +1), ("gorus_alani_plan", "goruste tutma (plan)", +1),
         ("en_uzun_gorus_disi_s", "en uzun gorus disi sure (s)", -1), ("tamamlanan_oran", "tamamlanan oran", +1)]
O = {"kollar": {k: len(v) for k, v in G.items()}, "eslesmis": {}, "aile_duzey": {}, "kirilma": {}}


def eslesmis(a, b):
    P = sorted(set(G[a]) & set(G[b])); o = {"n": len(P)}
    ba = np.array([bool(G[a][p]["basari"]) for p in P]); bb = np.array([bool(G[b][p]["basari"]) for p in P])
    ya, yb = int((ba & ~bb).sum()), int((~ba & bb).sum())
    o["basari"] = {a: int(ba.sum()), b: int(bb.sum()), "yalniz_" + a: ya, "yalniz_" + b: yb,
                   "mcnemar_kesin_p": float(stats.binomtest(ya, ya + yb, 0.5).pvalue) if ya + yb else 1.0}
    for anahtar, ad, yon in OLCUT:
        x = np.array([G[a][p].get(anahtar) for p in P], dtype=float); y = np.array([G[b][p].get(anahtar) for p in P], dtype=float)
        g = np.isfinite(x) & np.isfinite(y); x, y = x[g], y[g]; d = x - y
        if len(d) < 6 or not np.any(d != 0): o[anahtar] = {"n": int(len(d)), "not": "fark yok ya da yetersiz"}; continue
        w = stats.wilcoxon(x, y, zero_method="wilcox")
        poz, neg = int((d > 0).sum()), int((d < 0).sum())
        # etki buyuklugu: eslestirilmis sira-ciftserili korelasyon (sifir farklar haric)
        dn = d[d != 0]; s = stats.rankdata(np.abs(dn)); rbc = float((s[dn > 0].sum() - s[dn < 0].sum()) / s.sum())
        o[anahtar] = {"n": int(len(d)), "medyan_" + a: round(float(np.median(x)), 4), "medyan_" + b: round(float(np.median(y)), 4),
                      "medyan_fark": round(float(np.median(d)), 4), "ortalama_fark": round(float(d.mean()), 4), a + "_buyuk": poz, b + "_buyuk": neg,
                      "wilcoxon_p": float(w.pvalue), "sira_ciftserili_r": round(rbc, 3), "iyi_yon": "buyuk" if yon > 0 else "kucuk"}
    return o


CIFT = [("hbb", "et11"), ("hbb", "elastic"), ("hbb", "etkahin11"), ("hbb", "obb"), ("hbb", "poz_pnp"), ("hbb", "hbb_kapi"), ("hbb", "abl-stereo"), ("hbb", "abl-mono"), ("et11", "elastic")]
for a, b in CIFT:
    if G[a] and G[b]: O["eslesmis"][f"{a}__{b}"] = eslesmis(a, b)
# Holm duzeltmesi: ana aile = hbb'nin rakiplere karsi basari + iki ana olcut (aralik, gorus) testleri
ana = [(c, m) for c in ("hbb__et11", "hbb__elastic", "hbb__etkahin11") if c in O["eslesmis"] for m in ("basari", "takip_orani_aralik_plan", "gorus_alani_plan")]
ps = sorted(((O["eslesmis"][c][m].get("mcnemar_kesin_p") if m == "basari" else O["eslesmis"][c][m].get("wilcoxon_p")), c, m) for c, m in ana)
onceki = 0.0
for i, (p, c, m) in enumerate(ps):
    h = min(1.0, max(onceki, p * (len(ps) - i))); onceki = h; O["eslesmis"][c][m]["holm_p"] = h
# aile ici (20 cift) hbb x et11
O["aile_ici_hbb_et11"] = {}
for D in sorted({aile(p) for p in G["hbb"]}, key=lambda s: int(s[1:])):
    P = sorted(p for p in set(G["hbb"]) & set(G["et11"]) if aile(p) == D); s = {"n": len(P), "basari_hbb": sum(bool(G["hbb"][p]["basari"]) for p in P), "basari_et11": sum(bool(G["et11"][p]["basari"]) for p in P)}
    for anahtar in ("takip_orani_aralik_plan", "gorus_alani_plan"):
        x = np.array([G["hbb"][p][anahtar] for p in P], float); y = np.array([G["et11"][p][anahtar] for p in P], float)
        s[anahtar] = {"medyan_hbb": round(float(np.median(x)), 3), "medyan_et11": round(float(np.median(y)), 3),
                      "wilcoxon_p": float(stats.wilcoxon(x, y).pvalue) if np.any(x != y) else 1.0}
    O["aile_ici_hbb_et11"][D] = s
# aile x duzey: basari (k/5) ve 5 tekrarin medyani; kirilma duzeyi = basari orani < %80 olan ilk L
for k in [k for k in ("hbb", "obb", "poz_pnp", "et11", "elastic", "etkahin11") if G[k]]:
    T = {}; kir = {}
    for D in sorted({aile(p) for p in G[k]}, key=lambda s: int(s[1:])):
        for L in ("L1", "L2", "L3", "L4"):
            S = [r for p, r in G[k].items() if aile(p) == D and duzey(p) == L]
            if not S: continue
            T[f"{D}_{L}"] = {"n": len(S), "basari": sum(bool(r["basari"]) for r in S),
                             "aralik_medyan": round(float(np.median([r["takip_orani_aralik_plan"] for r in S])), 3),
                             "gorus_medyan": round(float(np.median([r["gorus_alani_plan"] for r in S])), 3)}
        kir[D] = next((L for L in ("L1", "L2", "L3", "L4") if f"{D}_{L}" in T and T[f"{D}_{L}"]["basari"] / T[f"{D}_{L}"]["n"] < 0.8), "yok")
    O["aile_duzey"][k] = T; O["kirilma"][k] = kir
json.dump(O, open(K + "istatistik.json", "w"), indent=1)
for c, o in O["eslesmis"].items():
    a, b = c.split("__"); bs = o["basari"]
    print(f"\n{a} x {b} (n={o['n']}): basari {bs[a]} / {bs[b]}; yalniz {bs['yalniz_' + a]} / {bs['yalniz_' + b]}; McNemar p={bs['mcnemar_kesin_p']:.2g}" + (f" (Holm {bs['holm_p']:.2g})" if "holm_p" in bs else ""))
    for anahtar, ad, _ in OLCUT:
        m = o[anahtar]
        if "wilcoxon_p" in m: print(f"   {ad:46s} medyan {m['medyan_' + a]:.3f} / {m['medyan_' + b]:.3f}; {a} buyuk {m[a + '_buyuk']}, {b} buyuk {m[b + '_buyuk']}; Wilcoxon p={m['wilcoxon_p']:.2g}" + (f" (Holm {m['holm_p']:.2g})" if "holm_p" in m else "") + f"; r={m['sira_ciftserili_r']}")
print("\nKirilma duzeyi (basari < %80 olan ilk duzey):")
for k, v in O["kirilma"].items(): print(f"   {k:10s}", v)
print("\nAile ici hbb x et11:")
for D, s in O["aile_ici_hbb_et11"].items(): print(f"   {D:4s} n={s['n']} basari {s['basari_hbb']}/{s['basari_et11']}  aralik {s['takip_orani_aralik_plan']['medyan_hbb']}/{s['takip_orani_aralik_plan']['medyan_et11']} p={s['takip_orani_aralik_plan']['wilcoxon_p']:.2g}  gorus {s['gorus_alani_plan']['medyan_hbb']}/{s['gorus_alani_plan']['medyan_et11']} p={s['gorus_alani_plan']['wilcoxon_p']:.2g}")
print("\nHBB aile x duzey basari:", {k: f"{v['basari']}/{v['n']}" for k, v in O["aile_duzey"]["hbb"].items()})
