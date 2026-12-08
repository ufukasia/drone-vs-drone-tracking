# -*- coding: utf-8 -*-
"""Y7 (yamali ana yontem) icin eslesmis istatistik: iki yonlu kesin McNemar (basari) + Wilcoxon isaretli sira
(surekli olcutler) + sira-ciftserili r + Holm. STATU: KESIF / SONRADAN HESAPLANDI (on kayitta yoktu; cs_istatistik.py
Y7'yi icermez). Yontem cs_istatistik.py ile aynidir (zero_method="wilcox"). Kosum gerektirmez.
Girdi: tum_olcut.json, bc_olcut.json. Cikti: evidence/istatistik_y7.json
Kullanim: ~/anaconda3/bin/python3 evidence/scripts/istatistik_y7.py"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
from ortak import *

OLCUT = [("takip_orani_aralik_plan", +1), ("gorus_alani_plan", +1), ("en_uzun_gorus_disi_s", -1), ("tamamlanan_oran", +1), ("mesafe_ort_m", 0)]
ANA = ("basari", "takip_orani_aralik_plan", "gorus_alani_plan")


def eslesmis(Ga, Gb, a, b, sec):
    P = sorted(p for p in set(Ga) & set(Gb) if sec(p)); o = {"n": len(P), "kol_a": a, "kol_b": b}
    if not P: return None
    ba = np.array([bool(Ga[p]["basari"]) for p in P]); bb = np.array([bool(Gb[p]["basari"]) for p in P])
    ya, yb = int((ba & ~bb).sum()), int((~ba & bb).sum())
    o["basari"] = {"a": int(ba.sum()), "b": int(bb.sum()), "yalniz_a": ya, "yalniz_b": yb, "mcnemar_kesin_p": mcnemar(ya, yb)}
    sa = np.array([bool(son3(Ga[p])) for p in P]); sb = np.array([bool(son3(Gb[p])) for p in P])
    y3a, y3b = int((sa & ~sb).sum()), int((~sa & sb).sum())
    o["basari_son3"] = {"a": int(sa.sum()), "b": int(sb.sum()), "yalniz_a": y3a, "yalniz_b": y3b, "mcnemar_kesin_p": mcnemar(y3a, y3b)}
    for anahtar, yon in OLCUT:
        x = np.array([Ga[p].get(anahtar) for p in P], dtype=float); y = np.array([Gb[p].get(anahtar) for p in P], dtype=float)
        g = np.isfinite(x) & np.isfinite(y); x, y = x[g], y[g]; d = x - y
        if len(d) < 6 or not np.any(d != 0): o[anahtar] = {"n": int(len(d)), "not": "fark yok ya da yetersiz"}; continue
        w = stats.wilcoxon(x, y, zero_method="wilcox")
        dn = d[d != 0]; s = stats.rankdata(np.abs(dn)); rbc = float((s[dn > 0].sum() - s[dn < 0].sum()) / s.sum())
        o[anahtar] = {"n": int(len(d)), "medyan_a": round(float(np.median(x)), 4), "medyan_b": round(float(np.median(y)), 4),
                      "ortalama_a": round(float(x.mean()), 4), "ortalama_b": round(float(y.mean()), 4),
                      "medyan_fark": round(float(np.median(d)), 4), "ortalama_fark": round(float(d.mean()), 4),
                      "a_buyuk": int((d > 0).sum()), "b_buyuk": int((d < 0).sum()), "wilcoxon_p": float(w.pvalue),
                      "sira_ciftserili_r": round(rbc, 3), "iyi_yon": {1: "buyuk", -1: "kucuk", 0: "yok"}[yon]}
    return o


def holm_uygula(D):
    """ana aile: kumedeki butun ciftler x (basari, aralikta tutma, goruste tutma)."""
    T = [(c, m) for c in D for m in ANA if (m == "basari" or "wilcoxon_p" in D[c][m])]
    ps = [D[c][m]["mcnemar_kesin_p"] if m == "basari" else D[c][m]["wilcoxon_p"] for c, m in T]
    for (c, m), h in zip(T, holm(ps)): D[c][m]["holm_p"] = h; D[c][m]["holm_aile_boyu"] = len(T)


_, G = yukle_sc(); _, B = yukle_bc(); HB, _ = yukle_bc()
O = {"statu": "kesif / sonradan hesaplandi (on kayitta yoktu)",
     "yontem": "hucre = parkur x tekrar; iki kolun da gecerli oldugu hucreler; basari: iki yonlu kesin McNemar (binom); surekli: Wilcoxon isaretli sira (sifir farklar atilir), etki = sira-ciftserili r (a - b); Holm ailesi = kumedeki ciftler x {basari, aralikta tutma, goruste tutma}",
     "kaynak": [TUM, BC], "kumeler": {}}
CIFT = [("yama-y7", "et11"), ("yama-y7", "hbb"), ("yama-y7", "etkahin11"), ("yama-y7", "visdis11"), ("yama-y7", "viskahin11")]
for ad, sec in (("ayrik_t3-5", ayrik), ("tum_200", lambda p: True), ("tekrar_1-2", lambda p: not ayrik(p))):
    D = {}
    for a, b in CIFT:
        e = eslesmis(G[a], G[b], a, b, sec)
        if e: D[f"{a}__{b}"] = e
    holm_uygula(D); O["kumeler"][ad] = D
D = {}
for a, b in (("yama-y7", "et11"), ("yama-y7", "hbb"), ("hbb", "et11")):
    D[f"{a}__{b}"] = eslesmis(B[a], B[b], a, b, lambda p: True)
holm_uygula(D); O["kumeler"]["bigcity_gecerli"] = D
# Big City /80: baslamayan = basarisiz (yalniz basari)
D80 = {}
for a, b in (("yama-y7", "et11"), ("yama-y7", "hbb"), ("hbb", "et11")):
    P = sorted(set(HB[a]) | set(HB[b]))
    xa = [bool(B[a].get(p, {}).get("basari")) for p in P]; xb = [bool(B[b].get(p, {}).get("basari")) for p in P]
    ya = sum(1 for i, j in zip(xa, xb) if i and not j); yb = sum(1 for i, j in zip(xa, xb) if j and not i)
    D80[f"{a}__{b}"] = {"n": len(P), "kol_a": a, "kol_b": b, "basari": {"a": sum(xa), "b": sum(xb), "yalniz_a": ya, "yalniz_b": yb, "mcnemar_kesin_p": mcnemar(ya, yb)}}
O["kumeler"]["bigcity_80_baslamayan_basarisiz"] = D80
os.makedirs(BUILD, exist_ok=True); json.dump(O, open(os.environ.get("IY_CIKTI") or os.path.join(BUILD, "istatistik_y7.json"), "w"), indent=1, ensure_ascii=False)
for ad, D in O["kumeler"].items():
    print("==", ad)
    for c, o in D.items():
        bs = o["basari"]; print(f"  {c} n={o['n']}: {bs['a']}-{bs['b']} yalniz {bs['yalniz_a']}/{bs['yalniz_b']} p={bs['mcnemar_kesin_p']:.3g}" + (f" Holm {bs['holm_p']:.3g}" if "holm_p" in bs else ""))
        for m, _ in OLCUT:
            if m in o and "wilcoxon_p" in o[m]:
                v = o[m]; print(f"     {m:26s} med {v['medyan_a']:.3f}/{v['medyan_b']:.3f} ort {v['ortalama_a']:.3f}/{v['ortalama_b']:.3f} a>{v['a_buyuk']} b>{v['b_buyuk']} p={v['wilcoxon_p']:.3g}" + (f" Holm {v['holm_p']:.3g}" if "holm_p" in v else "") + f" r={v['sira_ciftserili_r']}")
