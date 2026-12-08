"""City Sample v2 kapali dongu son tablosu: her parkur-kol icin EN SON kosu sayilir. Kullanim (proje kokunden): .venv/bin/python parkur_sistemi/cs_tum_tablo.py"""
import glob, os, subprocess, json, collections, statistics as st
son = {}
for d in sorted(glob.glob("parkur_sonuclari/2026120[2-9]_*_cs2_*")):
    ad = os.path.basename(d).split("_", 2)[2]
    if ad.endswith("_survey") or "GECERSIZ" in ad or "D9O" in ad or not os.path.exists(d + "/summary.json"): continue
    son[ad] = d
R = []
L = list(son.values())
for i in range(0, len(L), 200):
    out = subprocess.run([".venv/bin/python", "parkur_sistemi/cs_takip_olcut.py", *L[i:i+200]], capture_output=True, text=True).stdout
    R += [json.loads(l) for l in out.splitlines() if l.startswith("{")]
# 03.12 23:30: PARKUR_KEEP_RUNS=1000 siniri 2 Aralik'in 128 GECERLI kosu dizinini sildi; olcut satirlari silinmeden once (20:16) kaydedilmisti.
# KURAL (sonuclara bakmadan konuldu): bu hucrelerde OZGUN satir sayilir; sonradan yapilan yeniden kosular tabloya girmez, yalniz tekrarlanabilirlik denetimi icin raporlanir.
_ad = lambda k: k.split("_", 2)[2]
_gec = lambda r: not (r.get("hata") or r.get("gecersiz_hedef"))
SAB = {_ad(r["kosu"]): r for r in json.load(open("parkur_sonuclari/cs_parkur_v2/tum_olcut_2016_silinme_oncesi.json")) if _gec(r) and not os.path.isdir("parkur_sonuclari/" + r["kosu"])}
YEN = [r for r in R if _ad(r["kosu"]) in SAB and r["kosu"] != SAB[_ad(r["kosu"])]["kosu"]]
R = [r for r in R if _ad(r["kosu"]) not in SAB] + list(SAB.values())
json.dump(R, open("parkur_sonuclari/cs_parkur_v2/tum_olcut.json", "w")); json.dump(YEN, open("parkur_sonuclari/cs_parkur_v2/silinen_hucre_yeniden_kosu.json", "w"))
def kolu(r):      # dizin son eki once: guclendirme kollari (et11, etkahin11, abl-*) summary'de hbb/harici gorunur
    ad = r["kosu"]
    if "_yama-" in ad: return "yama-" + ad.split("_yama-")[1]
    if "_butce-" in ad: return "butce-" + ad.split("_butce-")[1]          # hesap butcesi deneyi (05.12): butce-hbb8/5/3, butce-et8/5/3
    for ek, k in (("_harici-viskahin11", "viskahin11"), ("_harici-visdis11", "visdis11"), ("_harici-etkahin11", "etkahin11"), ("_harici-et11", "et11"), ("_abl-stereo", "abl-stereo"), ("_abl-mono", "abl-mono"), ("_harici", "elastic")):
        if ad.endswith(ek): return k
    return r.get("kol") or (ad.split("_kol-")[1] if "_kol-" in ad else "hbb")
G = collections.defaultdict(list); bas = collections.Counter(); alt = collections.Counter()
for r in R:
    k = kolu(r)
    if r.get("hata") or r.get("gecersiz_hedef"):
        e = " ".join(r.get("hatalar") or json.load(open("parkur_sonuclari/" + r["kosu"] + "/summary.json")).get("errors") or [""])
        if "Algi hazir" in e or "Stereo hedef genisligini" in e: bas[k] += 1
        else: alt[k] += 1
        continue
    G[k].append(r)
med = lambda v: round(st.median(v), 3) if v else None
ort = lambda v: round(sum(v) / len(v), 3) if v else None
K = [k for k in ("hbb", "obb", "poz_pnp", "hbb_kapi", "abl-stereo", "abl-mono", "elastic", "et11", "etkahin11") if G[k] or bas[k] or alt[k]] + sorted(k for k in list(G) if k.startswith(("yama-", "butce-", "hbb_n")))
print("toplam kosu", len(R))
print("kol | gecerli | basari | kayip | carp_hedef | carp_cevre | baslangic_arizasi | altyapi_gecersiz | aralik_plan | rt_plan | gorus_plan | rmse_med(basarili) | fps_med | tespit_ms")
for k in K:
    g = G[k]; n = len(g)
    print(k, n, sum(r["basari"] for r in g), sum(r["takip_kaybi"] for r in g), sum(bool(r["carpisma_hedefle"]) for r in g), sum(bool(r["carpisma"]) and not r["carpisma_hedefle"] for r in g),
          bas[k], alt[k], ort([r["takip_orani_aralik_plan"] for r in g]), ort([r["takip_orani_rt_plan"] for r in g]), ort([r["gorus_alani_plan"] for r in g]),
          med([r["kestirim_rmse_m"] for r in g if r.get("kestirim_rmse_m") is not None and r["basari"]]), med([r["canli_fps"] for r in g if r.get("canli_fps")]), med([r["tespit_ms_medyan"] for r in g if r.get("tespit_ms_medyan")]))
print("basari + baslangic arizasi basarisiz sayilirsa:", {k: f"{sum(r['basari'] for r in G[k])}/{len(G[k]) + bas[k]}" for k in K})
print("DUZEY:"); [print(k, " ".join(f"L{l}:{sum(r['basari'] for r in G[k] if f'_L{l}_' in r['kosu'])}/{sum(1 for r in G[k] if f'_L{l}_' in r['kosu'])}" for l in (1, 2, 3, 4))) for k in K]
A = sorted({r["kosu"].split("_cs2_")[1].split("_")[0] for r in R}, key=lambda a: int(a[1:]))
print("AILE:"); [print(k, " ".join(f"{a}:{sum(r['basari'] for r in G[k] if f'_cs2_{a}_' in r['kosu'])}/{sum(1 for r in G[k] if f'_cs2_{a}_' in r['kosu'])}" for a in A)) for k in K]
# eslestirilmis: ayni parkur-tekrarda hem hbb hem elastic gecerli
ix = {(kolu(r), r["parkur"]): r for k in K for r in G[k]}
for k, e in [(k, e) for e in ("elastic", "et11", "etkahin11") for k in ("hbb", "obb", "poz_pnp")] + [("hbb", "hbb_kapi"), ("hbb", "abl-stereo"), ("hbb", "abl-mono")] + [("hbb", k) for k in K if k.startswith("yama-")]:
    if k not in K or e not in K: continue
    c = [(ix[(k, p)], ix[(e, p)]) for (kk, p) in ix if kk == k and (e, p) in ix]
    print("eslesmis", k, "x", e, "n", len(c), "biz basarili/elastic basarisiz", sum(a["basari"] and not b["basari"] for a, b in c), "tersi", sum(b["basari"] and not a["basari"] for a, b in c),
          "aralik_plan biz>el", sum(a["takip_orani_aralik_plan"] > b["takip_orani_aralik_plan"] for a, b in c), "el>biz", sum(a["takip_orani_aralik_plan"] < b["takip_orani_aralik_plan"] for a, b in c))
print("SILINEN HUCRE (ozgun satir korunan):", len(SAB), "| yeniden kosulan:", len(YEN), "gecerli:", sum(_gec(r) for r in YEN))
for k in K:
    c = [(SAB[_ad(r["kosu"])], r) for r in YEN if _gec(r) and kolu(r) == k]
    if c: print("  tekrar", k, "n", len(c), "ayni sonuc", sum(a["basari"] == b["basari"] for a, b in c), "ozgun basarili", sum(a["basari"] for a, b in c), "yeniden basarili", sum(b["basari"] for a, b in c))
