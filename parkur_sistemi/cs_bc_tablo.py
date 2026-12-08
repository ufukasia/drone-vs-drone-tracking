# -*- coding: utf-8 -*-
"""Big City (bc2) ikinci harita tablosu (§BG, 07.12.2026).
Her hucre-kol icin SON kosu alinir (GECERSIZ adli dizinler haric). Baslamayan kosu (telemetri yok) gecersizdir;
iki payda birlikte verilir: (a) gecerli kosular, (b) baslamayan = basarisiz, /80.
Kullanim (proje kokunden): python3 parkur_sistemi/cs_bc_tablo.py   -> parkur_sonuclari/cs_parkur_bc/bc_olcut.json + stdout"""
import collections, glob, json, math, os, re, statistics, subprocess, sys

KOK = "parkur_sonuclari"
EK = {"_yama-y7": "y7", "_kol-hbb": "hbb", "_harici-et11": "et11"}
SC = {"y7": "yama-y7", "hbb": "hbb", "et11": "et11"}
PEN = 3.0


def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n)


def son3(r):
    if r.get("basari"): return True
    if r.get("plan_s") is None or r.get("sure_s") is None: return bool(r.get("basari"))
    esik = float(r["plan_s"]) - PEN
    m = re.search(r"@([0-9.]+)s", r.get("carpisma") or "")
    if m and float(m.group(1)) < esik: return False
    if r.get("takip_kaybi") and (r.get("takip_kaybi_t_s") is None or float(r["takip_kaybi_t_s"]) < esik): return False
    return float(r["sure_s"]) >= esik - 0.5


son = {}
for d in sorted(glob.glob(f"{KOK}/20261207_*bc2_*") + glob.glob(f"{KOK}/2026120[89]_*bc2_*")):
    ad = os.path.basename(d)
    if "GECERSIZ" in ad: continue
    m = re.match(r"\d+_\d+_(bc2_.+_t\d+)(_.+)$", ad)
    if not m or m.group(2) not in EK: continue
    son[(m.group(1), EK[m.group(2)])] = d                                    # sirali: son kosu kalir
cik = subprocess.run([sys.executable, "parkur_sistemi/cs_takip_olcut.py"] + list(son.values()), capture_output=True, text=True)
R = [json.loads(l) for l in cik.stdout.splitlines() if l.startswith("{")]
assert len(R) == len(son), (len(R), len(son), cik.stderr[-500:])
json.dump(R, open(f"{KOK}/cs_parkur_bc/bc_olcut.json", "w"), ensure_ascii=False, indent=0)
G = collections.defaultdict(dict)                                             # G[kol][parkur] = True/False/None(baslamadi)
S3 = collections.defaultdict(dict); KAY = {}
for (p, k), d in son.items():
    r = next(x for x in R if x["kosu"] == os.path.basename(d))
    KAY[(p, k)] = r
    G[k][p] = None if r.get("hata") else bool(r["basari"])
    S3[k][p] = None if r.get("hata") else son3(r)
P = sorted({p for p, _ in son})
print("hucre", len(P), "kosu", len(R))
print("\n== kol | gecerli | basari (a) | baslamadi | basari/80 (b) | son3 | cevre carpismasi | hedefle carpisma | fps medyan | tespit medyan")
for k in ("y7", "hbb", "et11"):
    g = [p for p in P if G[k].get(p) is not None]; b = sum(G[k][p] for p in g)
    rr = [KAY[(p, k)] for p in g]
    cc = sum(1 for r in rr if r.get("carpisma") and not r.get("carpisma_hedefle")); ch = sum(1 for r in rr if r.get("carpisma_hedefle"))
    med = lambda a: (lambda v: round(statistics.median(v), 3) if v else None)([r[a] for r in rr if r.get(a) is not None])
    print(k, len(g), b, len(P) - len(g), f"{b}/{len(P)}", sum(S3[k][p] for p in g), cc, ch, med("canli_fps"), med("tespit_orani"))
    print("   baslamayan:", " ".join(p.replace("bc2_", "") for p in P if G[k].get(p) is None))
    print("   basarisizlik:", dict(collections.Counter((r.get("takip_kaybi_neden") or ("carpisma" if r.get("carpisma") else "diger")) for r in rr if not r["basari"])))
print("\n== aile kirilimi (basari/gecerli)")
for a in sorted({p.split("_")[1] for p in P}, key=lambda s: int(s[1:])):
    print(a, *[f"{k} {sum(bool(G[k].get(p)) for p in P if p.split('_')[1] == a)}/{sum(G[k].get(p) is not None for p in P if p.split('_')[1] == a)}" for k in ("y7", "hbb", "et11")])
print("== duzey kirilimi")
for L in ("L1", "L2", "L3", "L4"):
    print(L, *[f"{k} {sum(bool(G[k].get(p)) for p in P if f'_{L}_' in p)}/{sum(G[k].get(p) is not None for p in P if f'_{L}_' in p)}" for k in ("y7", "hbb", "et11")])
print("\n== eslesmis McNemar (kesin, iki yonlu)")
for a, b in (("y7", "hbb"), ("y7", "et11"), ("hbb", "et11")):
    for ad, f in (("(a) ikisi de gecerli", lambda v: v), ("(b) baslamayan=basarisiz", lambda v: bool(v))):
        pp = [p for p in P if (ad[1] == "b" or (G[a].get(p) is not None and G[b].get(p) is not None))]
        x = [f(G[a].get(p)) for p in pp]; y = [f(G[b].get(p)) for p in pp]
        bb = sum(1 for i, j in zip(x, y) if i and not j); c = sum(1 for i, j in zip(x, y) if j and not i)
        print(f"{a} x {b} {ad}: n={len(pp)} {sum(x)}-{sum(y)} ayrik {bb}/{c} p={mcnemar(bb, c):.3g}")
print("\n== Small City ayni hucreler (v2 kaynak, tekrar 1-2; hucre basina son gecerli kosu)")
B = json.load(open("cs_parkurlar_bc.json"))["parkurlar"]
T = json.load(open(f"{KOK}/cs_parkur_v2/tum_olcut.json"))
sys.argv = ["x"]; import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    sys.path.insert(0, "parkur_sistemi"); import cs_son3
SCG = collections.defaultdict(dict); SCR = collections.defaultdict(dict)
for r in T:
    if r.get("hata") or r.get("gecersiz_hedef") or "GECERSIZ" in r["kosu"]: continue
    SCG[cs_son3.kolu(r)][r["parkur"]] = bool(r["basari"]); SCR[cs_son3.kolu(r)][r["parkur"]] = r
for k in ("y7", "hbb", "et11"):
    es = [(p, B[p]["v2_kaynak"]) for p in P if B[p]["v2_kaynak"] in SCG[SC[k]]]
    d4 = [(p, q) for p, q in es if "_D4_" not in p]
    med = lambda a: (lambda v: round(statistics.median(v), 3) if v else None)([SCR[SC[k]][q][a] for _, q in es if SCR[SC[k]][q].get(a) is not None])
    print(k, f"Small City {sum(SCG[SC[k]][q] for _, q in es)}/{len(es)}", f"(D4 haric {sum(SCG[SC[k]][q] for _, q in d4)}/{len(d4)};",
          f"Big City D4 haric {sum(bool(G[k].get(p)) for p, _ in d4)}/{sum(G[k].get(p) is not None for p, _ in d4)})", "fps", med("canli_fps"), "tespit", med("tespit_orani"))
print("\n== BG4: D4 ve D7'de y7 - hbb")
for a in ("D4", "D7"):
    pp = [p for p in P if f"_{a}_" in p]
    print(a, "y7", sum(bool(G["y7"].get(p)) for p in pp), "hbb", sum(bool(G["hbb"].get(p)) for p in pp), "/", len(pp))
