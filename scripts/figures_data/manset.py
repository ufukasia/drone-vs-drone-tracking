# -*- coding: utf-8 -*-
"""MANSET figuru ureticisi: vitrin hucrelerinde (evidence/vitrin.json, kategori A) onerilen yontem (yama-y7) ile
Elastic-Tracker 11 m/s (et11) kosularinin GERCEK yorungeleri (kusbakisi, cati haritasi arka plani) + uzaklik zaman serisi.
Girdi: figures/data/manset_hucre_ayrik.csv (kosu adlari), parkur_sonuclari/<kosu>/telemetry.csv, cati_haritasi.npz, evidence/vitrin.json.
Cikti: figures/data/manset_<i>_{y7,et11,hedef,bina}.dat, figures/data/manset_etiket.json, figures/manset.tex
Kullanim: ~/anaconda3/bin/python3 figures/scripts/manset.py"""
import csv, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evidence"))
from ortak import SON, WS, TUM, RES, BUILD   # repository version: inputs results/, outputs build/

HARITA = os.path.join(RES, "maps", "cati_haritasi.npz")
AILE_EN = {"D1": "straight", "D2": "speed burst and brake", "D3": "lateral escape", "D4": "zigzag", "D5": "vertical manoeuvre", "D6": "hover and take-off",
           "D7": "turn-back", "D8": "climb and descent", "D9": "90-degree turn", "D10": "combined"}
YARI = 24.0          # harita panelinde yanal yari genislik [m]
BINA_ESIK = 6.0      # cati yuksekligi bu degerin ustundeki hucreler bina sayilir [m]

V = json.load(open(os.path.join(WS, "evidence", "vitrin.json")))
A = [r for r in V["kayitlar"] if r.get("vitrin", {}).get("kategori") == "A"]
hucreler = []
for r in A:
    if r["vitrin"]["birim"] not in hucreler: hucreler.append(r["vitrin"]["birim"])
deger = {(r["vitrin"]["birim"], r["yontem"]): r for r in A}
CSVY = os.path.join(RES, "paper", "figures_data", "manset_hucre_ayrik.csv")
kosu = {(r["birim"], r["yontem"]): r["kosu"] for r in csv.DictReader(open(CSVY))}
OLC = {r["kosu"]: r for r in json.load(open(TUM))}
z = np.load(HARITA); Z = z["z_ust"]; X0, Y0, HC = float(z["x0"]), float(z["y0"]), float(z["hucre"])
DD = os.environ.get("FIGUR_VERI") or os.path.join(BUILD, "figures_data"); os.makedirs(DD, exist_ok=True)


def tel(ad):
    T = list(csv.DictReader(open(os.path.join(SON, ad, "telemetry.csv"))))
    f = lambda k: np.array([float(r[k]) for r in T]); b = lambda k: np.array([r[k] == "True" for r in T])
    return dict(t=f("t"), tx=f("target_x"), ty=f("target_y"), fx=f("follower_x"), fy=f("follower_y"), gap=f("gap_m"), fov=b("gt_in_fov"), los=b("gorus_acik"))


ET = {}; paneller = []
for i, h in enumerate(hucreler, 1):
    y7 = tel(kosu[(h, "yama-y7")]); et = tel(kosu[(h, "et11")])
    ox, oy = y7["tx"][0], y7["ty"][0]                       # eksen: hedef baslangici; boyuna = harita x (kuzey), yanal = harita y (dogu)
    for ad, d in (("y7", y7), ("et11", et)):
        with open(os.path.join(DD, f"manset_{i}_{ad}.dat"), "w") as fo:
            fo.write("t boyuna yanal gap gap_disi\n")
            for k in range(len(d["t"])):
                fo.write(f"{d['t'][k]:.2f} {d['fx'][k] - ox:.2f} {d['fy'][k] - oy:.2f} {d['gap'][k]:.2f} {'nan' if d['fov'][k] else format(d['gap'][k], '.2f')}\n")
    with open(os.path.join(DD, f"manset_{i}_hedef.dat"), "w") as fo:
        fo.write("t boyuna yanal\n")
        for k in range(len(y7["t"])): fo.write(f"{y7['t'][k]:.2f} {y7['tx'][k] - ox:.2f} {y7['ty'][k] - oy:.2f}\n")
    bmin = min(y7["tx"].min(), y7["fx"].min(), et["fx"].min()) - ox - 12; bmax = max(y7["tx"].max(), y7["fx"].max()) - ox + 12
    # bina izdusumleri: cati haritasindan sadelestirilmis kontur (hucre 0,5 m)
    i0, i1 = int((bmin + ox - X0) / HC), int((bmax + ox - X0) / HC); j0, j1 = int((oy - YARI - Y0) / HC), int((oy + YARI - Y0) / HC)
    mask = ((-Z[i0:i1, j0:j1]) > BINA_ESIK).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    kont, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); npoli = 0
    with open(os.path.join(DD, f"manset_{i}_bina.dat"), "w") as fo:
        fo.write("boyuna yanal\n")
        for c in kont:
            if cv2.contourArea(c) < 60: continue             # < 15 m^2 parcalar (direk, agac) atilir
            c = cv2.approxPolyDP(c, 2.0, True)[:, 0, :]      # 1 m tolerans
            if len(c) < 3: continue
            for (jj, ii) in list(c) + [c[0]]:
                fo.write(f"{(ii + i0) * HC + X0 - ox:.1f} {(jj + j0) * HC + Y0 - oy:.1f}\n")
            fo.write("\n"); npoli += 1
    oe = OLC[kosu[(h, "et11")]]; oy7 = OLC[kosu[(h, "yama-y7")]]
    D_, _, L_, t_ = h.split("_")[0], None, [s for s in h.split("_") if s.startswith("L")][0], h.rsplit("_t", 1)[1]
    p = dict(i=i, hucre=h, aile=D_, duzey=L_, tekrar=int(t_), bmin=round(float(bmin), 1), bmax=round(float(bmax), 1), plan_s=oy7["plan_s"],
             gmax=float(np.ceil(max(y7["gap"].max(), et["gap"].max()) / 5.0) * 5.0),
             gorus_et=deger[(h, "et11")]["deger"], gorus_y7=deger[(h, "yama-y7")]["deger"], id_et=deger[(h, "et11")]["id"], id_y7=deger[(h, "yama-y7")]["id"],
             kayip_t=oe.get("takip_kaybi_t_s"), kayip_neden=oe.get("takip_kaybi_neden"), et_son=(round(float(et["fx"][-1] - ox), 2), round(float(et["fy"][-1] - oy), 2)),
             et_son_gap=round(float(et["gap"][-1]), 2), et_son_t=round(float(et["t"][-1]), 2), y7_basari=bool(oy7["basari"]), et_basari=bool(oe["basari"]),
             kosu_y7=kosu[(h, "yama-y7")], kosu_et=kosu[(h, "et11")], bina_poligon=npoli)
    paneller.append(p)
json.dump({"kaynak": "figures/scripts/manset.py", "paneller": paneller, "kazanma_orani_ayrik": V["vitrin_meta"]["kazanma_orani"]}, open(os.path.join(DD, "manset_etiket.json"), "w"), indent=1, ensure_ascii=False)

# ---- manset.tex (uretilmis dosya; elle duzenlenmez)
os.makedirs(os.path.join(BUILD, "figures_tex"), exist_ok=True)
GW, TW, H, ADIM = 6.35, 3.05, 1.95, 3.02       # cm
L = [r"% URETILMIS DOSYA: figures/scripts/manset.py (veri: figures/data/manset_*.dat; secim: evidence/vitrin.json, kategori A)",
     r"\providecommand{\figdata}{../figures/data}",
     r"\begin{tikzpicture}[font=\scriptsize]",
     r"\definecolor{bizRenk}{RGB}{0,84,159}\definecolor{rakipRenk}{RGB}{178,24,43}",
     r"\pgfplotsset{mansetEksen/.style={scale only axis, tick label style={font=\tiny}, label style={font=\scriptsize}, tick align=outside, tickwidth=1.5pt, major tick length=1.5pt, axis line style={line width=0.3pt},",
     r"  title style={font=\scriptsize, at={(0,1)}, anchor=south west, inner sep=1.5pt, align=left}, unbounded coords=jump, clip=true}}"]
harf = "abcdefgh"
for p in paneller:
    i = p["i"]; y = -(i - 1) * ADIM; son = i == len(paneller)
    baslik = (rf"\textbf{{({harf[i - 1]})}} {p['aile']} {AILE_EN[p['aile']]}, {p['duzey']}, rep.~{p['tekrar']}\quad in-view ratio: "
              rf"\textcolor{{rakipRenk}}{{\textit{{Elastic-Tracker {p['gorus_et']:.2f}}}}}, \textcolor{{bizRenk}}{{\textbf{{proposed {p['gorus_y7']:.2f}}}}}")
    ex, ey = p["et_son"]; ust = ey > 0
    L += [rf"\begin{{axis}}[mansetEksen, at={{(0cm,{y:.2f}cm)}}, anchor=south west, width={GW}cm, height={H}cm, xmin={p['bmin']}, xmax={p['bmax']}, ymin={-YARI}, ymax={YARI}, y dir=reverse,",
          rf"  ytick={{-20,0,20}}, ylabel={{lateral [m]}}, " + (r"xlabel={along-street position [m]}, " if son else "") + rf"title={{{baslik}}}]",
          rf"\addplot[draw=black!35, fill=black!13, line width=0.2pt, empty line=jump, forget plot] table[x=boyuna, y=yanal] {{\figdata/manset_{i}_bina.dat}};",
          rf"\addplot[black, line width=1.9pt, line cap=round] table[x=boyuna, y=yanal] {{\figdata/manset_{i}_hedef.dat}};",
          rf"\addplot[bizRenk, line width=0.9pt] table[x=boyuna, y=yanal] {{\figdata/manset_{i}_y7.dat}};",
          rf"\addplot[rakipRenk, line width=0.9pt, densely dashed] table[x=boyuna, y=yanal] {{\figdata/manset_{i}_et11.dat}};",
          rf"\node[rakipRenk, font=\small\bfseries, inner sep=0pt] (kayip{i}) at (axis cs:{ex},{ey}) {{$\times$}};",
          rf"\node[rakipRenk, font=\tiny\itshape, fill=white, inner sep=1pt, anchor=west] (yazi{i}) at (axis cs:{ex + 0.06 * (p['bmax'] - p['bmin'])},{-15 if ust else 15}) {{target lost at {p['kayip_t']:.1f} s}};",
          rf"\draw[rakipRenk, line width=0.3pt, -{{Latex[length=2.5pt]}}] (yazi{i}.west) -- (kayip{i});",
          r"\end{axis}",
          rf"\begin{{axis}}[mansetEksen, at={{({GW + 1.55:.2f}cm,{y:.2f}cm)}}, anchor=south west, width={TW}cm, height={H}cm, xmin=0, xmax={p['plan_s']:.1f}, ymin=0, ymax={p['gmax']:.0f},",
          rf"  ylabel={{distance [m]}}, ylabel style={{yshift=-3pt}}, " + (r"xlabel={time [s]}, " if son else "") + r"]",
          rf"\fill[black!9] (axis cs:0,3) rectangle (axis cs:{p['plan_s']:.1f},12);",
          rf"\addplot[bizRenk, line width=2.6pt, opacity=0.35, forget plot] table[x=t, y=gap_disi] {{\figdata/manset_{i}_y7.dat}};",
          rf"\addplot[rakipRenk, line width=2.6pt, opacity=0.35, forget plot] table[x=t, y=gap_disi] {{\figdata/manset_{i}_et11.dat}};",
          rf"\addplot[bizRenk, line width=0.9pt] table[x=t, y=gap] {{\figdata/manset_{i}_y7.dat}};",
          rf"\addplot[rakipRenk, line width=0.9pt, densely dashed] table[x=t, y=gap] {{\figdata/manset_{i}_et11.dat}};",
          rf"\node[rakipRenk, font=\small\bfseries, inner sep=0pt] at (axis cs:{p['et_son_t']},{p['et_son_gap']}) {{$\times$}};",
          r"\end{axis}"]
# ortak lejant (ust)
yl = H + 1.3
L += [rf"\begin{{scope}}[shift={{(0cm,{yl:.2f}cm)}}, every node/.style={{font=\scriptsize, anchor=west, inner sep=1pt}}]",
      r"\draw[black, line width=1.9pt] (0,0) -- (0.5,0); \node at (0.58,0) {target route};",
      r"\draw[bizRenk, line width=0.9pt] (2.5,0) -- (3.0,0); \node at (3.08,0) {proposed};",
      r"\draw[rakipRenk, line width=0.9pt, densely dashed] (4.6,0) -- (5.1,0); \node at (5.18,0) {Elastic-Tracker (same detector)};",
      r"\node[rakipRenk, font=\small\bfseries] at (9.45,0) {$\times$}; \node at (9.75,0) {target lost};",
      r"\end{scope}",
      rf"\begin{{scope}}[shift={{(0cm,{yl - 0.38:.2f}cm)}}, every node/.style={{font=\scriptsize, anchor=west, inner sep=1pt}}]",
      r"\draw[rakipRenk, line width=2.6pt, opacity=0.35] (0,0) -- (0.5,0); \draw[rakipRenk, line width=0.9pt, densely dashed] (0,0) -- (0.5,0); \node at (0.58,0) {target outside camera view};",
      r"\fill[black!9] (4.6,-0.09) rectangle (5.1,0.09); \node at (5.18,0) {3--12 m distance band};",
      r"\fill[black!13, draw=black!35, line width=0.2pt] (9.3,-0.09) rectangle (9.7,0.09); \node at (9.78,0) {roofs above 6 m};",
      r"\end{scope}",
      r"\end{tikzpicture}"]
open(os.path.join(BUILD, "figures_tex", "manset.tex"), "w").write("\n".join(L) + "\n")
for p in paneller: print(p["hucre"], p["gorus_et"], p["gorus_y7"], p["kayip_t"], p["bina_poligon"], p["bmin"], p["bmax"])
