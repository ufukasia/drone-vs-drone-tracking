# -*- coding: utf-8 -*-
"""Parkur aileleri semasi: D1-D10 hedef rotalari (L4 duzeyi, tekrar 1), cs_parkurlar_v2.json'dan.
Her aile icin: boyuna konum, yanal konum, yukseklik, hiz (dugumlerden sonlu fark). Cikti: figures/data/parkur_D<k>.dat"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evidence"))
from ortak import REPO, BUILD
DD = os.environ.get("FIGUR_VERI") or os.path.join(BUILD, "figures_data"); os.makedirs(DD, exist_ok=True)
TEXD = os.path.join(BUILD, "figures_tex"); os.makedirs(TEXD, exist_ok=True)
P = json.load(open(os.path.join(REPO, "cs_parkurlar_v2.json")))["parkurlar"]
AD = {1: "duz", 2: "hiz_patlama", 3: "yanal_kacis", 4: "zikzak", 5: "dikey", 6: "asili_kalkis", 7: "geri_gelme", 8: "irtifa", 9: "kavsak", 10: "kombine"}
for a, ad in AD.items():
    for L in (1, 4):
        n = P[f"cs2_D{a}_{ad}_L{L}_t1"]["nodes"]; t = np.array([q["t_s"] for q in n]); p = np.array([q["position"] for q in n])
        v = np.linalg.norm(np.gradient(p, t, axis=0), axis=1)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]          # yatay yol uzunlugu
        with open(os.path.join(DD, f"parkur_D{a}_L{L}.dat"), "w") as fo:
            fo.write("t kuzey dogu yukseklik hiz yol\n")
            for k in range(0, len(t), 2):
                fo.write(f"{t[k]:.1f} {p[k, 0] - p[0, 0]:.2f} {p[k, 1] - p[0, 1]:.2f} {-p[k, 2]:.2f} {v[k]:.2f} {s[k]:.2f}\n")
print("parkur_aileleri tamam")

# --- parkur_aileleri.tex uretimi: 2 blok x 5 aile; satirlar hiz / yanal konum / yukseklik; x = olceklenmis rota suresi ---
ETK = {1: "D1 straight", 2: "D2 speed burst", 3: "D3 lateral escape", 4: "D4 zigzag", 5: "D5 vertical", 6: "D6 hover/take-off",
       7: "D7 turn-back", 8: "D8 climb/descent", 9: "D9 90-deg turn", 10: "D10 combined"}
SAT = [("hiz", "speed\\\\{}[m/s]", 0, 12, "0,6,12"), ("dogu", "lateral\\\\{}[m]", -10, 10, "-8,0,8"), ("yukseklik", "height\\\\{}[m]", 5, 30, "10,20,30")]
W, H, DX, DY, BLOK = 2.08, 1.0, 2.32, 1.17, 4.3
o = ["% Parkur aileleri semasi (uretici: figures/scripts/parkur_aileleri.py; veri: figures/data/parkur_D<k>_L{1,4}.dat <- cs_parkurlar_v2.json)",
     "\\providecommand{\\figdata}{../figures/data}", "\\begin{tikzpicture}[font=\\scriptsize]",
     "\\definecolor{bizRenk}{RGB}{0,84,159}\\definecolor{rakipRenk}{RGB}{178,24,43}",
     "\\pgfplotsset{prk/.style={scale only axis, width=%.2fcm, height=%.2fcm, xmin=0, xmax=1, xtick={0,1}, tick label style={font=\\tiny, align=center}, label style={font=\\tiny, align=center}, "
     "axis line style={line width=0.3pt}, tick style={line width=0.3pt}, major tick length=1.5pt, ymajorgrids, grid style={black!10, line width=0.25pt}, title style={font=\\tiny\\bfseries, yshift=-5pt}, clip=true}}" % (W, H)]
for a in range(1, 11):
    blok, sut = (a - 1) // 5, (a - 1) % 5
    for r, (kol, yl, y0, y1, yt) in enumerate(SAT):
        x = sut * DX; y = -blok * BLOK - r * DY
        T1 = P[f"cs2_D{a}_{AD[a]}_L1_t1"]["nodes"][-1]["t_s"]; T4 = P[f"cs2_D{a}_{AD[a]}_L4_t1"]["nodes"][-1]["t_s"]
        olc = 0.1 if (kol == "dogu" and a == 9) else 1.0
        sec = [f"prk, at={{({x:.2f}cm,{y:.2f}cm)}}, anchor=south west, ymin={y0}, ymax={y1}, ytick={{{yt}}}"]
        if r == 0: sec.append(f"title={{{ETK[a]}}}")
        if sut == 0: sec.append(f"ylabel={{{yl}}}")
        else: sec.append("yticklabels={}")
        if r == 2 and blok == 1 and sut == 2: sec.append("xlabel={route time (normalised)}")
        elif r == 2: pass
        else: sec.append("xticklabels={}")
        o.append("\\begin{axis}[" + ", ".join(sec) + "]")
        o.append(f"\\addplot[black!45, line width=0.7pt] table[x expr=\\thisrow{{t}}/{T1}, y expr=\\thisrow{{{kol}}}*{olc}] {{\\figdata/parkur_D{a}_L1.dat}};")
        o.append(f"\\addplot[bizRenk, line width=0.9pt] table[x expr=\\thisrow{{t}}/{T4}, y expr=\\thisrow{{{kol}}}*{olc}] {{\\figdata/parkur_D{a}_L4.dat}};")
        if olc != 1.0: o.append("\\node[font=\\tiny, anchor=north west, inner sep=1.5pt] at (rel axis cs:0,1) {$\\times 0.1$};")
        o.append("\\end{axis}")
xm = 2 * DX + W / 2
o.append(f"\\draw[black!45, line width=0.7pt] ({xm - 2.6:.2f}cm,1.55cm) -- ++(0.45cm,0) node[right, font=\\scriptsize, text=black] {{level L1 (easiest)}};")
o.append(f"\\draw[bizRenk, line width=0.9pt] ({xm + 0.5:.2f}cm,1.55cm) -- ++(0.45cm,0) node[right, font=\\scriptsize, text=black] {{level L4 (hardest)}};")
o.append("\\end{tikzpicture}")
open(os.path.join(TEXD, "parkur_aileleri.tex"), "w").write("\n".join(o) + "\n")
print("parkur_aileleri.tex yazildi")
