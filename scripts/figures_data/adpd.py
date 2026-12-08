# -*- coding: utf-8 -*-
"""ADPD: (a) arka plan kaymasi x yer dogrulu kayiklik kaymasi (figures/data/adpd_kayma.dat; kanit_cikar.py uretir),
(b) once/sonra 3B RMSE. Cikti: figures/data/adpd_kayma_{train,val,test}.dat, adpd_uyum.dat, adpd_rmse.dat"""
from _kanit import *
S = [l.split() for l in open(f"{DD}/adpd_kayma.dat") if not l.startswith("#")]
for i, ad in enumerate(("train", "val", "test")):
    with open(f"{DD}/adpd_kayma_{ad}.dat", "w") as fo:
        fo.write("k gt\n")
        for s in S:
            if int(s[3]) == i: fo.write(f"{s[1]} {s[2]}\n")
xs = [float(s[1]) for s in S]
with open(f"{DD}/adpd_uyum.dat", "w") as fo:
    fo.write("k d0\n")
    for x in (min(xs) - 0.5, max(xs) + 0.5): fo.write(f"{x:.3f} {E('adpd.kayma.egim') * x + E('adpd.kayma.kesim'):.4f}\n")
with open(f"{DD}/adpd_rmse.dat", "w") as fo:
    fo.write("x kol once sonra\n")
    i = 0
    for b in ("test", "val"):
        for kol in ("stereo_ham", "melez_suzgec"):
            fo.write(f"{i} {b}_{kol} {E(f'adpd.oldugu_gibi.{b}.{kol}.rmse3d_m'):.4f} {E(f'adpd.bh.{b}.{kol}.rmse3d_m'):.4f}\n"); i += 1
        i += 0.5
with open(f"{DD}/adpd_ref.dat", "w") as fo:
    fo.write("x r1 mono\n")
    for x0, b in ((-0.5, "test"), (1.5, "test"), (2.0, "val"), (4.0, "val")):
        fo.write(f"{x0} {E(f'adpd.rakip.R1_vrba2020.{b}.rmse3d_m'):.4f} {E(f'adpd.oldugu_gibi.{b}.mono_suzgec.rmse3d_m'):.4f}\n")
        if x0 == 1.5: fo.write("\n")
with open(f"{DD}/adpd_etiket.tex", "w") as fo:
    fo.write(f"\\def\\adpdR{{{E('adpd.kayma.pearson_r'):.3f}}}\\def\\adpdN{{{E('adpd.kayma.dizi_sayisi')}}}\\def\\adpdEgim{{{E('adpd.kayma.egim'):.3f}}}\\def\\adpdKesim{{{E('adpd.kayma.kesim'):.3f}}}\n")
    # hakem 7.2: r ve kalinti RMSE yalniz dogrulama + test dizileri (egitim uyumu disi); kaynak e0b_analiz.py -> kanit_cikar.py bolum 18
    fo.write(f"\\def\\adpdRvt{{{E('e0b.adpd.r_vt'):.3f}}}\\def\\adpdNvt{{{P('e0b.adpd.r_vt')}}}\\def\\adpdRmseVt{{{E('e0b.adpd.kalinti_rmse_vt_px'):.2f}}}\n")
print("adpd tamam")
