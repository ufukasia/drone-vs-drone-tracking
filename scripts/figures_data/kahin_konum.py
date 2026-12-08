# -*- coding: utf-8 -*-
"""Kahin ust sinira gore konum: aile bazinda basari orani (ayrik kume). Cikti: figures/data/kahin_konum.dat"""
from _kanit import *
with open(f"{DD}/kahin_konum.dat", "w") as fo:
    fo.write("y etiket y7 hbb et11 kahin y7_kesir kahin_kesir et11_kesir\n")
    sat = [(f"D{a}", f"sc.ayrik.{{}}.aile.D{a}") for a in range(1, 11)]
    for i, (ad, sab) in enumerate(sat):
        v = {k: (E(sab.format(k)), P(sab.format(k))) for k in ("yama-y7", "hbb", "et11", "etkahin11")}
        fo.write(f"{11 - i} {ad} " + " ".join(f"{100 * v[k][0] / v[k][1]:.1f}" for k in ("yama-y7", "hbb", "et11", "etkahin11")) + f" {v['yama-y7'][0]}/{v['yama-y7'][1]} {v['etkahin11'][0]}/{v['etkahin11'][1]} {v['et11'][0]}/{v['et11'][1]}\n")
    v = {k: (E(f"sc.ayrik.{k}.basari"), E(f"sc.ayrik.{k}.gecerli")) for k in ("yama-y7", "hbb", "et11", "etkahin11")}
    fo.write("0 All " + " ".join(f"{100 * v[k][0] / v[k][1]:.1f}" for k in ("yama-y7", "hbb", "et11", "etkahin11")) + f" {v['yama-y7'][0]}/{v['yama-y7'][1]} {v['etkahin11'][0]}/{v['etkahin11'][1]} {v['et11'][0]}/{v['et11'][1]}\n")
print("kahin_konum tamam")
