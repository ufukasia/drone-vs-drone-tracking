# -*- coding: utf-8 -*-
"""Aile x duzey basari isi haritasi (ayrik kume, tekrar 3-5): Y7, yamasiz, et11. Cikti: figures/data/isi_haritasi_<kol>.dat"""
from _kanit import *
for kol, ad in (("yama-y7", "y7"), ("hbb", "hbb"), ("et11", "et11"), ("etkahin11", "kahin")):
    with open(f"{DD}/isi_haritasi_{ad}.dat", "w") as fo:
        fo.write("duzey aile oran etiket kanit\n")
        for a in range(10, 0, -1):          # satir sirasi: D10 altta -> D1 ustte (y = 11 - aile)
            for L in range(1, 5):
                k = f"sc.ayrik.{kol}.ailexduzey.D{a}_L{L}"
                fo.write(f"{L} {11 - a} {E(k) / P(k):.4f} {E(k)}/{P(k)} {ID(k)}\n")
            fo.write("\n")
print("isi_haritasi tamam")
