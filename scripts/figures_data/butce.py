# -*- coding: utf-8 -*-
"""Hesap butcesi egrisi: basari orani x olculen kare hizi (tekrar 1-2). Cikti: figures/data/butce_<kol>.dat"""
from _kanit import *
for ad, kollar in (("y7", ("yama-y7b3", "yama-y7b5", "yama-y7b8", "yama-y7")), ("hbb", ("butce-hbb3", "butce-hbb5", "butce-hbb8", "hbb")), ("et11", ("butce-et3", "butce-et5", "butce-et8", "et11"))):
    with open(f"{DD}/butce_{ad}.dat", "w") as fo:
        fo.write("hz oran etiket kol\n")
        for k in kollar:
            b, n = E(f"sc.t12.{k}.basari"), E(f"sc.t12.{k}.gecerli")
            fo.write(f"{E(f'sc.t12.{k}.canli_fps.medyan'):.2f} {100 * b / n:.1f} {b}/{n} {k}\n")
print("butce tamam")
