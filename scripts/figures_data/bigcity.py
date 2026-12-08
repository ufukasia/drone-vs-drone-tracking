# -*- coding: utf-8 -*-
"""Big City karsilastirmasi, iki payda + Small City ayni rotalar. Cikti: figures/data/bigcity.dat ve bigcity_eksen.tex (eksen makrolari).
Ek kol (Big City'de yer dogrusu hedefli Elastic-Tracker, kanit anahtari bc.bc-etkahin11.*) varsa dorduncu grup olarak eklenir; yoksa atlanir."""
from _kanit import *
KOL = [("yama-y7", "proposed", "bc.sc_eslenik.yama-y7.basari", "sc.t12.yama-y7.gecerli"), ("hbb", "untuned baseline", "bc.sc_eslenik.hbb.basari", "sc.t12.hbb.gecerli"),
       ("et11", "{Elastic-Tracker\\\\(detector)}", "bc.sc_eslenik.et11.basari", "sc.t12.et11.gecerli")]
if "bc.bc-etkahin11.basari" in EV:
    KOL.append(("bc-etkahin11", "{Elastic-Tracker\\\\(ground-truth target)}", "sc.t12.etkahin11.basari", "sc.t12.etkahin11.gecerli"))
with open(f"{DD}/bigcity.dat", "w") as fo:
    fo.write("x kol sc sc_etiket gecerli gecerli_etiket seksen seksen_etiket\n")
    for i, (k, _, sa, sna) in enumerate(KOL):
        s, sn = E(sa), E(sna); b, n, h = E(f"bc.{k}.basari"), E(f"bc.{k}.gecerli"), E(f"bc.{k}.hucre")
        fo.write(f"{i} {k} {100 * s / sn:.1f} {s}/{sn} {100 * b / n:.1f} {b}/{n} {100 * b / h:.1f} {b}/{h}\n")
n = len(KOL)
open(f"{DD}/bigcity_eksen.tex", "w").write("% uretici: figures/scripts/bigcity.py\n" + f"\\def\\bcXmax{{{n - 0.4:.1f}}}\n\\def\\bcXtick{{{','.join(str(i) for i in range(n))}}}\n"
                                           + "\\def\\bcXlabels{" + ", ".join(a for _, a, _, _ in KOL) + "}\n" + f"\\def\\bcBar{{{0.62 if n == 3 else 0.5}cm}}\n")
print("bigcity tamam, grup =", n)
