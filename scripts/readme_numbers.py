#!/usr/bin/env python3
"""Every number of README.md, generated from the rebuilt evidence ledger (build/evidence.json) and results/.

* The tables live between `<!-- BEGIN:<name> -->` and `<!-- END:<name> -->` markers and are written by this script:
      python scripts/readme_numbers.py --write
* Numbers in the running text are registered in prose() with the ledger key they come from.
verify_paper_numbers.py regenerates both and fails if README.md differs (no number in the README is typed by hand).
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _repro import REPO, RES, ledger  # noqa: E402

FAM = {"D1": "straight", "D2": "speed burst", "D3": "lateral escape", "D4": "zigzag", "D5": "vertical", "D6": "hover, take-off",
       "D7": "turn-back", "D8": "climb, descent", "D9": "90° turn", "D10": "combined"}
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


class L:
    def __init__(self, path=None):
        self.ev = ledger(path)

    def __call__(self, key):
        return self.ev[key]["deger"]

    def pay(self, key):
        return self.ev[key]["payda"]


def f(v, nd):
    return f"{v:.{nd}f}"


def p(v):
    """p-value: 2 significant digits; below 0.01 as m × 10⁻ᵉ."""
    if v >= 0.01:
        s = f"{v:.2g}"
        return s if "e" not in s else f"{v:.2f}"
    m, e = f"{v:.1e}".split("e")
    return f"{m} × 10{str(int(e)).translate(SUP)}"


def fr(E, b, n):
    return f"{E(b)}/{E(n)}"


def bold_best(vals, best):
    """vals: list of (text, number or None); best: 'max' | 'min'. Bold the best text of the column."""
    nums = [v for _, v in vals if v is not None]
    if not nums:
        return [t for t, _ in vals]
    b = max(nums) if best == "max" else min(nums)
    return [f"**{t}**" if v is not None and v == b else t for t, v in vals]


def table(header, align, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------------
def hero(E):
    """Per-cell table under Figure 1 (same cells as the paper's headline figure)."""
    P = json.load(open(RES / "paper/figures_data/manset_etiket.json"))["paneller"]
    OL = {r["kosu"]: r for r in json.load(open(RES / "parkur_sonuclari/cs_parkur_v2/tum_olcut.json"))}
    rows = []
    for i, q in enumerate(P):
        h = q["hucre"]
        et, y7 = E(f"vitrin.vitrin.json.{q['id_et']}"), E(f"vitrin.vitrin.json.{q['id_y7']}")
        lost, plan = E(f"manset.{h}.et11.takip_kaybi_t_s"), E(f"manset.{h}.plan_s")
        oy = OL[q["kosu_y7"]]
        assert oy["basari"] and not OL[q["kosu_et"]]["basari"]
        rows.append([f"({'abcd'[i]}) {q['aile']} {FAM[q['aile']]}, {q['duzey']}, rep. {q['tekrar']}", f(et, 3), f"**{f(y7, 3)}**",
                     f"lost at {f(lost, 1)} s", "completed", f(plan, 1)])
    return table(["Cell", "Elastic-Tracker<br>in-view ratio", "**Proposed**<br>in-view ratio", "Elastic-Tracker<br>outcome",
                  "**Proposed**<br>outcome", "Planned<br>time [s]"], ["---", "---:", "---:", "---", "---", "---:"], rows)


def counter(E):
    """Cells in which Elastic-Tracker keeps the target in view longer (vitrin category C; never hidden)."""
    V = json.load(open(RES / "evidence/vitrin.json"))["kayitlar"]
    C = {}
    for r in V:
        v = r.get("vitrin") or {}
        if v.get("kategori") == "C":
            C.setdefault(v["birim"], {})[r["yontem"]] = r["id"]
    rows = []
    for h, ids in list(C.items())[:4]:
        D, *_ = h.split("_")
        lv = re.search(r"_(L\d)_", h).group(1); t = h.rsplit("_t", 1)[1]
        rows.append([f"{D} {FAM[D]}, {lv}, rep. {t}", f"**{f(E('vitrin.vitrin.json.' + ids['et11']), 3)}**",
                     f(E("vitrin.vitrin.json." + ids["yama-y7"]), 3)])
    return table(["Cell (held-out set)", "Elastic-Tracker<br>in-view ratio", "**Proposed**<br>in-view ratio"], ["---", "---:", "---:"], rows)


def highlights(E):
    m = "mc.ayrik.yama-y7__et11"; b = "mc.bc_80.yama-y7__et11"; g = "mc.ayrik.yama-y7__etkahin11"; u = "mc.ayrik.hbb__et11"
    rows = [
        ["Held-out set (repeats 3–5)", "Elastic-Tracker 11 m/s, same detector", f"{E(m + '.n')} paired", f"**{E(m + '.a')}**", f"{E(m + '.b')}", p(E(m + ".p"))],
        ["Second map, not retuned (/80)", "Elastic-Tracker 11 m/s, same detector", f"{E(b + '.n')}", f"**{E(b + '.a')}**", f"{E(b + '.b')}", p(E(b + ".p"))],
        ["Held-out set (repeats 3–5)", "Elastic-Tracker, ground-truth target", f"{E(g + '.n')} paired", f"{E(g + '.a')}", f"**{E(g + '.b')}**", p(E(g + ".p"))],
        ["Held-out set, untuned baseline", "Elastic-Tracker 11 m/s, same detector", f"{E(u + '.n')} paired", f"**{E(u + '.a')}**", f"{E(u + '.b')}", p(E(u + ".p"))],
    ]
    return table(["Comparison", "Rival", "Cells", "Successes<br>**proposed**", "Successes<br>rival", "McNemar p"],
                 ["---", "---", "---:", "---:", "---:", "---:"], rows)


ARM = {"yama-y7": "**Proposed**", "hbb": "Proposed, untuned baseline", "et11": "Elastic-Tracker 11 m/s", "elastic": "Elastic-Tracker 6 m/s",
       "etkahin11": "Elastic-Tracker, GT target †", "visdis11": "visPlanner 11 m/s", "viskahin11": "visPlanner, GT target †"}


def main_table(E):
    rows = []
    vals = {k: [] for k in range(6)}
    arms = ("yama-y7", "hbb", "et11", "elastic", "etkahin11")
    for k in arms:
        o = f"sc.ayrik.{k}"
        r = [(fr(E, o + ".basari", o + ".gecerli"), E(o + ".basari") / E(o + ".gecerli")),
             (f(E(o + ".gorus_alani_plan.ortalama"), 3), E(o + ".gorus_alani_plan.ortalama")),
             (f(E(o + ".takip_orani_aralik_plan.ortalama"), 3), E(o + ".takip_orani_aralik_plan.ortalama")),
             (f(E(o + ".en_uzun_gorus_disi_s.medyan"), 2), E(o + ".en_uzun_gorus_disi_s.medyan")),
             (str(E(o + ".carpisma_hedef") + E(o + ".carpisma_cevre")), E(o + ".carpisma_hedef") + E(o + ".carpisma_cevre")),
             (f(E(o + ".canli_fps.medyan"), 1) if o + ".canli_fps.medyan" in E.ev and k not in ("etkahin11",) else "–", None)]
        for j, x in enumerate(r):
            vals[j].append(x)
    cols = [bold_best(vals[0], "max"), bold_best(vals[1], "max"), bold_best(vals[2], "max"), bold_best(vals[3], "min"),
            bold_best(vals[4], "min"), [t for t, _ in vals[5]]]
    for i, k in enumerate(arms):
        rows.append([ARM[k]] + [c[i] for c in cols])
    for ad, o in (("Elastic-Tracker, 11 m dist. ‡", "bk.e1.et11td11"), ("Elastic-Tracker, GT, 11 m dist. †‡", "bk.e1.etkahin11td11"),
                  ("Elastic-Tracker + our estimate §", "bk.e2.etbizim11")):
        rows.append([ad, fr(E, o + ".basari", o + ".gecerli")] + ["–"] * 5)
    return table(["Method", "Success", "In-view<br>ratio", "In-band<br>ratio", "Out of<br>view [s]", "Colli-<br>sions", "Frame<br>rate [Hz]"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def bigcity(E):
    rows = []; v80 = []; vg = []; iv = []; ib = []
    arms = ("yama-y7", "hbb", "et11", "bc-etkahin11")
    nm = dict(ARM, **{"bc-etkahin11": ARM["etkahin11"]})
    for k in arms:
        o = f"bc.{k}"
        vg.append((fr(E, o + ".basari", o + ".gecerli"), E(o + ".basari") / E(o + ".gecerli")))
        v80.append((fr(E, o + ".basari_hucre_paydasi", o + ".hucre"), E(o + ".basari_hucre_paydasi")))
        iv.append((f(E(o + ".gorus_alani_plan.ortalama"), 3), E(o + ".gorus_alani_plan.ortalama")))
        ib.append((f(E(o + ".takip_orani_aralik_plan.ortalama"), 3), E(o + ".takip_orani_aralik_plan.ortalama")))
    cols = [bold_best(vg, "max"), bold_best(v80, "max"), [str(E(f"bc.{k}.baslamadi")) for k in arms], bold_best(iv, "max"), bold_best(ib, "max")]
    for i, k in enumerate(arms):
        rows.append([nm[k]] + [c[i] for c in cols])
    return table(["Method", "Success<br>(valid runs)", "Success<br>(/80)", "Not<br>started", "In-view<br>ratio", "In-band<br>ratio"],
                 ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def budget(E):
    rows = []
    for ad, y, h, e in (("Unconstrained", "yama-y7", "hbb", "et11"), ("8 Hz", "yama-y7b8", "butce-hbb8", "butce-et8"),
                        ("5 Hz", "yama-y7b5", "butce-hbb5", "butce-et5"), ("3 Hz", "yama-y7b3", "butce-hbb3", "butce-et3")):
        c = [(fr(E, f"sc.t12.{k}.basari", f"sc.t12.{k}.gecerli"), E(f"sc.t12.{k}.basari") / E(f"sc.t12.{k}.gecerli")) for k in (y, h, e)]
        c = bold_best(c, "max")
        rows.append([ad] + c + [f(E(f"sc.t12.{y}.canli_fps.medyan"), 2), f(E(f"sc.t12.{e}.canli_fps.medyan"), 2)])
    return table(["Perception budget", "**Proposed**", "Untuned baseline", "Elastic-Tracker 11 m/s", "Frame rate [Hz]<br>proposed",
                  "Frame rate [Hz]<br>Elastic-Tracker"], ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def adpd(E):
    rows = []
    sp = [("Stereo, raw", "stereo_ham", True), ("Stereo, filtered", "stereo_suzgec", True), ("**Hybrid, filtered (proposed)**", "melez_suzgec", True),
          ("Mono, filtered (known width)", "mono_suzgec", False)]
    data = []
    for ad, k, st in sp:
        data.append((ad, [E(f"adpd.oldugu_gibi.{b}.{k}.rmse3d_m") for b in ("test", "val")], [E(f"adpd.bh.{b}.{k}.rmse3d_m") for b in ("test", "val")]))
    for ad, k in (("R1, Vrba & Saska (known width, mono)", "adpd.rakip.R1_vrba2020.{}.rmse3d_m"), ("R2, Ning et al. (unknown width) *", "adpd.rakip.R2_g3.{}.rmse3d_m"),
                  ("R3, Li et al. (bearing only)", "adpd.rakip.R3_li2023.{}.rmse3d_m")):
        v = [E(k.format(b)) for b in ("test", "val")]
        data.append((ad, v, v))
    cols = []
    for j in range(4):
        cols.append(bold_best([(f(d[1 + j // 2][j % 2], 3), d[1 + j // 2][j % 2]) for d in data], "min"))
    for i, d in enumerate(data):
        rows.append([d[0], cols[0][i], cols[2][i], cols[1][i], cols[3][i]])
    return table(["Estimator", "Test, as published [m]", "Test, corrected [m]", "Validation, as published [m]", "Validation, corrected [m]"],
                 ["---", "---:", "---:", "---:", "---:"], rows)


def ablation(E):
    rows = []
    m = "ek.t12"
    for ad, k, o in (("**Hybrid (main configuration)**", "yama-y7", "sc.t12"), ("Stereo only", "yama-y7abls", m), ("Mono only (stereo-initialised)", "yama-y7ablm", m)):
        pp = "–" if k == "yama-y7" else p(E(f"mc.ek_t12.yama-y7__{k}.p"))
        rows.append([ad, fr(E, f"{o}.{k}.basari", f"{o}.{k}.gecerli"), f(E(f"{o}.{k}.kestirim_rmse_m.medyan_basarili"), 3), pp])
    rows.append(["", "", "", ""])
    for ad, k in (("**Main configuration**", "yama-y7"), ("Innovation gate back on", "yama-y7xnis"), ("Mono plausibility gate back on", "yama-y7xmono"),
                  ("Slow-target standoff default (6 m)", "yama-y7xd0"), ("Velocity slew limit default (4 m/s²)", "yama-y7xslew")):
        pp = "–" if k == "yama-y7" else p(E(f"mc.ek_ayrik36.yama-y7__{k}.p"))
        rows.append([ad, fr(E, f"ek.ayrik36.{k}.basari", f"ek.ayrik36.{k}.gecerli"), f(E(f"ek.ayrik36.{k}.kestirim_rmse_m.medyan_basarili"), 3), pp])
    t = table(["Arm", "Success", "3D estimation<br>RMSE [m]", "McNemar p<br>vs. main"], ["---", "---:", "---:", "---:"], rows)
    return t.replace("|  |  |  |  |", "| *Reverting one setting (held-out D4 + D7 + D10, 36 cells)* | | | |")


BLOCKS = {"hero_table": hero, "counter_table": counter, "highlights_table": highlights, "main_table": main_table,
          "bigcity_table": bigcity, "budget_table": budget, "adpd_table": adpd, "ablation_table": ablation}


def prose(E):
    """(text as written in README.md, origin). Every number of the running text must be produced here."""
    m = "mc.ayrik.yama-y7__et11"; b = "mc.bc_80.yama-y7__et11"; g = "mc.ayrik.yama-y7__etkahin11"
    return [
        (f"{E(m + '.a')} vs. {E(m + '.b')} successes in {E(m + '.n')} paired held-out cells", m),
        (f"p = {p(E(m + '.p'))}", m + ".p"),
        (f"{E(b + '.a')}/80 vs. {E(b + '.b')}/80", b),
        (f"p = {p(E(b + '.p'))}", b + ".p"),
        (f"{E(g + '.a')} vs. {E(g + '.b')}", g),
        (f"p = {p(E(g + '.p'))}", g + ".p"),
        (f"{f(E('sc.t12.yama-y7.kestirim_rmse_m.medyan_basarili'), 3)} m to {f(E('ek.t12.yama-y7ablm.kestirim_rmse_m.medyan_basarili'), 3)} m",
         "sc.t12.yama-y7 / ek.t12.yama-y7ablm kestirim_rmse_m"),
        (f"{100 * E('vitrin.vitrin.json.V025'):.1f} %", "vitrin.vitrin.json.V025"),
        (f"in-band ratio {f(E('sc.ayrik.yama-y7.takip_orani_aralik_plan.ortalama'), 3)} vs. {f(E('sc.ayrik.hbb.takip_orani_aralik_plan.ortalama'), 3)}"
         f" for the untuned baseline and {f(E('sc.ayrik.etkahin11.takip_orani_aralik_plan.ortalama'), 3)} for", "sc.ayrik.*.takip_orani_aralik_plan.ortalama"),
        (f"{E('bk.e2.etbizim11.basari')}/{E('bk.e2.etbizim11.gecerli')} vs. {E('bk.e2.mc.etbizim11_x_et11.b')}/{E('bk.e2.mc.etbizim11_x_et11.n')}", "bk.e2"),
        (f"{E('sc.ayrik.etkahin11.aile.D4')}/{E.pay('sc.ayrik.etkahin11.aile.D4')} vs. {E('sc.ayrik.yama-y7.aile.D4')}/{E.pay('sc.ayrik.yama-y7.aile.D4')} in D4", "sc.ayrik.*.aile.D4"),
        (f"{E('sc.ayrik.etkahin11.aile.D7')}/{E.pay('sc.ayrik.etkahin11.aile.D7')} vs. {E('sc.ayrik.yama-y7.aile.D7')}/{E.pay('sc.ayrik.yama-y7.aile.D7')} in D7", "sc.ayrik.*.aile.D7"),
        (f"{E('sc.t12.butce-et3.basari')}/{E('sc.t12.butce-et3.gecerli')}", "sc.t12.butce-et3"),
        (f"{E('sc.t12.yama-y7b3.basari')}/{E('sc.t12.yama-y7b3.gecerli')}", "sc.t12.yama-y7b3"),
        (f"{E('sc.t12.yama-y7.basari')}/{E('sc.t12.yama-y7.gecerli')}", "sc.t12.yama-y7"),
        (f"{E('bc.yama-y7.baslamadi')} of {E('bc.yama-y7.hucre')}", "bc.yama-y7.baslamadi"),
    ]


def _cells():
    return sum(1 for _ in csv.DictReader(open(RES / "paper/figures_data/manset_hucre_ayrik.csv")))


def render(E):
    return {k: fn(E).strip() for k, fn in BLOCKS.items()}


def apply(readme_text, blocks):
    for k, v in blocks.items():
        pat = re.compile(rf"<!-- BEGIN:{k} -->.*?<!-- END:{k} -->", re.S)
        assert pat.search(readme_text), f"marker {k} missing in README.md"
        readme_text = pat.sub(lambda mm: f"<!-- BEGIN:{k} -->\n{v}\n<!-- END:{k} -->", readme_text)
    return readme_text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="rewrite the table blocks of README.md in place")
    a = ap.parse_args()
    E = L()
    blocks = render(E)
    if a.write:
        rd = REPO / "README.md"
        rd.write_text(apply(rd.read_text(), blocks))
        print(f"README.md: {len(blocks)} table blocks written")
    else:
        for k, v in blocks.items():
            print(f"<!-- {k} -->\n{v}\n")
        for t, src in prose(E):
            print(f"prose: {t}    <- {src}")
