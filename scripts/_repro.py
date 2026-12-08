"""Shared helpers for the reproduction scripts (no simulator needed; reads only results/, writes only build/).

Chain:  results/  --istatistik_y7.py-->  build/istatistik_y7.json
                  --kanit_cikar.py---->  build/evidence.json        (the evidence ledger: every number of the paper)
                  --build_tables.py--->  build/tables_en/*.tex      (paper tables)
                  --figures_data/*.py->  build/figures_data/*       (paper figure data)
Each output is compared with the copy that was used for the paper (results/evidence/, results/paper/).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("DVD_RESULTS") or REPO / "results")
BUILD = Path(os.environ.get("DVD_BUILD") or REPO / "build")
PAPER = RES / "paper"

TABLES = {  # reproduce_tab_<name>.py -> generated LaTeX table (paper label)
    "main": ("tables_en", "tablo_ana", "Table 1 (tab:ana) main comparison, Small City"),
    "bigcity": ("tables_en", "tablo_bigcity", "Table 2 (tab:bigcity) second map, Big City"),
    "ablation": ("tables_en", "tablo_ablasyon", "Table 3 (tab:ablasyon) ablation"),
    "budget": ("tables_en", "tablo_butce", "Table 4 (tab:butce) compute budget"),
    "adpd": ("tables_en", "tablo_adpd", "Table 5 (tab:adpd) real images (ADPD)"),
    "stats": ("tables_en", "tablo_istatistik", "Table 6 (tab:istatistik) paired tests"),
    "families": ("tables_ek_en", "tablo_aile", "Supplementary table (tab:aile) family x level"),
}
FIGURES = {  # reproduce_fig_<name>.py -> figure-data script and the files it writes
    "hero": ("manset.py", ["manset_{i}_{s}.dat".format(i=i, s=s) for i in range(1, 5) for s in ("y7", "et11", "hedef", "bina")]
             + ["manset_etiket.json"], "Figure 1 (fig:manset) headline trajectories vs Elastic-Tracker"),
    "courses": ("parkur_aileleri.py", [f"parkur_D{a}_L{L}.dat" for a in range(1, 11) for L in (1, 4)], "Figure 3 (fig:parkur) course families"),
    "heatmap": ("isi_haritasi.py", [f"isi_haritasi_{k}.dat" for k in ("y7", "hbb", "et11", "kahin")], "Figure 4 (fig:isi) family x level success"),
    "gt_rival": ("kahin_konum.py", ["kahin_konum.dat"], "Figure 5 (fig:kahin) position relative to ground-truth-fed Elastic-Tracker"),
    "bigcity": ("bigcity.py", ["bigcity.dat", "bigcity_eksen.tex"], "Figure 6 (fig:bigcity) second map"),
    "budget": ("butce.py", [f"butce_{k}.dat" for k in ("y7", "hbb", "et11")], "Figure 7 (fig:butce) compute budget"),
    "adpd": ("adpd.py", ["adpd_kayma.dat"] + [f"adpd_kayma_{b}.dat" for b in ("train", "val", "test")]
             + ["adpd_uyum.dat", "adpd_rmse.dat", "adpd_ref.dat", "adpd_etiket.tex"], "Figure 8 (fig:adpd) real images (ADPD)"),
}


def run(script, *args, env=None):
    e = dict(os.environ, DVD_RESULTS=str(RES), DVD_BUILD=str(BUILD), **(env or {}))
    r = subprocess.run([sys.executable, str(script), *map(str, args)], env=e, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-2000:] + r.stderr[-4000:])
        raise SystemExit(f"FAILED: {script}")
    return r.stdout


def build_ledger(fresh=False):
    """results/ -> build/istatistik_y7.json -> build/evidence.json (6061 records). Returns the ledger path."""
    out = BUILD / "evidence.json"
    if out.exists() and not fresh:
        return out
    BUILD.mkdir(parents=True, exist_ok=True)
    iy = BUILD / "istatistik_y7.json"
    run(REPO / "scripts/evidence/istatistik_y7.py", env={"IY_CIKTI": str(iy)})
    run(REPO / "scripts/evidence/kanit_cikar.py", env={"IY_GIRDI": str(iy)})
    return out


def ledger(path=None):
    """anahtar (stable key) -> record."""
    return {r["anahtar"]: r for r in json.load(open(path or build_ledger()))["kayitlar"] if "anahtar" in r}


def build_tables():
    run(REPO / "scripts/evidence/build_tables.py", "--dil", "en", env={"KANIT_GIRDI": str(build_ledger())})


def same(a, b):
    a, b = Path(a), Path(b)
    return a.exists() and b.exists() and a.read_bytes() == b.read_bytes()


def reproduce_table(name):
    sub, stem, title = TABLES[name]
    build_tables()
    got, ref = BUILD / sub / f"{stem}.tex", PAPER / sub / f"{stem}.tex"
    print(f"{title}\n  generated: {got.relative_to(REPO)}\n  paper copy: {ref.relative_to(REPO)}")
    for line in got.read_text().splitlines():
        if "&" in line and "\\\\" in line and not line.startswith("%"):
            print("   ", line.replace("\\\\", "").strip())
    ok = same(got, ref)
    print(f"  identical to the paper's table: {'yes' if ok else 'NO'}")
    return 0 if ok else 1


def reproduce_figure(name):
    script, outs, title = FIGURES[name]
    build_ledger()                                   # figure data are read from the ledger (and adpd_kayma.dat written with it)
    run(REPO / "scripts/figures_data" / script)
    bad = [f for f in outs if not same(BUILD / "figures_data" / f, PAPER / "figures_data" / f)]
    print(f"{title}\n  {len(outs)} data file(s) in build/figures_data/, compared with results/paper/figures_data/")
    for f in bad:
        print(f"  DIFFERS: {f}")
    print(f"  identical to the paper's figure data: {'yes' if not bad else 'NO'}")
    return 0 if not bad else 1
