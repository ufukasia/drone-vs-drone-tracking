# -*- coding: utf-8 -*-
"""Kosu ciktilarini temizler: parkur_sonuclari altinda YALNIZ en son kosu dizini (ve istenirse
son N dakikada degisenler) kalir; sha/ (arama durumu) ve KEEP isaret dosyasi olan dizinler
korunur. camera_images/frame_log_*.csv arsivleri silinir.

Guvenlik: yalniz parkur_sonuclari'nin DOGRUDAN alt dizinleri, adi YYYYMMDD_HHMMSS_ kalibina
uyanlar silinir; her yol gercek yol olarak dogrulanir.

Kullanim:
  python parkur_sistemi/cleanup_outputs.py [--keep-recent-min 30] [--dry-run]
"""
import argparse
import os
import re
import shutil
import stat
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.realpath(os.path.join(ROOT, "parkur_sonuclari"))
RUN_RE = re.compile(r"^\d{8}_\d{6}_")


def _onerr(func, path, exc):
    # OneDrive salt-okunur / kilitli dizin: yaz izni verip yeniden dene
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def run_dirs():
    out = []
    for name in os.listdir(RESULTS):
        p = os.path.realpath(os.path.join(RESULTS, name))
        if os.path.isdir(p) and RUN_RE.match(name) and os.path.dirname(p) == RESULTS:
            out.append((name, p))
    return sorted(out)


def prune(keep_recent_min=0.0, keep_last=1, dry_run=False, exclude=(), log=print):
    runs = run_dirs()
    keep = {n for n, _ in runs[-keep_last:]} if keep_last > 0 else set()
    now = time.time()
    freed, removed = 0, 0
    for name, p in runs:
        if name in keep or name in exclude or os.path.exists(os.path.join(p, "KEEP")):
            continue
        # Calisan kosu (ACTIVE isareti, ornegin sonuc grafigi hala acik): silinmez. Cokmus kosunun bayat
        # isareti 2 saat sonra yok sayilir. (6 Eki: acik grafik penceresindeki kosunun dosyalari silinmisti.)
        act = os.path.join(p, "ACTIVE")
        if os.path.exists(act) and now - os.path.getmtime(act) < 2 * 3600:
            continue
        if keep_recent_min > 0 and now - os.path.getmtime(p) < keep_recent_min * 60:
            continue
        assert os.path.dirname(p) == RESULTS and RUN_RE.match(os.path.basename(p)), p
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs)
        if not dry_run:
            shutil.rmtree(p, onerror=_onerr)
        freed += size; removed += 1
    cam = os.path.join(ROOT, "camera_images")
    arch = [f for f in os.listdir(cam) if re.match(r"^frame_log_\d{8}_\d{6}\.csv$", f)] if os.path.isdir(cam) else []
    if not dry_run:
        for f in arch:
            os.remove(os.path.join(cam, f))
    log(f"[Temizlik] {'(deneme) ' if dry_run else ''}{removed} kosu dizini silindi, {freed / 1e9:.2f} GB; "
        f"{len(arch)} frame_log arsivi; kalan kosu dizini: {len(run_dirs()) if not dry_run else len(runs) - removed}")
    return removed, freed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-recent-min", type=float, default=0.0)
    ap.add_argument("--keep-last", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    prune(a.keep_recent_min, a.keep_last, a.dry_run)
