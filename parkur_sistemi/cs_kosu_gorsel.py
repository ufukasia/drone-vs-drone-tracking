# -*- coding: utf-8 -*-
"""Bir parkur kosusunun gorsel ozeti (simulatorsuz, yalniz islemci): (1) cati haritasi uzerinde hedef ve takipci izleri (PNG),
(2) takipci sol kamerasindan video (MP4; ASL kaydi varsa), ustunde zaman, mesafe, tespit durumu ve kose haritasi.
Kullanim: python cs_kosu_gorsel.py KOSU [KOSU ...] [--hiz 2.0] [--genislik 752]
Cikti: KOSU/gorsel_iz.png, KOSU/gorsel_kamera.mp4
"""
import argparse, csv, json, os
import numpy as np
import cv2

HARITA = os.path.join(os.environ.get("DVD_DATA", "data"), "cati_haritasi.npz")


def harita_goruntusu():
    d = np.load(HARITA); h = np.where(np.isnan(d["z_ust"]), 999.0, -d["z_ust"])
    im = cv2.applyColorMap((np.clip(h / 80, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_BONE)
    return im, float(d["x0"]), float(d["y0"]), float(d["hucre"])


def piksel(x, y, x0, y0, c, n):
    return int((y - y0) / c), n - 1 - int((x - x0) / c)        # sutun = dogu, satir = kuzey yukari


def iz_png(kosu, tel, im0, x0, y0, c):
    im = im0[::-1].copy(); n = im.shape[0]
    T = np.array([[float(r["target_x"]), float(r["target_y"])] for r in tel]); F = np.array([[float(r["follower_x"]), float(r["follower_y"])] for r in tel])
    for P, renk in ((T, (0, 0, 255)), (F, (255, 200, 0))):
        pts = np.array([piksel(x, y, x0, y0, c, n) for x, y in P], np.int32)
        cv2.polylines(im, [pts], False, renk, 2)
        cv2.circle(im, tuple(pts[0]), 6, renk, 2)
    xs, ys = np.r_[T[:, 0], F[:, 0]], np.r_[T[:, 1], F[:, 1]]
    a, b = piksel(xs.min() - 25, ys.min() - 25, x0, y0, c, n), piksel(xs.max() + 25, ys.max() + 25, x0, y0, c, n)
    j0, j1 = sorted((max(0, a[0]), min(n, b[0]))); i0, i1 = sorted((max(0, a[1]), min(n, b[1])))
    kes = im[i0:i1, j0:j1]
    olcek = 900 / max(kes.shape[:2]); kes = cv2.resize(kes, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_NEAREST)
    cv2.putText(kes, "kirmizi: hedef  mavi: takipci  daire: baslangic  (kuzey yukari)", (10, 25), 0, 0.6, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(kosu, "gorsel_iz.png"), kes)


def kamera_mp4(kosu, tel, hiz, gen):
    mav = os.path.join(kosu, "asl", "mav0")
    if not os.path.isdir(mav):
        return False
    c0 = [r for r in csv.reader(open(os.path.join(mav, "cam0", "data.csv"))) if r and not r[0].startswith("#")]
    if not c0:
        return False
    t0 = int(c0[0][0]); tt = np.array([float(r["t"]) for r in tel]); gap = np.array([float(r["gap_m"]) for r in tel])
    det = [r.get("detected") == "True" for r in tel]
    s = json.load(open(os.path.join(kosu, "summary.json"))) if os.path.exists(os.path.join(kosu, "summary.json")) else {}
    bas = s.get("mission_start_epoch")
    fps_kayit = len(c0) / max(1e-6, (int(c0[-1][0]) - t0) / 1e9)
    vw = cv2.VideoWriter(os.path.join(kosu, "gorsel_kamera.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), min(30.0, fps_kayit * hiz), (gen, int(gen * 480 / 752)))
    for r in c0:
        im = cv2.imread(os.path.join(mav, "cam0", "data", r[1]))
        if im is None:
            continue
        t_ep = int(r[0]) / 1e9
        t_g = t_ep - bas if bas else (int(r[0]) - t0) / 1e9
        k = int(np.clip(np.searchsorted(tt, t_g), 0, len(tt) - 1))
        yazi = f"t={t_g:6.1f} s  mesafe={gap[k]:5.1f} m  {'TESPIT' if det[k] else 'tespit yok'}"
        cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(im, yazi, (8, 19), 0, 0.6, (255, 255, 255), 1)
        vw.write(cv2.resize(im, (gen, int(gen * 480 / 752))))
    vw.release(); return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("kosular", nargs="+"); ap.add_argument("--hiz", type=float, default=2.0)
    ap.add_argument("--genislik", type=int, default=752)
    a = ap.parse_args(); im0, x0, y0, c = harita_goruntusu()
    for k in a.kosular:
        tel = list(csv.DictReader(open(os.path.join(k, "telemetry.csv"))))
        iz_png(k, tel, im0, x0, y0, c)
        v = kamera_mp4(k, tel, a.hiz, a.genislik)
        print(k, "iz.png", "video" if v else "video yok (ASL kaydi yok)", flush=True)


if __name__ == "__main__":
    main()
