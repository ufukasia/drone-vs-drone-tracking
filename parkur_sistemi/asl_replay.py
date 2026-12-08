# -*- coding: utf-8 -*-
"""ASL kaydi uzerinde deterministik OLCUM seviyesi yeniden oynatma.

Canli kosu tekrarlanamaz ve yavastir; olcum hatalari (kutu merkezi, gorunur genislik,
kismi kutu / arka plan yakalama, stereo eslestirme) ise kare kare ve AYNI veriyle
incelenebilir. Bu arac bir kosunun asl/mav0 kaydini okur ve her karede:
  - dedektor + izleyici (perform_object_tracking, canliyla ayni kod),
  - ZNCC stereo disparity (zncc_match_right_roi),
  - goruntu anina hizalanmis GT (takipci ve hedef pozu, hizla geri tasinmis),
  - hedefin GORELI bakis acisi (aspect: hedef burnu ile gorus hatti arasi aci)
hesaplar ve kare tablosu (CSV) uretir. Analizler (ozet) ayni dosyada.

GT yalniz DEGERLENDIRME icindir. Mono icin W/H, hibrit kurala uygun bicimde ilk
stereo olcumlerinden ogrenilir (GT'den degil).

Kullanim:
  python parkur_sistemi/asl_replay.py <kosu_dizini> [--out kareler.csv] [--max N]
"""
import argparse
import csv
import importlib.util
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stereo_candidates  # noqa: E402


def load_teacher():
    path = os.environ.get("TEACHER_PATH", os.path.join(ROOT, "drone vs drone.py"))
    spec = importlib.util.spec_from_file_location("teacher_replay", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def quat_to_R(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def read_gt(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    return a[:, 0].astype(np.int64), a[:, 1:4], a[:, 4:8], a[:, 8:11]


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def replay(run_dir, T, max_frames=None):
    import cv2
    from ultralytics import YOLO
    mav = os.path.join(run_dir, "asl", "mav0")
    cam0 = [r for r in csv.reader(open(os.path.join(mav, "cam0", "data.csv"))) if r and not r[0].startswith("#")]
    cam1 = {r[0]: r[1] for r in csv.reader(open(os.path.join(mav, "cam1", "data.csv"))) if r and not r[0].startswith("#")}
    tf, pf, qf, vf = read_gt(os.path.join(mav, "state_groundtruth_estimate0", "data.csv"))
    tt, pt, qt, vt = read_gt(os.path.join(mav, "target_groundtruth0", "data.csv"))
    n = min(len(cam0), len(tf), len(tt))
    if max_frames:
        n = min(n, max_frames)
    model_path = next(os.path.join(ROOT, "drone_detection", c, "weights", "best.pt") for c in T.DETECTOR_CANDIDATES
                      if os.path.exists(os.path.join(ROOT, "drone_detection", c, "weights", "best.pt")))
    model = YOLO(model_path)
    print(f"[Replay] model {model_path}, {n} kare")
    # Ic parametreler KAYDIN KENDISINDEN (sensor.yaml). Modulun varsayilan CAMERA_FOV'u
    # (102.43, eski 1080p) canlida parkur ortami tarafindan simulatorden duzeltilir; burada da sart.
    import re
    yml = open(os.path.join(mav, "cam0", "sensor.yaml"), encoding="utf-8").read()
    fu, fv, cx, cy = [float(v) for v in re.search(r"intrinsics:\s*\[([^\]]+)\]", yml).group(1).split(",")]
    res_w = int(re.search(r"resolution:\s*\[(\d+)", yml).group(1))
    T.CAMERA_FOV = math.degrees(2 * math.atan(res_w / (2 * fu)))
    f = T.compute_focal_length_px(res_w, T.CAMERA_FOV)
    assert abs(f - fu) < 1e-3, (f, fu)
    print(f"[Replay] f={f:.3f} px (FOV {T.CAMERA_FOV:.4f}), c=({cx:.1f},{cy:.1f})")
    b = T.STEREO_BASELINE_M
    lever = np.array([T.CAM_OFFSET_X_BODY, T.CAM_OFFSET_Y_BODY, 0.0])
    # takipci yaw hizi (ardisik GT yonelimlerinden) -> yonelimi goruntu anina geri tasimak icin
    yaws = np.unwrap([yaw_of(quat_to_R(*q)) for q in qf[:n]])
    tsec = tf[:n] * 1e-9
    wz = np.gradient(yaws, tsec) if n > 2 else np.zeros(n)
    rows = []
    for i in range(n):
        t_img = int(cam0[i][0])
        L = cv2.imread(os.path.join(mav, "cam0", "data", cam0[i][1]))
        Rimg = cam1.get(cam0[i][0])
        R_ = cv2.imread(os.path.join(mav, "cam1", "data", Rimg)) if Rimg else None
        if L is None:
            continue
        # --- GT goruntu aninda ---
        dtf = (tf[i] - t_img) * 1e-9; dtt = (tt[i] - t_img) * 1e-9
        p_f = pf[i] - vf[i] * dtf; p_t = pt[i] - vt[i] * dtt
        Rwb = quat_to_R(*qf[i]) @ rz(-wz[i] * dtf)
        d_body = Rwb.T @ (p_t - p_f)
        cam = np.array([d_body[1] - lever[1], d_body[2], d_body[0] - lever[0]])   # X sag, Y asagi, Z ileri
        Rwt = quat_to_R(*qt[i])
        los = p_t - p_f
        # bakis acisi: hedef burnu (govde x) ile takipciden hedefe gorus hatti arasi yatay aci
        nose = Rwt[:, 0]
        aspect = math.degrees(math.atan2(nose[0] * los[1] - nose[1] * los[0], nose[0] * los[0] + nose[1] * los[1]))
        # --- dedektor (canliyla ayni izleyici) ---
        _, box, _ = T.perform_object_tracking(L.copy(), model)
        fresh = bool(getattr(T, "TARGET_BOX_FRESH", True))
        row = {"i": i, "t_ns": t_img, "gt_X": cam[0], "gt_Y": cam[1], "gt_Z": cam[2], "aspect_deg": aspect,
               "gt_u": f * cam[0] / cam[2] + cx if cam[2] > 0.5 else np.nan,
               "gt_v": f * cam[1] / cam[2] + cy if cam[2] > 0.5 else np.nan,
               "follower_wz_dps": math.degrees(wz[i])}
        if box is not None and fresh:
            x1, y1, x2, y2 = [float(v) for v in box]
            row.update({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": x2 - x1, "h": y2 - y1,
                        "uc": 0.5 * (x1 + x2), "vc": 0.5 * (y1 + y2)})
            if R_ is not None:
                o = T.zncc_match_right_roi(L, R_, (int(x1), int(y1), int(x2), int(y2)))
                if o[0] is not None and o[0] > 0:
                    row["disp"] = float(o[0]); row["Z_st"] = f * b / float(o[0])
                fg = stereo_candidates.zncc_fg(T, L, R_, (int(x1), int(y1), int(x2), int(y2)))
                if fg is not None:
                    row.update({"disp_fg": fg["disp"], "Z_fg": f * b / fg["disp"], "fg_spread": fg["spread"],
                                "fg_contam": int(fg["contaminated"]), "fg_n": fg["n_sub"], "fg_ncl": fg["n_cluster"]})
        rows.append(row)
        if i % 200 == 0:
            print(f"[Replay] {i}/{n}", flush=True)
    return rows, f


def summarize(rows, f, n_learn=20):
    """Gorunur genislik/yukseklik bakis acisi bagimliligi, kutu merkezi hatasi ve
    kismi kutu tespiti. W ve H ilk n_learn stereo olcumunden (GT'siz) ogrenilir."""
    R = [r for r in rows if "w" in r and np.isfinite(r["gt_Z"]) and r["gt_Z"] > 1]
    gZ = np.array([r["gt_Z"] for r in R]); w = np.array([r["w"] for r in R]); h = np.array([r["h"] for r in R])
    asp = np.array([r["aspect_deg"] for r in R])
    W_app = w * gZ / f; H_app = h * gZ / f
    du = np.array([r["uc"] - r["gt_u"] for r in R]); dv = np.array([r["vc"] - r["gt_v"] for r in R])
    st = [r for r in R if "Z_st" in r]
    learn = st[:n_learn]
    W0 = float(np.median([r["w"] * r["Z_st"] / f for r in learn])) if learn else np.nan
    H0 = float(np.median([r["h"] * r["Z_st"] / f for r in learn])) if learn else np.nan
    Zw = f * W0 / w; Zh = f * H0 / h
    ew = (Zw - gZ) / gZ; eh = (Zh - gZ) / gZ
    out = {"n_det": len(R), "n_stereo": len(st), "W0_learned": W0, "H0_learned": H0,
           "W_app_cv": float(np.std(W_app) / np.mean(W_app)), "H_app_cv": float(np.std(H_app) / np.mean(H_app)),
           "corr_W_app_abs_sin_aspect": float(np.corrcoef(W_app, np.abs(np.sin(np.radians(asp))))[0, 1]),
           "corr_H_app_abs_sin_aspect": float(np.corrcoef(H_app, np.abs(np.sin(np.radians(asp))))[0, 1]),
           "mono_w_relerr_med": float(np.median(ew)), "mono_w_relerr_iqr": float(np.subtract(*np.percentile(ew, [75, 25]))),
           "mono_h_relerr_med": float(np.median(eh)), "mono_h_relerr_iqr": float(np.subtract(*np.percentile(eh, [75, 25]))),
           "mono_w_bad10": float(np.mean(np.abs(ew) > 0.10)), "mono_h_bad10": float(np.mean(np.abs(eh) > 0.10)),
           "center_du_std_px": float(np.std(du)), "center_dv_std_px": float(np.std(dv)),
           "corr_du_sin_aspect": float(np.corrcoef(du, np.sin(np.radians(asp)))[0, 1])}
    if st:
        zs = np.array([r["Z_st"] for r in st]); gs = np.array([r["gt_Z"] for r in st])
        es = zs - gs
        out.update({"stereo_err_med_m": float(np.median(es)), "stereo_err_mad_m": float(1.4826 * np.median(np.abs(es - np.median(es)))),
                    "stereo_bad1m": float(np.mean(np.abs(es) > 1.0)), "stereo_rel_bad10": float(np.mean(np.abs(es / gs) > 0.10))})
    fgr = [r for r in R if "Z_fg" in r]
    if fgr:
        zf = np.array([r["Z_fg"] for r in fgr]); gf = np.array([r["gt_Z"] for r in fgr]); ef = zf - gf
        out.update({"fg_n": len(fgr), "fg_err_med_m": float(np.median(ef)),
                    "fg_err_mad_m": float(1.4826 * np.median(np.abs(ef - np.median(ef)))),
                    "fg_bad1m": float(np.mean(np.abs(ef) > 1.0)), "fg_rel_bad10": float(np.mean(np.abs(ef / gf) > 0.10)),
                    "fg_contam_rate": float(np.mean([r["fg_contam"] for r in fgr]))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max", type=int, default=None)
    a = ap.parse_args()
    import json
    pj = os.path.join(a.run_dir, "parkur.json")
    rota = json.load(open(pj, encoding="utf-8")) if os.path.exists(pj) else {}
    if rota.get("dedektor"):                    # canli kosuyla AYNI dedektor (City Sample parkurlari)
        os.environ["DEDEKTOR"] = rota["dedektor"]
    T = load_teacher()
    if rota.get("yolo_imgsz"):                  # canli kosuyla AYNI cikarim boyutu
        T.YOLO_IMG_SIZE_EUROC = int(rota["yolo_imgsz"])
    print(f"[Replay] dedektor {T.DEDEKTOR}, imgsz {T.YOLO_IMG_SIZE_EUROC}")
    rows, f = replay(a.run_dir, T, a.max)
    out = a.out or os.path.join(a.run_dir, "replay_frames.csv")
    keys = sorted({k for r in rows for k in r})
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    s = summarize(rows, f)
    for k, v in s.items():
        print(f"  {k:28s} {v:.4f}" if isinstance(v, float) else f"  {k:28s} {v}")
    print("->", out)


if __name__ == "__main__":
    main()
