# -*- coding: utf-8 -*-
"""Ortak hat bilesenlerinin kare basina suresi (FPS raporu icin): YOLO tespiti (canliyla ayni dedektor/imgsz) ve ZNCC stereo eslestirme.
Kayit (ASL) karelerinden N kare; ilk --isinma kare sayilmaz; GPU senkronize edilerek olculur.
Kullanim: CUDA_VISIBLE_DEVICES=<4060Ti> python cs_hiz_olc.py KOSU [KOSU ...] [--n 300] --cikti hiz.json
Not: canli sistemin uctan uca FPS'i summary.json tracking_stats (cam_loop) ile ayrica raporlanir; orada darbogaz simulatorden goruntu alma.
"""
import argparse, csv, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kosular", nargs="+"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--isinma", type=int, default=20)
    ap.add_argument("--cikti", required=True); ap.add_argument("--dedektor", default=None); ap.add_argument("--imgsz", type=int, default=None)
    a = ap.parse_args()
    rota = json.load(open(os.path.join(a.kosular[0], "parkur.json")))
    if a.dedektor or rota.get("dedektor"):
        os.environ["DEDEKTOR"] = a.dedektor or rota["dedektor"]
    from asl_replay import load_teacher
    import cv2, torch
    from ultralytics import YOLO
    T = load_teacher()
    if a.imgsz or rota.get("yolo_imgsz"):
        T.YOLO_IMG_SIZE_EUROC = int(a.imgsz or rota["yolo_imgsz"])
    model = YOLO(os.path.join(ROOT, "drone_detection", T.DEDEKTOR, "weights", "best.pt"))
    det, zncc = [], []
    for d in a.kosular:
        mav = os.path.join(d, "asl", "mav0")
        c0 = [r for r in csv.reader(open(os.path.join(mav, "cam0", "data.csv"))) if r and not r[0].startswith("#")]
        c1 = {r[0]: r[1] for r in csv.reader(open(os.path.join(mav, "cam1", "data.csv"))) if r and not r[0].startswith("#")}
        idx = np.linspace(0, len(c0) - 1, min(len(c0), a.n + a.isinma)).astype(int)
        for k, i in enumerate(idx):
            L = cv2.imread(os.path.join(mav, "cam0", "data", c0[i][1])); R = cv2.imread(os.path.join(mav, "cam1", "data", c1[c0[i][0]]))
            torch.cuda.synchronize(); t0 = time.perf_counter()
            _, box, _ = T.perform_object_tracking(L.copy(), model)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            if box is not None:
                x1, y1, x2, y2 = [int(v) for v in box[:4]]
                t2 = time.perf_counter(); T.zncc_match_right_roi(L, R, (x1, y1, x2, y2)); t3 = time.perf_counter()
                if k >= a.isinma:
                    zncc.append(t3 - t2)
            if k >= a.isinma:
                det.append(t1 - t0)
    oz = {"gpu": torch.cuda.get_device_name(0), "dedektor": T.DEDEKTOR, "imgsz": T.YOLO_IMG_SIZE_EUROC, "n_det": len(det), "n_zncc": len(zncc),
          "tespit_ms_medyan": round(1000 * float(np.median(det)), 2), "tespit_ms_ort": round(1000 * float(np.mean(det)), 2),
          "zncc_ms_medyan": round(1000 * float(np.median(zncc)), 3), "zncc_ms_ort": round(1000 * float(np.mean(zncc)), 3)}
    json.dump(oz, open(a.cikti, "w"), indent=1); print(json.dumps(oz, indent=1))


if __name__ == "__main__":
    main()
