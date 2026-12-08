# -*- coding: utf-8 -*-
"""Cevrimdisi FILTRE yeniden oynatma (deterministik, acik dongu).

asl_replay.py'nin urettigi replay_frames.csv (kutu, stereo menzil, goruntu anina hizali GT)
ve ASL'deki takipci ego durumu (konum/yonelim/hiz: SimpleFlight'ta kinematics_estimated ile
ayni) kullanilarak fuzyon EKF'i GORUNTU ZAMANINDA (gecikme 0: degerlendirme cekim anindadir)
calistirilir. Boylece filtre model secenekleri (surec gurultusu, cerceve, GM, kapi ...)
ayni veriyle, saniyeler icinde karsilastirilir. Kapali dongu (kontrol) etkileri YOKTUR;
son dogrulama canli kosuyla yapilir.

Olcum olusturma canli koda esdegerdir:
  stereo: Z = f b / d, X = (u_c - c_x) Z / f, Y = (v_c - c_y) Z / f  (kamera) -> govde
  mono  : Z = f W0 / w (W0: ilk 20 stereo olcumunden, GT'siz) -> govde, W0 tabaninda
  sigmalar: measurement_sigma_xyz (canliyla ayni)
Kullanim:
  python parkur_sistemi/filter_replay.py <kosu_dizini> [<kosu_dizini> ...] [--set AD=deger ...]
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asl_replay import load_teacher, quat_to_R, read_gt, rz  # noqa: E402


def build_inputs(run_dir, T, n_learn=20, frames_csv=None):
    mav = os.path.join(run_dir, "asl", "mav0")
    tf, pf, qf, vf = read_gt(os.path.join(mav, "state_groundtruth_estimate0", "data.csv"))
    rows = list(csv.DictReader(open(frames_csv or os.path.join(run_dir, "replay_frames.csv"), encoding="utf-8")))
    f = T.compute_focal_length_px(752, T.CAMERA_FOV); cx, cy = 376.0, 240.0; b = T.STEREO_BASELINE_M
    yaws = np.unwrap([math.atan2(quat_to_R(*q)[1, 0], quat_to_R(*q)[0, 0]) for q in qf])
    wz = np.gradient(yaws, tf * 1e-9)
    st = [r for r in rows if r.get("Z_st") and r.get("w")]
    W0 = float(np.median([float(r["w"]) * float(r["Z_st"]) / f for r in st[:n_learn]]))
    out = []
    for r in rows:
        i = int(r["i"]); t = int(r["t_ns"]) * 1e-9
        dtf = (tf[i] * 1e-9) - t
        R_wb = quat_to_R(*qf[i]) @ rz(-wz[i] * dtf)
        v_f = vf[i]
        gt_cam = np.array([float(r["gt_X"]), float(r["gt_Y"]), float(r["gt_Z"])])
        gt_body = T._cam_to_body(gt_cam)
        stereo = mono = Rs = Rm = None
        if r.get("w"):
            uc, vc, w = float(r["uc"]), float(r["vc"]), float(r["w"])
            if r.get("Z_st"):
                Z = float(r["Z_st"]); cam = np.array([(uc - cx) * Z / f, (vc - cy) * Z / f, Z])
                stereo = T._cam_to_body(cam)
                Rs = T._sigma_cam_to_R_body(T.measurement_sigma_xyz(Z, f, True, disp_sigma_px=T.ZNCC_DISP_SIGMA_PX))
            Zm = f * W0 / w; cam = np.array([(uc - cx) * Zm / f, (vc - cy) * Zm / f, Zm])
            mono = T._cam_to_body(cam)
            Rm = T._sigma_cam_to_R_body(T.measurement_sigma_xyz(Zm, f, False, target_width_m=W0))
        out.append({"t": t, "R_wb": R_wb, "v_f": v_f, "gt": np.array(gt_body), "stereo": stereo, "mono": mono,
                    "Rs": Rs, "Rm": Rm})
    return out, W0


def run_filter(T, inputs, frame="world", stereo_every=1, q=1.5, delay=0.0, loop_hz=0.0,
               sensors="both", stereo_period_s=0.0, n_init=20):
    """sensors: both | stereo | mono_init. stereo_period_s > 0: seyrek stereo (ilk n_init stereo
    ornegi W/k ogrenimi icin her kare, sonra en az stereo_period_s aralikla) — canli koddaki
    STEREO_DUTY_CYCLE / mono_init kurallariyla ayni."""
    clock = [inputs[0]["t"]]
    real_time = T.time.time
    T.time.time = lambda: clock[0]
    try:
        est = T.FusionWorldEstimator(process_sigma=q) if frame == "world" else T.FusionStateEstimator(process_sigma=q)
        est.last_time = clock[0]
        res = []
        prev_yaw = None
        n_st, last_st = 0, -1e9
        for k, x in enumerate(inputs):
            if loop_hz > 0 and k > 0:
                # canli kontrol dongusu: kareler arasinda olcumsuz tahmin adimlari
                tn = clock[0] + 1.0 / loop_hz
                while tn < x["t"] + delay - 1e-6:
                    clock[0] = tn
                    if hasattr(est, "set_ego"):
                        est.set_ego(inputs[k - 1]["R_wb"], inputs[k - 1]["v_f"])
                    est.update_fusion()
                    tn += 1.0 / loop_hz
            clock[0] = x["t"] + delay        # canli: olcum cekimden delay sonra islenir
            if hasattr(est, "set_ego"):
                est.set_ego(x["R_wb"], x["v_f"])
            yaw = math.atan2(x["R_wb"][1, 0], x["R_wb"][0, 0])
            if frame != "world" and prev_yaw is not None:
                est.rotate_yaw(math.atan2(math.sin(yaw - prev_yaw), math.cos(yaw - prev_yaw)))
            prev_yaw = yaw
            st = x["stereo"] if (x["stereo"] is not None and k % stereo_every == 0) else None
            if st is not None and n_st >= n_init:
                if sensors == "mono_init":
                    st = None                                   # ilklendirme bitti: yalniz mono
                elif stereo_period_s > 0 and x["t"] - last_st < stereo_period_s:
                    st = None                                   # seyrek stereo: henuz zamani degil
            if st is not None:
                n_st += 1; last_st = x["t"]
            mono = None if sensors == "stereo" else x["mono"]
            if st is None and mono is None:
                est.update_fusion()
                continue
            kw = {"R_cap": x["R_wb"], "v_f_cap": x["v_f"]} if frame == "world" else {}
            if frame != "world" and delay > 0:
                # govde cercevesinde canli kod olcumu cekim->simdi yaw farki kadar dondurur;
                # burada ego yaw'i delay boyunca sabit kabul edilir (fark ihmal)
                pass
            p = est.update_fusion(mono=mono, R_mono=x["Rm"], stereo=st, R_stereo=x["Rs"], delay_s=delay, **kw)
            pe, Pp = est.state_at(delay, 0.0)
            res.append((x["t"], np.asarray(pe) - x["gt"], np.sqrt(np.diag(Pp))))
        return res
    finally:
        T.time.time = real_time


def metrics(res):
    t = np.array([r[0] for r in res]); t -= t[0]
    E = np.array([r[1] for r in res]); S = np.array([r[2] for r in res])
    b = E.mean(0); z2 = ((E - b) / S) ** 2
    seg = lambda a, c: float(np.mean(E[(t >= a) & (t < c), 0])) if np.any((t >= a) & (t < c)) else float("nan")
    return {"rmse3d": float(np.sqrt(np.mean(np.sum(E ** 2, 1)))), "bias_x": float(b[0]),
            "nees_unb": float(z2.sum(1).mean()), "in95": float(np.mean(z2.sum(1) < 7.81)),
            "z2": z2.mean(0), "ex_2_4s": seg(2, 4), "ex_after8": seg(8, 1e9)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--set", nargs="*", default=[], help="modul degiskeni AD=deger (float/bool/str)")
    ap.add_argument("--frame", default="world")
    ap.add_argument("--stereo-every", type=int, default=1)
    ap.add_argument("--q", type=float, default=1.5, help="surec gurultusu (ivme sigma, m/s^2); canli varsayilan 1.5")
    ap.add_argument("--delay", type=float, default=0.0, help="olcum isleme gecikmesi (s); canli ~0.09")
    ap.add_argument("--loop-hz", type=float, default=0.0, help="kareler arasi olcumsuz tahmin adimi hizi (canli kontrol dongusu)")
    a = ap.parse_args()
    T = load_teacher(); T.CAMERA_FOV = 78.6891
    for kv in a.set:
        k, v = kv.split("=", 1)
        old = getattr(T, k)
        setattr(T, k, (v == "1") if isinstance(old, bool) else type(old)(v) if old is not None else v)
    for d in a.runs:
        inp, W0 = build_inputs(d, T)
        m = metrics(run_filter(T, inp, a.frame, a.stereo_every, a.q, a.delay, a.loop_hz))
        print(f"{os.path.basename(d.rstrip('/'))[16:42]:26s} W0 {W0:.3f} | RMSE {m['rmse3d']:.2f} | bias x {m['bias_x']:+.2f} | "
              f"yansiz NEES {m['nees_unb']:.2f} %{100*m['in95']:.0f} | z2 {np.round(m['z2'], 2)} | x 2-4s {m['ex_2_4s']:+.2f} | x 8s+ {m['ex_after8']:+.2f}")


if __name__ == "__main__":
    main()
