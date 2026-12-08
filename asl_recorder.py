# -*- coding: utf-8 -*-
"""EuRoC MAV / ASL veri seti formatinda stereo + ground-truth kaydi.

Klasor yapisi (EuRoC ile ayni; target_groundtruth0 bu projeye ozgu ektir):

    <kok>/mav0/
        body.yaml
        cam0/  sensor.yaml  data.csv  data/<timestamp_ns>.png     (sol kamera)
        cam1/  sensor.yaml  data.csv  data/<timestamp_ns>.png     (sag kamera)
        state_groundtruth_estimate0/  sensor.yaml  data.csv       (takipci, drone1)
        target_groundtruth0/          sensor.yaml  data.csv       (hedef, drone2)

Cerceveler:
  - R (dunya): AirSim harita NED cercevesi (simGetObjectPose), metre.
  - B = S (govde): drone govde cercevesi FRD (x ileri, y sag, z asagi).
    EuRoC'ta govde = IMU cercevesidir; burada IMU kaydi yok, govde = drone.
  - Kamera: optik cerceve (x sag, y asagi, z ileri); T_BS kamera -> govde.
Zaman damgalari AirSim simulasyon saatidir (ns); cam0 ve cam1 ayni istekle
alindigi icin ayni zaman damgasini paylasir (EuRoC'taki gibi).

Gercek drone boyu ya da baska bir GT bilgisi algoritmaya GERI BESLENMEZ; bu
modul yalnizca diske yazar.
"""
import csv
import math
import os
import queue
import threading
import time

import cv2

# Kamera optik -> govde (FRD) donusu: z_cam = x_govde, x_cam = y_govde, y_cam = z_govde
R_BODY_FROM_CAM = ((0.0, 0.0, 1.0),
                   (1.0, 0.0, 0.0),
                   (0.0, 1.0, 0.0))

GT_HEADER = ["#timestamp", "p_RS_R_x [m]", "p_RS_R_y [m]", "p_RS_R_z [m]",
             "q_RS_w []", "q_RS_x []", "q_RS_y []", "q_RS_z []",
             "v_RS_R_x [m s^-1]", "v_RS_R_y [m s^-1]", "v_RS_R_z [m s^-1]",
             "b_w_RS_S_x [rad s^-1]", "b_w_RS_S_y [rad s^-1]", "b_w_RS_S_z [rad s^-1]",
             "b_a_RS_S_x [m s^-2]", "b_a_RS_S_y [m s^-2]", "b_a_RS_S_z [m s^-2]"]


def _matrix_yaml(rows):
    flat = [v for row in rows for v in row]
    body = ",\n         ".join(", ".join(f"{v:.6f}" for v in flat[i:i + 4]) for i in range(0, 16, 4))
    return f"  cols: 4\n  rows: 4\n  data: [{body}]\n"


def _t_bs(translation_xyz):
    r = R_BODY_FROM_CAM
    tx, ty, tz = translation_xyz
    return [[r[0][0], r[0][1], r[0][2], tx],
            [r[1][0], r[1][1], r[1][2], ty],
            [r[2][0], r[2][1], r[2][2], tz],
            [0.0, 0.0, 0.0, 1.0]]


IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


class AslRecorder:
    """Stereo kareleri ve GT'yi ayri bir yazici thread'iyle ASL formatina kaydeder."""

    def __init__(self, root, width, height, fov_deg, cam_positions_body,
                 grayscale=False, png_compression=1, max_queue=256):
        self.mav0 = os.path.join(str(root), "mav0")
        self.width, self.height = int(width), int(height)
        self.fu = (self.width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
        self.fv = self.fu  # AirSim kare piksel uretir
        self.cu, self.cv = self.width / 2.0, self.height / 2.0
        self.cam_positions = cam_positions_body  # {"cam0": (x,y,z), "cam1": (x,y,z)} govde FRD, m
        self.grayscale = grayscale
        self.png_params = [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)]
        self.queue = queue.Queue(maxsize=max_queue)
        self.dropped = 0
        self.frames = 0
        self.first_ns = self.last_ns = None
        for sub in ("cam0/data", "cam1/data", "state_groundtruth_estimate0", "target_groundtruth0"):
            os.makedirs(os.path.join(self.mav0, sub), exist_ok=True)
        self._files = {}
        self._writers = {}
        for name, header in (("cam0", ["#timestamp [ns]", "filename"]),
                             ("cam1", ["#timestamp [ns]", "filename"]),
                             ("state_groundtruth_estimate0", GT_HEADER),
                             ("target_groundtruth0", GT_HEADER)):
            f = open(os.path.join(self.mav0, name, "data.csv"), "w", newline="", encoding="utf-8")
            w = csv.writer(f)
            w.writerow(header)
            self._files[name], self._writers[name] = f, w
        self._write_static_yaml(rate_hz=20.0)
        self._thread = threading.Thread(target=self._run, name="asl_writer", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ yaml
    def _write_static_yaml(self, rate_hz):
        with open(os.path.join(self.mav0, "body.yaml"), "w", encoding="utf-8") as f:
            f.write("# Govde cercevesi: drone1 (takipci) FRD. EuRoC'tan fark: IMU kaydi yok.\n"
                    "comment: 'AirSim CityEnviron, drone-vs-drone parkur kaydi'\n")
        for cam in ("cam0", "cam1"):
            side = "sol (left_cam)" if cam == "cam0" else "sag (right_cam)"
            with open(os.path.join(self.mav0, cam, "sensor.yaml"), "w", encoding="utf-8") as f:
                f.write("#General sensor definitions.\n"
                        "sensor_type: camera\n"
                        f"comment: AirSim {side}, EuRoC VI-Sensor cozunurlugu; gurultusuz pinhole\n\n"
                        "# Sensor extrinsics wrt. the body-frame.\n"
                        "T_BS:\n" + _matrix_yaml(_t_bs(self.cam_positions[cam])) + "\n"
                        "# Camera specific definitions.\n"
                        f"rate_hz: {rate_hz:.2f}\n"
                        f"resolution: [{self.width}, {self.height}]\n"
                        "camera_model: pinhole\n"
                        f"intrinsics: [{self.fu:.6f}, {self.fv:.6f}, {self.cu:.6f}, {self.cv:.6f}] #fu, fv, cu, cv\n"
                        "distortion_model: radial-tangential\n"
                        "distortion_coefficients: [0.0, 0.0, 0.0, 0.0]\n")
        for name, who in (("state_groundtruth_estimate0", "takipci drone1"),
                          ("target_groundtruth0", "hedef drone2 (projeye ozgu ek)")):
            with open(os.path.join(self.mav0, name, "sensor.yaml"), "w", encoding="utf-8") as f:
                f.write("sensor_type: visual-inertial\n"
                        f"comment: AirSim ground truth, {who}; R = AirSim harita NED, S = govde FRD; "
                        "bias alanlari 0 (simulasyon)\n"
                        "T_BS:\n" + _matrix_yaml(IDENTITY))

    # ---------------------------------------------------------------- kayit
    def record(self, t_ns, img_left, img_right, gt_follower, gt_target):
        """gt_*: (t_ns, (px,py,pz), (qw,qx,qy,qz), (vx,vy,vz)) veya None. Bloklamaz."""
        if img_left is None or img_right is None:
            return
        try:
            self.queue.put_nowait((int(t_ns), img_left, img_right, gt_follower, gt_target))
        except queue.Full:
            self.dropped += 1

    def _gt_row(self, gt):
        t_ns, p, q, v = gt
        return [int(t_ns), *(f"{x:.6f}" for x in p), *(f"{x:.6f}" for x in q),
                *(f"{x:.6f}" for x in v), *(["0.0"] * 6)]

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                break
            t_ns, img_l, img_r, gt_f, gt_t = item
            name = f"{t_ns}.png"
            for cam, img in (("cam0", img_l), ("cam1", img_r)):
                out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if self.grayscale else img
                cv2.imwrite(os.path.join(self.mav0, cam, "data", name), out, self.png_params)
                self._writers[cam].writerow([t_ns, name])
            if gt_f is not None:
                self._writers["state_groundtruth_estimate0"].writerow(self._gt_row(gt_f))
            if gt_t is not None:
                self._writers["target_groundtruth0"].writerow(self._gt_row(gt_t))
            self.frames += 1
            self.first_ns = t_ns if self.first_ns is None else self.first_ns
            self.last_ns = t_ns

    def close(self):
        self.queue.put(None)
        self._thread.join(timeout=60)
        for f in self._files.values():
            f.close()
        rate = 20.0
        if self.frames > 1 and self.last_ns > self.first_ns:
            rate = (self.frames - 1) / ((self.last_ns - self.first_ns) * 1e-9)
        self._write_static_yaml(rate_hz=rate)
        return {"frames": self.frames, "dropped": self.dropped, "rate_hz": rate, "path": self.mav0}


def airsim_gt(client, vehicle):
    """(t_ns, p, q, v): konum/yonelim harita NED (simGetObjectPose), hiz kinematikten."""
    pose = client.simGetObjectPose(vehicle)
    state = client.getMultirotorState(vehicle_name=vehicle)
    p, q = pose.position, pose.orientation
    v = state.kinematics_estimated.linear_velocity
    return (int(state.timestamp), (p.x_val, p.y_val, p.z_val),
            (q.w_val, q.x_val, q.y_val, q.z_val), (v.x_val, v.y_val, v.z_val))
