#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Elastic-Tracker <-> AirSim (Colosseum, City Sample) koprusu (ROS Noetic, konteynerde).

Cerceve: AirSim ortak NED (drone1 dogus) -> ROS dunyasi W = S*NED, S = diag(1,-1,-1) (x kuzey, y bati, z yukari); govde FRD -> FLU.
Yayinlar:  /drone0/odom (50 Hz), /drone0/depth (32FC1 m, ~10 Hz, sol kamera), hedef (--hedef kahin: /target_ekf_odom = drone2 GT; 30 Hz)
           (--hedef bizim, E2 capraz zincir 08.12.2026: /target_ekf_odom = BIZIM algi+kestirim zincirimizin hedef durumu; ana makinedeki
            parkur_sistemi/cs_kestirimci_sarmal.py'den UDP, ortak NED -> W; gelen her kestirim bir kez yayinlanir (~20 Hz), kestirim
            gelmezse/eskiyse yayin yok; planlayici ekf:=false ile bunu dogrudan hedef alir)
Dinler:    /drone0/position_cmd (traj_server) -> AirSim moveByVelocity (ileri besleme hiz + Kp * konum hatasi), yaw
Akis:      parkur kosucusu (run_parkur --harici-takipci) dronlari baslangica koyar ve <kosu>/GOREV_BASLADI yazar -> kopru /triger yayinlar
           ve takipciyi surmeye baslar; <kosu>/summary.json gorunce durur.
Kullanim (konteynerde): python3 kopru.py --kosu-kok /sonuc --hedef kahin|dis|bizim   (konteyner_baslat.sh bizim -> ekf:=false + --hedef bizim)
"""
import argparse, glob, math, os, sys, threading, time
import numpy as np
sys.path.insert(0, "/airsim_client")
import airsim  # noqa: E402
import rospy  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from quadrotor_msgs.msg import PositionCommand  # noqa: E402
from object_detection_msgs.msg import BoundingBox, BoundingBoxes  # noqa: E402
import json, socket  # noqa: E402,E401

S = np.diag([1.0, -1.0, -1.0])
OFS2 = np.array([5.0, 0.0, 0.0])        # drone2 yerel -> ortak NED (dogus farki; parkur_runtime ofsetiyle ayni)


def q2R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R2q(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return w, x, y, z


def odom_msg(stamp, p_ned, q, v_ned, frame="world"):
    m = Odometry(); m.header.stamp = stamp; m.header.frame_id = frame
    p = S @ p_ned; v = S @ v_ned
    R = S @ q2R(q.w_val, q.x_val, q.y_val, q.z_val) @ S
    w, x, y, z = R2q(R)
    m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = p
    m.pose.pose.orientation.w, m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z = w, x, y, z
    m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z = v
    return m


def hedef_msg(stamp, p_ned, v_ned, frame="world"):
    """Konum + hiz (ortak NED) -> W cercevesinde Odometry; yonelim birim (hedef yonelimi kestirilmiyor)."""
    m = Odometry(); m.header.stamp = stamp; m.header.frame_id = frame
    p = S @ np.asarray(p_ned, dtype=float); v = S @ np.asarray(v_ned, dtype=float)
    m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = (float(q) for q in p)
    m.pose.pose.orientation.w, m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z = 1.0, 0.0, 0.0, 0.0
    m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z = (float(q) for q in v)
    return m


def vec(v):
    return np.array([v.x_val, v.y_val, v.z_val])


class Kopru:
    def __init__(self, a):
        self.a = a; self.cmd = None; self.cmd_t = 0.0; self.aktif = False; self.dur = False
        self.kosu = None; self.son_cmd_say = 0
        self.pub_odom = rospy.Publisher("/drone0/odom", Odometry, queue_size=10)
        self.pub_depth = rospy.Publisher("/drone0/depth", Image, queue_size=2)
        self.pub_hedef = rospy.Publisher(a.hedef_konu, Odometry, queue_size=10)
        self.pub_triger = rospy.Publisher("/triger", PoseStamped, queue_size=1, latch=True)
        rospy.Subscriber("/drone0/position_cmd", PositionCommand, self.cb_cmd, queue_size=10)
        self.pub_kutu = rospy.Publisher("/drone0/yolo_bboxes", BoundingBoxes, queue_size=5); self.kutu_say = 0
        self.bizim_yayin = self.bizim_eski = self.bizim_gecersiz = 0     # --hedef bizim sayaclari (diger kiplerde 0 kalir)

    def istemci(self):
        c = airsim.MultirotorClient(timeout_value=30); c.confirmConnection(); return c

    def cb_cmd(self, m):
        self.cmd = m; self.cmd_t = time.time(); self.son_cmd_say += 1

    def dongu_odom(self):
        c = self.istemci(); r = rospy.Rate(50)
        while not rospy.is_shutdown() and not self.dur:
            k = c.getMultirotorState(vehicle_name="drone1").kinematics_estimated
            self.p1 = vec(k.position); self.v1 = vec(k.linear_velocity)
            self.pub_odom.publish(odom_msg(rospy.Time.now(), self.p1, k.orientation, self.v1))
            r.sleep()

    def dongu_hedef(self):
        if self.a.hedef != "kahin":
            return
        c = self.istemci(); r = rospy.Rate(30)
        while not rospy.is_shutdown() and not self.dur:
            k = c.getMultirotorState(vehicle_name="drone2").kinematics_estimated
            self.pub_hedef.publish(odom_msg(rospy.Time.now(), vec(k.position) + OFS2, k.orientation, vec(k.linear_velocity)))
            r.sleep()

    def dongu_kutu(self):
        """--hedef dis: ana makinedeki dedektor_yayinci.py'den UDP ile gelen kutu -> BoundingBoxes (yazarlarin target_ekf girdisi)."""
        if self.a.hedef != "dis":
            return
        so = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); so.bind(("127.0.0.1", self.a.port)); so.settimeout(0.5)
        while not rospy.is_shutdown() and not self.dur:
            try:
                k = json.loads(so.recv(4096).decode())
            except socket.timeout:
                continue
            m = BoundingBoxes(); m.header.stamp = rospy.Time.now(); m.header.frame_id = "cam"; m.image_header = m.header
            b = BoundingBox(); b.probability = k["conf"]; b.xmin, b.ymin, b.xmax, b.ymax = (int(round(k[q])) for q in ("x1", "y1", "x2", "y2"))
            b.id = int(k.get("sinif", 0)); b.Class = "drone"
            m.bounding_boxes = [b]; self.pub_kutu.publish(m); self.kutu_say += 1

    def dongu_bizim(self):
        """--hedef bizim (E2): ana makinedeki cs_kestirimci_sarmal.py'den UDP ile gelen hedef kestirimi (ortak NED p, v; zaman damgali)
        -> W cercevesinde Odometry (/target_ekf_odom). Kahin kipiyle ayni cerceve (W = S*NED); yonelim birim (yazarlarin target_ekf'i gibi).
        Yalniz gelen kestirim yayinlanir: kestirim yoksa/eskiyse (yas > --bizim-maks-yas) yayin yok. Diger kiplerde hicbir sey yapmaz."""
        if self.a.hedef != "bizim":
            return
        so = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); so.bind(("127.0.0.1", self.a.port)); so.settimeout(0.5)
        while not rospy.is_shutdown() and not self.dur:
            try:
                k = json.loads(so.recv(65536).decode())
            except socket.timeout:
                continue
            except ValueError:
                self.bizim_gecersiz += 1; continue
            try:
                if k.get("tur") != "bizim_kestirim":
                    raise ValueError("tur")
                t = float(k["t"]); p = np.array(k["p"], dtype=float).reshape(3); v = np.array(k["v"], dtype=float).reshape(3)
                if not (math.isfinite(t) and np.all(np.isfinite(p)) and np.all(np.isfinite(v))):
                    raise ValueError("sonlu degil")
            except (AttributeError, KeyError, TypeError, ValueError):
                self.bizim_gecersiz += 1; continue
            yas = time.time() - t
            if yas > self.a.bizim_maks_yas or yas < -0.5:
                self.bizim_eski += 1; continue
            self.pub_hedef.publish(hedef_msg(rospy.Time.from_sec(t), p, v)); self.bizim_yayin += 1

    def dongu_derinlik(self):
        c = self.istemci(); r = rospy.Rate(self.a.derinlik_hz)
        req = [airsim.ImageRequest("left_cam", airsim.ImageType.DepthPlanar, True, False)]
        while not rospy.is_shutdown() and not self.dur:
            t = rospy.Time.now()
            res = c.simGetImages(req, vehicle_name="drone1")[0]
            d = np.array(res.image_data_float, dtype=np.float32).reshape(res.height, res.width)
            d[(d > self.a.derinlik_maks) | ~np.isfinite(d)] = 0.0
            m = Image(); m.header.stamp = t; m.header.frame_id = "cam"; m.height, m.width = d.shape
            m.encoding = "32FC1"; m.is_bigendian = 0; m.step = 4 * d.shape[1]; m.data = d.tobytes()
            self.pub_depth.publish(m)
            r.sleep()

    def dongu_kontrol(self):
        c = self.istemci(); r = rospy.Rate(20)
        while not rospy.is_shutdown() and not self.dur:
            if self.aktif and self.cmd is not None and time.time() - self.cmd_t < 0.5 and hasattr(self, "p1"):
                m = self.cmd
                p_ned = S @ np.array([m.position.x, m.position.y, m.position.z])
                v_ned = S @ np.array([m.velocity.x, m.velocity.y, m.velocity.z])
                u = v_ned + self.a.kp * (p_ned - self.p1)
                n = np.linalg.norm(u)
                if n > self.a.v_sinir:
                    u *= self.a.v_sinir / n
                yaw_ned = -math.degrees(m.yaw)
                c.moveByVelocityAsync(float(u[0]), float(u[1]), float(u[2]), 0.3,
                                      yaw_mode=airsim.YawMode(False, yaw_ned), vehicle_name="drone1")
            elif self.aktif and hasattr(self, "p1"):
                c.moveByVelocityAsync(0, 0, 0, 0.3, vehicle_name="drone1")     # komut yok/eski: hover
            r.sleep()

    def cb_kestirim(self, m):
        self.kestirim = m; self.kestirim_t = time.time()

    def dongu_kestirim_kayit(self):
        """--hedef-kayit (tani, 07.12.2026 §BJ): rakibin hedef konusundaki kestirim + hedef GT + takipci, dunya W cercevesi, 20 Hz -> <kosu>/rakip_hedef_kestirim.csv.
        Varsayilan kapali; kapaliyken hicbir sey yapmaz (kosu davranisi degismez)."""
        if not self.a.hedef_kayit:
            return
        self.kestirim = None; self.kestirim_t = 0.0
        rospy.Subscriber(self.a.hedef_konu, Odometry, self.cb_kestirim, queue_size=10)
        c = self.istemci(); r = rospy.Rate(20); f = None; t0 = None
        while not rospy.is_shutdown() and not self.dur:
            if self.aktif and self.kosu and hasattr(self, "p1"):
                if f is None:
                    f = open(os.path.join(self.kosu, "rakip_hedef_kestirim.csv"), "w"); t0 = time.time()
                    f.write("t_s,kestirim_var,kestirim_yas_s,kx,ky,kz,kvx,kvy,kvz,gx,gy,gz,gvx,gvy,gvz,tx,ty,tz\n")
                k = c.getMultirotorState(vehicle_name="drone2").kinematics_estimated
                g = S @ (vec(k.position) + OFS2); gv = S @ vec(k.linear_velocity); tp = S @ self.p1
                m = self.kestirim
                if m is not None:
                    p = m.pose.pose.position; v = m.twist.twist.linear
                    ks = f"1,{time.time() - self.kestirim_t:.3f},{p.x:.3f},{p.y:.3f},{p.z:.3f},{v.x:.3f},{v.y:.3f},{v.z:.3f}"
                else:
                    ks = "0,,,,,,,"
                f.write(f"{time.time() - t0:.3f},{ks},{g[0]:.3f},{g[1]:.3f},{g[2]:.3f},{gv[0]:.3f},{gv[1]:.3f},{gv[2]:.3f},{tp[0]:.3f},{tp[1]:.3f},{tp[2]:.3f}\n")
            r.sleep()
        if f is not None:
            f.close()

    def gozcu(self):
        """En yeni kosu dizininde GOREV_BASLADI -> tetik + aktif; summary.json -> dur."""
        t0 = time.time()
        while not rospy.is_shutdown():
            adaylar = sorted(glob.glob(os.path.join(self.a.kosu_kok, "*_harici")), key=os.path.getmtime)
            d = adaylar[-1] if adaylar and os.path.getmtime(adaylar[-1]) > t0 - 5 else None
            if d and not self.aktif and os.path.exists(os.path.join(d, "GOREV_BASLADI")):
                self.kosu = d; self.aktif = True
                tm = PoseStamped(); tm.header.stamp = rospy.Time.now(); tm.header.frame_id = "world"; tm.pose.orientation.w = 1.0
                self.pub_triger.publish(tm)
                rospy.logwarn(f"[Kopru] gorev basladi: {d}; /triger yayinlandi")
            if self.kosu and os.path.exists(os.path.join(self.kosu, "summary.json")):
                rospy.logwarn(f"[Kopru] kosu bitti (summary.json); {self.son_cmd_say} komut alindi"); self.dur = True
                with open(os.path.join(self.kosu, "kopru_ozet.txt"), "w") as f:
                    f.write(f"komut_sayisi {self.son_cmd_say}\nkutu_sayisi {self.kutu_say}\nhedef {self.a.hedef}\nkp {self.a.kp}\nv_sinir {self.a.v_sinir}\n"
                            + (f"hedef_kayit 1\n" if self.a.hedef_kayit else "")
                            + (f"bizim_yayin {self.bizim_yayin}\nbizim_eski {self.bizim_eski}\nbizim_gecersiz {self.bizim_gecersiz}\n"
                               if self.a.hedef == "bizim" else ""))
                rospy.signal_shutdown("kosu bitti"); return
            time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kosu-kok", default="/sonuc"); ap.add_argument("--hedef", default="kahin", choices=["kahin", "dis", "bizim"])
    ap.add_argument("--hedef-konu", default="/target_ekf_odom")
    ap.add_argument("--derinlik-hz", type=float, default=10.0); ap.add_argument("--derinlik-maks", type=float, default=25.0)
    ap.add_argument("--port", type=int, default=47800); ap.add_argument("--kp", type=float, default=1.0); ap.add_argument("--v-sinir", type=float, default=10.0)
    ap.add_argument("--hedef-kayit", action="store_true")   # tani: rakip hedef kestirimi kaydi (varsayilan kapali)
    ap.add_argument("--bizim-maks-yas", type=float, default=0.3)   # --hedef bizim: bundan eski kestirim yayinlanmaz (s)
    a = ap.parse_args(rospy.myargv()[1:])
    rospy.init_node("airsim_kopru")
    k = Kopru(a)
    for f in (k.dongu_odom, k.dongu_hedef, k.dongu_kutu, k.dongu_derinlik, k.dongu_kontrol, k.dongu_kestirim_kayit, k.dongu_bizim):
        threading.Thread(target=f, daemon=True).start()
    k.gozcu()


if __name__ == "__main__":
    main()
