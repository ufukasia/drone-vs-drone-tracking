#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""visPlanner <-> AirSim (Colosseum, City Sample) koprusu (ROS Noetic, konteynerde). et_kopru/kopru.py'den turetildi.

Cerceve: AirSim ortak NED (drone1 dogus) -> ROS dunyasi W = S*NED - OFS, S = diag(1,-1,-1); OFS = rota sinir kutusu merkezi (--ofs x y; ROS ekseninde).
         visPlanner haritasi sabit ve dunya merkezli oldugu icin dunya rota merkezine kaydirilir.
Yayinlar:  /drone_0_visual_slam/odom (50 Hz), /drone_0_pcl_render_node/depth (32FC1 m, 640x480 = sol kameranin orta 640 sutunu, ~10 Hz) +
           /drone_0_pcl_render_node/camera_pose (ayni zaman damgasi; goruntu yanitindaki kamera pozu, optik eksen: z ileri, x sag, y asagi),
           hedef (--hedef kahin: /drone_1_visual_slam/odom = drone2 GT, 30 Hz; gorus/menzil/kapanma denetimini visPlanner kendi yapar)
Dinler:    /drone_0_planning/pos_cmd (traj_server) -> AirSim moveByVelocity (ileri besleme hiz + Kp * konum hatasi), yaw
Akis:      et_kopru ile ayni (GOREV_BASLADI -> aktif; summary.json -> dur). visPlanner ayri tetik istemez (hedef kestirimi hareket edince baslar).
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
import json, socket  # noqa: E402,E401

S = np.diag([1.0, -1.0, -1.0])
OFS = np.zeros(3)                       # ROS dunyasinda kaydirma (main'de --ofs ile atanir)
R_FRD_OPT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # optik (x sag, y asagi, z ileri) -> kamera FRD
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
    p = S @ p_ned - OFS; v = S @ v_ned
    R = S @ q2R(q.w_val, q.x_val, q.y_val, q.z_val) @ S
    w, x, y, z = R2q(R)
    m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = p
    m.pose.pose.orientation.w, m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z = w, x, y, z
    m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z = v
    return m


def vec(v):
    return np.array([v.x_val, v.y_val, v.z_val])


class Kopru:
    def __init__(self, a):
        self.a = a; self.cmd = None; self.cmd_t = 0.0; self.aktif = False; self.dur = False
        self.kosu = None; self.son_cmd_say = 0
        self.pub_odom = rospy.Publisher("/drone_0_visual_slam/odom", Odometry, queue_size=10)
        self.pub_depth = rospy.Publisher("/drone_0_pcl_render_node/depth", Image, queue_size=2)
        self.pub_poz = rospy.Publisher("/drone_0_pcl_render_node/camera_pose", PoseStamped, queue_size=2)
        self.pub_hedef = rospy.Publisher(a.hedef_konu, Odometry, queue_size=10)
        rospy.Subscriber("/drone_0_planning/pos_cmd", PositionCommand, self.cb_cmd, queue_size=10)
        self.tani = {}; self.kutu_say = 0; self.kutu = None; self.gozlem_say = 0; self.gozlem_t = 0.0
        self.pub_kestirim = rospy.Publisher("/hedef_kestirim_odom", Odometry, queue_size=10)

    def istemci(self):
        c = airsim.MultirotorClient(timeout_value=30); c.confirmConnection(); return c

    def cb_cmd(self, m):
        self.cmd = m; self.cmd_t = time.time(); self.son_cmd_say += 1

    def dongu_odom(self):
        c = self.istemci(); r = rospy.Rate(50)
        while not rospy.is_shutdown() and not self.dur:
            k = c.getMultirotorState(vehicle_name="drone1").kinematics_estimated
            self.p1 = vec(k.position); self.v1 = vec(k.linear_velocity)
            if self.aktif:                                   # gorev baslamadan yayin yok: dron dogus noktasinda harita DISINDA, planlayici cokuyor
                self.pub_odom.publish(odom_msg(rospy.Time.now(), self.p1, k.orientation, self.v1))
            r.sleep()

    def dongu_hedef(self):
        # dis kolda da GT okunur ama YALNIZ tanilama icin (kestirim hatasi gunlugu); planlayiciya verilmez, maskede kullanilmaz.
        c = self.istemci(); r = rospy.Rate(30)
        while not rospy.is_shutdown() and not self.dur:
            k = c.getMultirotorState(vehicle_name="drone2").kinematics_estimated
            self.p2 = vec(k.position) + OFS2
            if self.aktif and self.a.hedef == "kahin":
                self.pub_hedef.publish(odom_msg(rospy.Time.now(), vec(k.position) + OFS2, k.orientation, vec(k.linear_velocity)))
            r.sleep()

    def dongu_tahmin_tani(self):
        """TANILAMA (yalniz gunluk): tahmincinin yayinladigi ilk B-spline'larin uclari, GT hedef ve takipci konumu."""
        try:
            from traj_utils.msg import Bspline
        except Exception as e:
            rospy.logwarn(f"[Kopru] tahmin tanilama yok: {e}"); return
        self.tah_n = 0
        def cb(m):
            if self.tah_n >= 12 or not m.pos_pts: return
            self.tah_n += 1; P = np.array([[q.x, q.y, q.z] for q in m.pos_pts]); p2 = getattr(self, "p2", None); sp = getattr(self, "son_poz", None)
            gt = (S @ p2 - OFS) if p2 is not None else None
            rospy.logwarn(f"[tahmin {self.tah_n}] n={len(P)} ilk={np.round(P[0],2)} orta={np.round(P[len(P)//2],2)} son={np.round(P[-1],2)} zmin={P[:,2].min():.2f} zmaks={P[:,2].max():.2f} gt={None if gt is None else np.round(gt,2)} kam={None if sp is None else np.round(sp[0],2)} dt={(m.knots[1]-m.knots[0]) if len(m.knots)>1 else None}")
        rospy.Subscriber("/broadcast_bspline", Bspline, cb, queue_size=20)

    def dongu_kutu(self):
        """--hedef dis: ana makinedeki dedektor_yayinci.py'den (Elastic-Tracker koluyla AYNI yayinci) UDP ile gelen kutu saklanir; 3B konuma
        derinlik dongusunde cevrilir (visPlanner deposunda algi on ucu yok; realworld kipi dogrudan hedef odometrisi bekler)."""
        if self.a.hedef != "dis":
            return
        so = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); so.bind(("127.0.0.1", self.a.port)); so.settimeout(0.5)
        while not rospy.is_shutdown() and not self.dur:
            try:
                k = json.loads(so.recv(4096).decode())
            except socket.timeout:
                continue
            self.kutu = (time.time(), k["x1"], k["y1"], k["x2"], k["y2"]); self.kutu_say += 1

    def kutudan_hedef(self, d, x0, pc, Rwc):
        """Kutu + derinlik -> dunya konumu (kutu ic yarisindaki gecerli derinliklerin medyani; geri izdusum). Yayin en cok ~6.7 Hz
        (yazar ayarindaki gozlem seyreltmesiyle ayni). Donus: maske icin (u0,u1,v0,v1,z) ya da None."""
        k = self.kutu
        if k is None or time.time() - k[0] > 0.25:
            return None
        x1, y1, x2, y2 = k[1] - x0, k[2], k[3] - x0, k[4]; H = d.shape[0]
        cu, cv, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        a0, a1, b0, b1 = int(max(0, cu - w / 4)), int(min(640, cu + w / 4 + 1)), int(max(0, cv - h / 4)), int(min(H, cv + h / 4 + 1))
        if a1 <= a0 or b1 <= b0:
            return None
        ic = d[b0:b1, a0:a1]; ic = ic[ic > 0.2]
        if ic.size == 0:
            return None                                       # hedef derinlik menzili disinda: gozlem yok
        z = float(np.percentile(ic, self.a.kutu_yuzdelik))
        p2 = getattr(self, "p2", None)
        if p2 is not None:                                    # tanilama: medyan ve %20 dilimle kestirimin GT'ye uzakligi
            gt = S @ p2 - OFS; H0 = d.shape[0]
            for ad, zz in (("med", float(np.median(ic))), ("p20", float(np.percentile(ic, 20)))):
                e = np.linalg.norm(Rwc @ np.array([(cu - 320.0) * zz / self.a.fx, (cv - H0 / 2.0) * zz / self.a.fx, zz]) + pc - gt)
                self.tani.setdefault(ad, []).append(float(e))
        pw = Rwc @ np.array([(cu - 320.0) * z / self.a.fx, (cv - H / 2.0) * z / self.a.fx, z]) + pc
        self.kestirim_w = (time.time(), pw)
        if time.time() - self.gozlem_t >= 0.15 and k[0] != getattr(self, "kutu_kullanilan", None):
            m = Odometry(); m.header.stamp = rospy.Time.now(); m.header.frame_id = "world"
            m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = pw; m.pose.pose.orientation.w = 1.0
            self.pub_kestirim.publish(m); self.gozlem_say += 1; self.gozlem_t = time.time(); self.kutu_kullanilan = k[0]
        return (max(0, int(x1) - 4), min(640, int(x2) + 5), max(0, int(y1) - 4), min(H, int(y2) + 5), z)

    def dongu_derinlik(self):
        c = self.istemci(); r = rospy.Rate(self.a.derinlik_hz)
        req = [airsim.ImageRequest("left_cam", airsim.ImageType.DepthPlanar, True, False)]
        while not rospy.is_shutdown() and not self.dur:
            if not self.aktif or (self.a.hedef == "dis" and self.kutu is None):   # dis kol: ilk kutu gelmeden derinlik yok (hedef haritaya maskesiz girmesin)
                r.sleep(); continue
            t = rospy.Time.now()
            res = c.simGetImages(req, vehicle_name="drone1")[0]
            d = np.array(res.image_data_float, dtype=np.float32).reshape(res.height, res.width)
            d[(d > self.a.derinlik_maks) | ~np.isfinite(d)] = 0.0
            x0 = (d.shape[1] - 640) // 2; d = np.ascontiguousarray(d[:, x0:x0 + 640])      # orta 640 sutun (cx 376 -> 320)
            q = res.camera_orientation; Rwc = S @ q2R(q.w_val, q.x_val, q.y_val, q.z_val) @ R_FRD_OPT
            pc = S @ vec(res.camera_position) - OFS; w, x, y, z = R2q(Rwc)
            pm = PoseStamped(); pm.header.stamp = t; pm.header.frame_id = "world"
            pm.pose.position.x, pm.pose.position.y, pm.pose.position.z = pc
            pm.pose.orientation.w, pm.pose.orientation.x, pm.pose.orientation.y, pm.pose.orientation.z = w, x, y, z
            # HEDEF MASKESI (06.12): yazarlarin benzetiminde derinlik goruntusunde hedef dron YOK (pcl_render yalniz haritayi cizer). Burada hedef derinlikte
            # gorunup engel olarak haritaya giriyor; tahmincinin gorus hatti denetimi (isKnownOccupied) hedefin kendi hucrelerine takiliyor. Hedefin
            # izdusumu cevresinde, derinligi hedef uzakligina yakin pikseller 0 (= bos isin) yapilir; ondeki gercek engeller korunur.
            p2 = getattr(self, "p2", None)
            mw = None                                          # maske merkezi (dunya): kahin kolda GT, dis kolda SON KESTIRIM (kahin bilgi kullanilmaz)
            if self.a.hedef == "dis":
                self.kutudan_hedef(d, x0, pc, Rwc); ke = getattr(self, "kestirim_w", None)
                if ke is not None and time.time() - ke[0] < 1.0:
                    mw = ke[1]
            elif p2 is not None:
                mw = S @ p2 - OFS
            if self.a.hedef_maske > 0 and mw is not None:
                pk = Rwc.T @ (mw - pc)
                if pk[2] > 0.5:
                    u = self.a.fx * pk[0] / pk[2] + 320.0; v = self.a.fx * pk[1] / pk[2] + d.shape[0] / 2.0
                    rp = int(self.a.fx * self.a.hedef_maske / pk[2]) + 4
                    u0, u1, v0, v1 = max(0, int(u) - rp), min(640, int(u) + rp + 1), max(0, int(v) - rp), min(d.shape[0], int(v) + rp + 1)
                    if u1 > u0 and v1 > v0:
                        b = d[v0:v1, u0:u1]; sil = np.abs(b - pk[2]) < 2.0 * self.a.hedef_maske + 0.5
                        self.maske_piksel = getattr(self, "maske_piksel", 0) + int(sil.sum()); b[sil] = 0.0
            if p2 is not None:                                 # TANILAMA (yalniz gunluk): maskeden sonra GT hedef cevresinde kalan piksel
                gk = Rwc.T @ (S @ p2 - OFS - pc)
                if gk[2] > 0.5:
                    gu = self.a.fx * gk[0] / gk[2] + 320.0; gv = self.a.fx * gk[1] / gk[2] + d.shape[0] / 2.0; gr = int(self.a.fx * 0.6 / gk[2]) + 2
                    g0, g1, h0, h1 = max(0, int(gu) - gr), min(640, int(gu) + gr + 1), max(0, int(gv) - gr), min(d.shape[0], int(gv) + gr + 1)
                    if g1 > g0 and h1 > h0:
                        kal = int((np.abs(d[h0:h1, g0:g1] - gk[2]) < 1.0).sum())
                        if kal > 0:
                            self.kalan_kare = getattr(self, "kalan_kare", 0) + 1; self.kalan_piksel = getattr(self, "kalan_piksel", 0) + kal
                            if mw is None: self.kalan_maskesiz = getattr(self, "kalan_maskesiz", 0) + 1
                            if getattr(self, "kalan_ilk", None) is None: self.kalan_ilk = getattr(self, "derinlik_say", 0)
            if mw is None: self.maskesiz_kare = getattr(self, "maskesiz_kare", 0) + 1
            self.son_poz = (pc, Rwc); self.derinlik_say = getattr(self, "derinlik_say", 0) + 1
            m = Image(); m.header.stamp = t; m.header.frame_id = "cam"; m.height, m.width = d.shape
            m.encoding = "32FC1"; m.is_bigendian = 0; m.step = 4 * d.shape[1]; m.data = d.tobytes()
            self.pub_depth.publish(m); self.pub_poz.publish(pm)
            r.sleep()

    def dongu_kontrol(self):
        c = self.istemci(); r = rospy.Rate(20)
        while not rospy.is_shutdown() and not self.dur:
            if self.aktif and self.cmd is not None and time.time() - self.cmd_t < 0.5 and hasattr(self, "p1"):
                m = self.cmd
                p_ned = S @ (np.array([m.position.x, m.position.y, m.position.z]) + OFS)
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

    def gozcu(self):
        """En yeni kosu dizininde GOREV_BASLADI -> tetik + aktif; summary.json -> dur."""
        t0 = time.time()
        while not rospy.is_shutdown():
            adaylar = sorted(glob.glob(os.path.join(self.a.kosu_kok, "*_harici")), key=os.path.getmtime)
            d = adaylar[-1] if adaylar and os.path.getmtime(adaylar[-1]) > t0 - 5 else None
            if d and not self.aktif and os.path.exists(os.path.join(d, "GOREV_BASLADI")):
                self.kosu = d; self.aktif = True
                rospy.logwarn(f"[Kopru] gorev basladi: {d}")
            if self.kosu and os.path.exists(os.path.join(self.kosu, "summary.json")):
                rospy.logwarn(f"[Kopru] kosu bitti (summary.json); {self.son_cmd_say} komut alindi"); self.dur = True
                with open(os.path.join(self.kosu, "kopru_ozet.txt"), "w") as f:
                    f.write(f"komut_sayisi {self.son_cmd_say}\nderinlik_sayisi {getattr(self, 'derinlik_say', 0)}\nmaske_piksel {getattr(self, 'maske_piksel', 0)}\nkalan_hedef kare={getattr(self, 'kalan_kare', 0)} piksel={getattr(self, 'kalan_piksel', 0)} maskesizken={getattr(self, 'kalan_maskesiz', 0)} ilk_kare={getattr(self, 'kalan_ilk', None)} maskesiz_kare={getattr(self, 'maskesiz_kare', 0)}\nkutu_sayisi {self.kutu_say}\ngozlem_sayisi {self.gozlem_say}\ntani_hata_m {' '.join(f'{a}:n={len(v)},medyan={np.median(v):.2f},p90={np.percentile(v, 90):.2f}' for a, v in self.tani.items())}\nofs {OFS[0]} {OFS[1]}\nhedef {self.a.hedef}\nkp {self.a.kp}\nv_sinir {self.a.v_sinir}\n")
                rospy.signal_shutdown("kosu bitti"); return
            time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kosu-kok", default="/sonuc"); ap.add_argument("--hedef", default="kahin", choices=["kahin", "dis"])
    ap.add_argument("--hedef-konu", default="/drone_1_visual_slam/odom"); ap.add_argument("--ofs", type=float, nargs=2, default=[0.0, 0.0])
    ap.add_argument("--derinlik-hz", type=float, default=10.0); ap.add_argument("--derinlik-maks", type=float, default=25.0)
    ap.add_argument("--hedef-maske", type=float, default=1.2, help="hedef cevresinde derinlikten silinen yaricap (m); 0 = kapali"); ap.add_argument("--fx", type=float, default=456.12)
    ap.add_argument("--kutu-yuzdelik", type=float, default=50.0, help="dis kol: kutu ic yarisindaki derinliklerin hangi yuzdeligi hedef uzakligi sayilir")
    ap.add_argument("--port", type=int, default=47800); ap.add_argument("--kp", type=float, default=1.0); ap.add_argument("--v-sinir", type=float, default=10.0)
    a = ap.parse_args(rospy.myargv()[1:])
    OFS[0], OFS[1] = a.ofs
    rospy.init_node("airsim_kopru")
    k = Kopru(a)
    for f in (k.dongu_odom, k.dongu_hedef, k.dongu_kutu, k.dongu_derinlik, k.dongu_kontrol, k.dongu_tahmin_tani):
        threading.Thread(target=f, daemon=True).start()
    k.gozcu()


if __name__ == "__main__":
    main()
