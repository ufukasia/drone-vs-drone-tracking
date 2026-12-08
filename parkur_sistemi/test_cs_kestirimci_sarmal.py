# -*- coding: utf-8 -*-
"""E2 capraz zincir cevrimdisi testleri (simulator/ROS/GPU gerekmez).

  1. KomutsuzIstemci: hareket/arm/konum-yazma cagrilari gecmez, okumalar gecer.
  2. kopru.py --hedef bizim: UDP kestirim -> W = S*NED Odometry; eski/bozuk paket yayinlanmaz; diger kiplerde dongu_bizim no-op;
     argparse varsayilanlari degismedi (ROS modulleri saplanir).
  3. UCTAN UCA: GERCEK follower_drone_behaviour ('drone vs drone.py', Y7 ortami) sahte AirSim istemcisi + sentetik stereo olcumle
     calisir -> kur() yamalari -> UDP -> kopru.dongu_bizim -> Odometry. Kontroller: drone1'e komut 0, yayin ~20 Hz,
     W'deki hedef konumu/hizi bilinen gercekle ayni.
Calistirma:  CUDA_VISIBLE_DEVICES= MPLBACKEND=Agg python3 -m unittest parkur_sistemi/test_cs_kestirimci_sarmal.py -v
             (KOPRU_YOLU ile baska kopru.py verilebilir)
"""
import importlib.util
import json
import math
import os
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import cs_kestirimci_sarmal as E2  # noqa: E402

_KD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rivals", "elastic_tracker") + "/"
KOPRU_YOLU = os.environ.get("KOPRU_YOLU") or next(_KD + f for f in ("kopru.py", "kopru.py.e2_hazir")   # yerine konmadan once hazir surum
                                                if '"bizim"]' in open(_KD + f, encoding="utf-8").read())
Y7_CTRL = "MONO_PLAUSIBILITY_GATE=0,GAP_D0_SLOW_M=10,VEL_SLEW_RATE=8"


# ------------------------------------------------------------------ ROS saplamalari (kopru.py'yi konteyner disinda yuklemek icin)
class _Oto:
    def __getattr__(self, ad):
        if ad.startswith("__"):
            raise AttributeError(ad)
        v = _Oto(); object.__setattr__(self, ad, v); return v


class _Yayinci:
    def __init__(self, konu, *a, **kw):
        self.konu, self.mesajlar = konu, []

    def publish(self, m):
        self.mesajlar.append(m)


class _Zaman:
    def __init__(self, s):
        self.s = s

    @staticmethod
    def from_sec(s):
        return _Zaman(float(s))

    @staticmethod
    def now():
        return _Zaman(time.time())


def _kopru_yukle():
    rospy = types.ModuleType("rospy")
    rospy.Publisher = _Yayinci; rospy.Subscriber = lambda *a, **kw: None; rospy.Time = _Zaman
    rospy.is_shutdown = lambda: False; rospy.logwarn = lambda *a, **kw: None; rospy.init_node = lambda *a, **kw: None
    rospy.myargv = lambda: sys.argv; rospy.signal_shutdown = lambda *a: None
    mods = {"rospy": rospy, "airsim": types.ModuleType("airsim")}
    for paket, adlar in {"geometry_msgs": ["PoseStamped"], "nav_msgs": ["Odometry"], "sensor_msgs": ["Image"],
                         "quadrotor_msgs": ["PositionCommand"], "object_detection_msgs": ["BoundingBox", "BoundingBoxes"]}.items():
        ust = types.ModuleType(paket); alt = types.ModuleType(paket + ".msg")
        for ad in adlar:
            setattr(alt, ad, type(ad, (_Oto,), {}))
        ust.msg = alt; mods[paket] = ust; mods[paket + ".msg"] = alt
    gercek_airsim = sys.modules.get("airsim")
    sys.modules.update(mods)
    try:
        import importlib.machinery
        spec = importlib.util.spec_from_file_location("kopru_test", KOPRU_YOLU,
                                                      loader=importlib.machinery.SourceFileLoader("kopru_test", KOPRU_YOLU))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally:                                   # saplama airsim yalniz kopruye; takip kodu gercek airsim'i gorur
        if gercek_airsim is not None:
            sys.modules["airsim"] = gercek_airsim
        else:
            sys.modules.pop("airsim", None)
    return m


def _bos_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _kopru_argumanlari(kopru, argv):
    """main()'in argparse'ini gercek kodla calistirir; Kopru ve gozcu saplanir."""
    yakala = {}

    class Sahte:
        def __init__(self, a):
            yakala["a"] = a

        def __getattr__(self, ad):
            return lambda *x, **kw: None
    eski = kopru.Kopru; kopru.Kopru = Sahte
    eski_argv = sys.argv; sys.argv = ["kopru.py"] + argv
    try:
        kopru.main()
    finally:
        kopru.Kopru = eski; sys.argv = eski_argv
    return yakala["a"]


class TestKomutsuzIstemci(unittest.TestCase):
    def test_komutlar_gecmez_okumalar_gecer(self):
        cagri = []

        class Ham:
            def __getattr__(self, ad):
                def f(*a, **kw):
                    cagri.append(ad)
                    return types.SimpleNamespace(kinematics_estimated=types.SimpleNamespace(
                        position=types.SimpleNamespace(x_val=1.0, y_val=2.0, z_val=-3.0)))
                return f
        tur = []
        ist = E2.KomutsuzIstemci(Ham(), tur_sonu=lambda: tur.append(1))
        for ad in ("moveByVelocityBodyFrameAsync", "moveByVelocityAsync", "moveToPositionAsync", "moveToZAsync", "takeoffAsync",
                   "landAsync", "hoverAsync", "rotateByYawRateAsync", "enableApiControl", "armDisarm", "simSetVehiclePose",
                   "moveByRollPitchYawrateZAsync", "goHomeAsync", "cancelLastTask"):
            self.assertIsNone(getattr(ist, ad)(0, 0, 0, vehicle_name="drone1"))
        self.assertEqual(cagri, [], "komut simulatore gitti")
        self.assertEqual(tur, [1], "tur sonu kancasi yalniz moveByVelocityBodyFrameAsync'te")
        ist.getMultirotorState(vehicle_name="drone1"); ist.simGetVehiclePose(vehicle_name="drone2")
        self.assertEqual(cagri, ["getMultirotorState", "simGetVehiclePose"])
        self.assertEqual(ist.ego[1], (1.0, 2.0, -3.0))
        self.assertEqual(set(ist.gecen), {"getMultirotorState", "simGetVehiclePose"})


class TestKopruBizim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = _kopru_yukle()

    def test_argparse_varsayilanlari_degismedi(self):
        a = _kopru_argumanlari(self.k, [])
        self.assertEqual((a.hedef, a.port, a.kp, a.v_sinir, a.hedef_konu, a.hedef_kayit, a.derinlik_hz, a.derinlik_maks),
                         ("kahin", 47800, 1.0, 10.0, "/target_ekf_odom", False, 10.0, 25.0))
        self.assertEqual(_kopru_argumanlari(self.k, ["--hedef", "bizim"]).hedef, "bizim")
        self.assertEqual(_kopru_argumanlari(self.k, ["--hedef", "dis"]).hedef, "dis")

    def _kopru(self, hedef, port):
        a = Namespace(hedef=hedef, port=port, bizim_maks_yas=0.3, hedef_konu="/target_ekf_odom", hedef_kayit=False,
                      kosu_kok="/yok", derinlik_hz=10.0, derinlik_maks=25.0, kp=1.0, v_sinir=10.0)
        return self.k.Kopru(a)

    def test_diger_kiplerde_noop(self):
        for h in ("kahin", "dis"):
            kp = self._kopru(h, _bos_port())
            t0 = time.time(); kp.dongu_bizim(); self.assertLess(time.time() - t0, 0.05)
            self.assertEqual((kp.bizim_yayin, kp.bizim_eski, kp.bizim_gecersiz), (0, 0, 0))
            self.assertEqual(kp.pub_hedef.mesajlar, [])

    def test_bizim_cerceve_ve_eleme(self):
        port = _bos_port(); kp = self._kopru("bizim", port)
        th = threading.Thread(target=kp.dongu_bizim, daemon=True); th.start(); time.sleep(0.2)
        so = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        gonder = lambda d: so.sendto(d if isinstance(d, bytes) else json.dumps(d).encode(), ("127.0.0.1", port))
        t = time.time()
        gonder({"tur": "bizim_kestirim", "t": t, "p": [1.0, 2.0, -3.0], "v": [0.5, -1.0, 2.0]})       # gecerli
        gonder({"tur": "bizim_kestirim", "t": t - 1.0, "p": [1, 2, 3], "v": [0, 0, 0]})               # eski
        gonder(b"{bozuk")                                                                              # bozuk JSON
        gonder({"t": t, "x1": 1, "y1": 2, "x2": 3, "y2": 4, "conf": 0.9})                              # dis kipi kutusu
        gonder({"tur": "bizim_kestirim", "t": t, "p": [float("nan"), 0, 0], "v": [0, 0, 0]})          # sonlu degil
        gonder([1, 2, 3])                                                                              # sozluk degil
        time.sleep(0.4); kp.dur = True; th.join(2)
        self.assertEqual((kp.bizim_yayin, kp.bizim_eski, kp.bizim_gecersiz), (1, 1, 4))
        m = kp.pub_hedef.mesajlar[0]
        self.assertEqual(kp.pub_hedef.konu, "/target_ekf_odom")
        np.testing.assert_allclose([m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z], [1.0, -2.0, 3.0])
        np.testing.assert_allclose([m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z], [0.5, 1.0, -2.0])
        self.assertEqual((m.pose.pose.orientation.w, m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z),
                         (1.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(m.header.stamp.s, t, places=5)
        self.assertEqual(m.header.frame_id, "world")

    def test_kahin_ile_ayni_cerceve(self):
        """Ayni NED konumu kahin yolu (odom_msg) ve bizim yolu (hedef_msg) ayni W konumuna/hizina cevirir."""
        q = types.SimpleNamespace(w_val=math.cos(0.3), x_val=0.0, y_val=0.0, z_val=math.sin(0.3))
        p, v = np.array([12.0, -7.5, -14.0]), np.array([3.0, -2.0, 0.5])
        a = self.k.odom_msg(_Zaman(0), p, q, v); b = self.k.hedef_msg(_Zaman(0), p, v)
        for x in (lambda m: m.pose.pose.position, lambda m: m.twist.twist.linear):
            np.testing.assert_allclose([x(a).x, x(a).y, x(a).z], [x(b).x, x(b).y, x(b).z])


class TestKosKablolama(unittest.TestCase):
    """kos(): execute'a dogru argumanlar, dedektor-kolu kancasinda yamalar, prepare'den ofset, summary.json duzeltmesi.
    parkur_runtime.execute / prepare ve cs_dedektor_kollari.uygula saplanir (simulatore baglanilmaz, gercek sonuc dizinine yazilmaz)."""

    def test_kos(self):
        import parkur_runtime, cs_dedektor_kollari as kollar, run_parkur
        parkur = next(k for k in run_parkur.load_routes() if k.startswith("cs2_D4_zikzak_L2_t4"))
        kok = Path(tempfile.mkdtemp(prefix="e2_kos_")); cagri = {}

        class Teacher:
            FUSION_MODE, FUSION_FRAME = "loose_k", "world"
            FRAME_LOG_PATH = "frame_log.csv"; control_log_rows = []
            FusionWorldEstimator = type("FWE", (), {})

            @staticmethod
            def follower_drone_behaviour(client, follower_name="drone1"):
                return None

        def sahte_execute(root, route_id, route, **kw):
            cagri.update(route_id=route_id, **kw)
            from cs_dedektor_kollari import uygula
            uygula(Teacher, "hbb")
            parkur_runtime.prepare(None, route)
            d = kok / f"20991231_000000_{route_id}"; d.mkdir()
            Teacher.FRAME_LOG_PATH = str(d / "frame_log.csv")
            (d / "summary.json").write_text(json.dumps({"route": route_id, "harici_takipci": False, "status": "completed"}))
            return 0
        eski = (parkur_runtime.execute, parkur_runtime.prepare, kollar.uygula, os.environ.get("CS_DEDEKTOR_KOLU"), os.getcwd())
        parkur_runtime.execute = sahte_execute
        parkur_runtime.prepare = lambda c, r: ({"drone1": [0.0, 0.0, 0.0], "drone2": [5.0, 0.0, 0.0]}, {})
        kollar.uygula = lambda t, k: {"kol": k}
        os.environ["CS_DEDEKTOR_KOLU"] = "hbb"
        try:
            kod = E2.kos(Namespace(parkur=parkur, port=_bos_port(), no_plot_show=True, no_asl=False))
        finally:
            parkur_runtime.execute, parkur_runtime.prepare, kollar.uygula = eski[:3]
            if eski[3] is None:
                os.environ.pop("CS_DEDEKTOR_KOLU", None)
            else:
                os.environ["CS_DEDEKTOR_KOLU"] = eski[3]
            os.chdir(eski[4])
        self.assertEqual(kod, 0)
        self.assertEqual(cagri, {"route_id": f"{parkur}_harici", "survey": False, "harici": False, "no_plot_show": True,
                                 "profile": False, "asl": True})
        self.assertEqual(Teacher.follower_drone_behaviour.__name__, "pasif_takipci")
        self.assertEqual((Teacher.FusionWorldEstimator.__name__, Teacher.FusionWorldEstimator.__mro__[1].__name__),
                         ("KayitliFusionWorldEstimator", "FWE"))
        s = json.loads((Path(Teacher.FRAME_LOG_PATH).parent / "summary.json").read_text())
        self.assertEqual((s["route"], s["harici_takipci"], s["status"]), (parkur, True, "completed"))
        e2 = s["e2_capraz_zincir"]
        self.assertEqual((e2["hedef_kaynagi"], e2["sarmal_kuruldu"], e2["koordinat_ofsetleri"]["drone2"]), ("bizim", True, [5.0, 0.0, 0.0]))
        self.assertEqual(e2["denetleyici_ayarlari_etkisiz"], ["GAP_D0_SLOW_M", "VEL_SLEW_RATE"])


class TestUctanUca(unittest.TestCase):
    """Gercek takipci kodu (Y7 ortami) + sarmal + kopru."""

    @classmethod
    def setUpClass(cls):
        os.environ.update(FUSION_NIS_GATE="0", CTRL_SET=Y7_CTRL, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="")
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        spec = importlib.util.spec_from_file_location("teacher_e2_test", ROOT / "drone vs drone.py")
        cls.T = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.T)
        cls.k = _kopru_yukle()

    def test_uctan_uca(self):
        T = self.T
        self.assertEqual((T.FUSION_NIS_GATE, T.MONO_PLAUSIBILITY_GATE, T.GAP_D0_SLOW_M, T.VEL_SLEW_RATE, T.FUSION_FRAME),
                         (0.0, 0.0, 10.0, 8.0, "world"))
        yaw = math.radians(30.0); R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        p0, vf = np.array([10.0, 20.0, -15.0]), np.array([2.0, -1.0, 0.0])
        govde = np.array([8.0, 0.5, 0.3]); r_ned = R @ govde                 # hedef takipciye gore sabit -> hedef hizi = vf
        t_bas = time.time()
        pf = lambda t: p0 + vf * (t - t_bas)
        komut = []

        class HamIstemci:                                                    # sahte AirSim: yalniz durum okumasina izin verir
            def getMultirotorState(self, vehicle_name="drone1"):
                p = pf(time.time()); ns = types.SimpleNamespace
                v3 = lambda a: ns(x_val=float(a[0]), y_val=float(a[1]), z_val=float(a[2]))
                return ns(kinematics_estimated=ns(position=v3(p), linear_velocity=v3(vf), angular_velocity=v3([0, 0, 0]),
                                                  orientation=ns(w_val=math.cos(yaw / 2), x_val=0.0, y_val=0.0, z_val=math.sin(yaw / 2))),
                          timestamp=int(time.time() * 1e9))

            def __getattr__(self, ad):
                komut.append(ad); raise AssertionError(f"beklenmeyen cagri {ad}")

        kam = [govde[1] - T.CAM_OFFSET_Y_BODY, govde[2], govde[0] - T.CAM_OFFSET_X_BODY]   # _cam_to_body'nin tersi
        np.testing.assert_allclose(T._cam_to_body(kam), govde)
        dur = threading.Event()

        def algi():                                                          # kamera is parcacigi yerine ~15 Hz sentetik stereo olcum
            while not dur.is_set():
                now = time.time()
                with T.detection_lock:
                    T.latest_detection.update(
                        left_box=(350.0, 220.0, 380.0, 240.0), right_box=(340.0, 220.0, 370.0, 240.0), frame_shape=(480, 752),
                        timestamp=now, metric_coords=list(kam), mode="STEREO", scale_s=0.04, disp_med=10.0,
                        meas_sigma_xyz=(0.05, 0.05, 0.2), gt_dist_3d=float(np.linalg.norm(govde)), gt_range_fwd=float(govde[0]),
                        gt_body=list(govde), capture_time=now, capture_ego={"R": R, "yaw": yaw, "v": vf, "dt": 0.0}, meas_src="STEREO",
                        fusion_stereo=list(kam), fusion_stereo_sigma=(0.05, 0.05, 0.2), fusion_mono=None, fusion_mono_sigma=None,
                        fusion_mono_w=None)
                time.sleep(1 / 15)

        port = _bos_port()
        kp = self.k.Kopru(Namespace(hedef="bizim", port=port, bizim_maks_yas=0.3, hedef_konu="/target_ekf_odom", hedef_kayit=False,
                                    kosu_kok="/yok", derinlik_hz=10.0, derinlik_maks=25.0, kp=1.0, v_sinir=10.0))
        kth = threading.Thread(target=kp.dongu_bizim, daemon=True); kth.start(); time.sleep(0.2)
        kosu = Path(tempfile.mkdtemp(prefix="e2_test_"))
        T.FRAME_LOG_PATH = str(kosu / "frame_log.csv")
        y = E2.KestirimYayinci(T, port=port); kayit = {}
        E2.kur(T, y, kayit=kayit)
        T.stop_event.clear()
        ath = threading.Thread(target=algi, daemon=True); ath.start(); time.sleep(0.1)
        fth = threading.Thread(target=T.follower_drone_behaviour, args=(HamIstemci(), "drone1"), daemon=True); fth.start()
        time.sleep(3.0)
        T.stop_event.set(); fth.join(5); dur.set(); time.sleep(0.4); kp.dur = True; kth.join(2)
        self.assertFalse(fth.is_alive())

        self.assertEqual(komut, [], "takipci ham istemciye komut gonderdi")
        oz = json.loads((kosu / "bizim_kestirimci_ozet.json").read_text())
        self.assertEqual(set(oz["engellenen_komutlar"]), {"moveByVelocityBodyFrameAsync"})
        self.assertEqual(set(oz["gecen_cagrilar"]), {"getMultirotorState"})
        self.assertEqual(oz["engellenen_komutlar"]["moveByVelocityBodyFrameAsync"], oz["tur"])
        self.assertTrue((kosu / "GOREV_BASLADI").exists())
        self.assertGreaterEqual(oz["yayin"], 40); self.assertEqual(oz["kanca_hatasi"], 0)
        self.assertGreater(oz["yayin_hz"], 14.0); self.assertLess(oz["yayin_hz"], 21.0)
        self.assertEqual(kp.bizim_yayin, oz["yayin"]); self.assertEqual(kp.bizim_eski + kp.bizim_gecersiz, 0)
        S = np.diag([1.0, -1.0, -1.0]); hatalar, vhata = [], []
        for m in kp.pub_hedef.mesajlar[5:]:                                   # ilk turlar ilklendirme
            gercek_ned = pf(m.header.stamp.s) + r_ned
            pw = np.array([m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z])
            vw = np.array([m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z])
            hatalar.append(np.linalg.norm(pw - S @ gercek_ned)); vhata.append(np.linalg.norm(vw - S @ vf))
        print(f"\n[uctan uca] yayin={oz['yayin']} tur={oz['tur']} hz={oz['yayin_hz']} konum hatasi medyan={np.median(hatalar):.4f} "
              f"en_buyuk={np.max(hatalar):.4f} m, hiz hatasi medyan={np.median(vhata):.4f} m/s; engellenen={oz['engellenen_komutlar']}")
        self.assertLess(np.median(hatalar), 0.05); self.assertLess(np.max(hatalar), 0.15); self.assertLess(np.median(vhata), 0.2)
        satirlar = (kosu / "bizim_kestirim.csv").read_text().splitlines()
        self.assertEqual(len(satirlar) - 1, oz["tur"])


if __name__ == "__main__":
    unittest.main()
