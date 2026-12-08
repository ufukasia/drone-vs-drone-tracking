# -*- coding: utf-8 -*-
"""Ana makine tarafi: AirSim sol kameradan kare -> bizim dedektorumuz (cs_yolo26l_p2_hbb, imgsz 832, conf 0.25; takip koduyla AYNI)
-> en guvenli kutu -> UDP (127.0.0.1:47800, JSON) -> konteynerdeki kopru -> object_detection_msgs/BoundingBoxes -> yazarlarin target_ekf'si.
Kare basina sure (alma / tespit) <kosu>/dedektor_sure.csv'ye yazilir (FPS raporu icin).
Kullanim (.venv-msgpack + PYTHONPATH=Colosseum PythonClient): python dedektor_yayinci.py --kosu-kok .../parkur_sonuclari
"""
import argparse, glob, json, os, socket, sys, time
import numpy as np
_DVD_ROOT = os.environ.get("DVD_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root
sys.path.insert(0, os.path.join(_DVD_ROOT, "parkur_sistemi"))
import msgpack_fast  # noqa: E402
msgpack_fast.install()
import airsim  # noqa: E402


def pencere_baslat(paylasim):
    """Rakip kosuda da izleyen icin pencere: sol kamera + tespit kutusu + deney bilgi seridi (cs_deney_hud). Ayri thread, ~5 Hz;
    yalniz gosterim (hata olursa sessizce kapanir, dedektor dongusunu etkilemez). CS_HUD=0 ile kapatilir."""
    import threading

    def dongu():
        try:
            import cv2, cs_deney_hud as H
            ad = "Rakip: Elastic-Tracker (drone1 sol kamera)"
            cv2.namedWindow(ad, cv2.WINDOW_NORMAL); hud = None; son = -1
            while not paylasim.get("bitti"):
                if paylasim.get("n", 0) != son and paylasim.get("img") is not None:
                    son = paylasim["n"]; img = cv2.resize(paylasim["img"], None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
                    k = paylasim.get("kutu")
                    if k:
                        cv2.rectangle(img, (int(2 * k[0]), int(2 * k[1])), (int(2 * k[2]), int(2 * k[3])), (0, 255, 0), 2)
                        cv2.putText(img, f"hedef {k[4]:.2f}", (int(2 * k[0]), max(18, int(2 * k[1]) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    y = H.dosyadan_hud()
                    if y is not None:
                        if hud is None or hud.bilgi != y.bilgi:
                            hud = y
                        else:
                            hud.durum.update(y.durum)
                    if hud is not None:
                        img = hud.ciz(img)
                    cv2.imshow(ad, img)
                cv2.waitKey(200)
            cv2.destroyAllWindows()
        except Exception as e:
            print("[Dedektor] pencere kapandi:", e, flush=True)

    threading.Thread(target=dongu, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kosu-kok", default=os.path.join(_DVD_ROOT, "parkur_sonuclari"))
    ap.add_argument("--agirlik", default=os.environ.get("CS_ET_AGIRLIK", os.path.join(_DVD_ROOT, "drone_detection/cs_yolo26l_p2_hbb/weights/best.pt")))
    ap.add_argument("--imgsz", type=int, default=int(os.environ.get("CS_ET_IMGSZ", "832"))); ap.add_argument("--guven", type=float, default=0.25)
    ap.add_argument("--port", type=int, default=47800)
    a = ap.parse_args()
    os.environ.setdefault("YOLO_OFFLINE", "1")
    from ultralytics import YOLO
    model = YOLO(a.agirlik)
    c = airsim.MultirotorClient(timeout_value=30); c.confirmConnection()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    req = [airsim.ImageRequest("left_cam", airsim.ImageType.Scene, False, False)]
    model.predict(np.zeros((480, 752, 3), np.uint8), imgsz=a.imgsz, verbose=False)      # isinma
    t_bas = time.time(); kosu = None; f = None; n = 0
    HESAP_HZ = float(os.environ.get("CS_HESAP_HZ", "0") or 0); t_son = [None]
    if HESAP_HZ: print(f"[Dedektor] hesap butcesi: en cok {HESAP_HZ:g} Hz", flush=True)
    paylasim = {}
    if os.environ.get("CS_HUD", "1") != "0":
        pencere_baslat(paylasim)
    while True:
        if kosu is None:
            ad = sorted(glob.glob(os.path.join(a.kosu_kok, "*_harici")), key=os.path.getmtime)
            if ad and os.path.getmtime(ad[-1]) > t_bas - 5 and os.path.exists(os.path.join(ad[-1], "GOREV_BASLADI")):
                kosu = ad[-1]; f = open(os.path.join(kosu, "dedektor_sure.csv"), "w", buffering=1); f.write("t,alma_ms,tespit_ms,bulundu,conf\n")
                print("[Dedektor] gorev:", kosu, flush=True)
            else:
                time.sleep(0.1); continue
        if os.path.exists(os.path.join(kosu, "summary.json")):
            print(f"[Dedektor] bitti, {n} kare", flush=True); f.close(); paylasim["bitti"] = True; time.sleep(0.5); return
        t0 = time.perf_counter()
        r = c.simGetImages(req, vehicle_name="drone1")[0]
        img = np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3)
        t1 = time.perf_counter()
        o = model.predict(img, imgsz=a.imgsz, conf=a.guven, verbose=False)[0]
        t2 = time.perf_counter()
        if HESAP_HZ and t_son[0] is not None:             # hesap butcesi deneyi (05.12): takip koduyla AYNI kural; tespit asamasi uzatilir
            kalan = 1.0 / HESAP_HZ - (time.perf_counter() - t_son[0])
            if kalan > 0: time.sleep(kalan)
        t_son[0] = time.perf_counter()
        b = o.boxes
        bulundu = len(b) > 0
        paylasim["kutu"] = None
        if bulundu:
            k = int(b.conf.argmax()); x1, y1, x2, y2 = [float(v) for v in b.xyxy[k]]
            paylasim["kutu"] = (x1, y1, x2, y2, float(b.conf[k]))
            sock.sendto(json.dumps({"t": time.time(), "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": float(b.conf[k]),
                                    "sinif": int(b.cls[k])}).encode(), ("127.0.0.1", a.port))
        f.write(f"{time.time():.3f},{1000*(t1-t0):.2f},{1000*(t2-t1):.2f},{int(bulundu)},{float(b.conf.max()) if bulundu else 0:.3f}\n")
        if os.environ.get("CS_ET_KAYIT"):                 # gosterim kosulari: kareyi ve kutuyu sakla (varsayilan kapali; olcum kosularinda kullanilmaz)
            import cv2; kd = os.path.join(kosu, "kamera"); os.makedirs(kd, exist_ok=True); ts = time.time_ns()
            cv2.imwrite(os.path.join(kd, f"{ts}.jpg"), img)
            open(os.path.join(kd, "kutular.csv"), "a").write(f"{ts}," + (",".join(f"{v:.1f}" for v in paylasim["kutu"][:4]) + f",{paylasim['kutu'][4]:.3f}" if bulundu else ",,,,") + "\n")
        n += 1
        paylasim["img"] = img; paylasim["n"] = n


if __name__ == "__main__":
    main()
