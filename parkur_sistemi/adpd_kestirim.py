# -*- coding: utf-8 -*-
"""ADPD (gercek, sabit ic mekan stereo) uzerinde cevrimdisi 3B konum kestirimi (§AY protokol 2).
Takip kodu DEGISTIRILMEZ: modul olarak yuklenir; yalniz kamera parametreleri (odak, taban, tam kare cikarim genisligi) ADPD'ye gore ayarlanir.
Goruntuler yayimcinin kalibrasyonuyla rektifiye edilir; yeni ana nokta goruntu merkezine (960, 540) konur (takip kodu merkezi boyle varsayar).

Asama 1 (kareler):  .venv/bin/python parkur_sistemi/adpd_kestirim.py kareler <agirlik.pt> <bolme> <cikti_dizini> [--max N] [--dizi sequence_001]
   her dizi icin <cikti_dizini>/<bolme>_<dizi>.csv : kutu (canliyla ayni izleyici), ZNCC kayiklik, rektifiye sol kamera ekseninde yer dogrusu.
Asama 2 (kestirim): .venv/bin/python parkur_sistemi/adpd_kestirim.py kestirim <cikti_dizini> <bolme> <cikti.json>
   kollar: stereo (ham olcum + suzgec), mono (bilinen boy: yalniz EGITIM dizilerinden; ham + suzgec), melez (takip kodunun fuzyon suzgeci; W ilk 20 stereo olcumunden, GT'siz).
"""
import sys, os, glob, csv, json, math, datetime
import numpy as np

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HAM = os.path.join(os.environ.get("DVD_DATA", "data"), "adpd", "ham")
GEN, YUK = 1920, 1080


def kalibrasyon():
    c = json.load(open(HAM + "/calibration/stereo/stereo_calibration.json"))
    w = json.load(open(HAM + "/calibration/world_to_camera/world_to_camera.json"))
    r = c["rectification"]
    f = float(r["P1"][0][0]); b = -float(r["P2"][0][3]) / f
    return dict(Kl=np.array(c["left"]["camera_matrix_px"]), Dl=np.array(c["left"]["distortion_coefficients"]),
                Kr=np.array(c["right"]["camera_matrix_px"]), Dr=np.array(c["right"]["distortion_coefficients"]),
                R1=np.array(r["R1"]), R2=np.array(r["R2"]), f=f, b=b,
                Rw=np.array(w["R_world_to_left_camera"]), tw=np.array(w["t_world_to_left_camera_m"]))


def ogretmen(K):
    from asl_replay import load_teacher
    T = load_teacher()
    T.CAMERA_FOV = math.degrees(2 * math.atan(GEN / (2 * K["f"])))
    assert abs(T.compute_focal_length_px(GEN, T.CAMERA_FOV) - K["f"]) < 1e-3
    T.STEREO_BASELINE_M = K["b"]
    T.YOLO_FULLFRAME_MAX_WIDTH = GEN            # tam kare cikarim (dilimleme yok), ince ayardaki gibi
    T.YOLO_IMG_SIZE_EUROC = 832
    return T


def zaman_s(s):
    return datetime.datetime.fromisoformat(s).timestamp()


def kareler(agirlik, bolme, cd, azami=None, yalniz=None):
    import cv2
    from ultralytics import YOLO
    K = kalibrasyon(); T = ogretmen(K); f = K["f"]
    Ky = np.array([[f, 0, GEN / 2.0], [0, f, YUK / 2.0], [0, 0, 1.0]])
    ml = cv2.initUndistortRectifyMap(K["Kl"], K["Dl"], K["R1"], Ky, (GEN, YUK), cv2.CV_16SC2)
    mr = cv2.initUndistortRectifyMap(K["Kr"], K["Dr"], K["R2"], Ky, (GEN, YUK), cv2.CV_16SC2)
    model = YOLO(agirlik); model.model.names = {0: "drone", 1: "uav"}     # canli agirlikla ayni sinif adlari (izleyici ada gore suzer)
    os.makedirs(cd, exist_ok=True)
    for dz in sorted(glob.glob(f"{HAM}/data/{bolme}/sequence_*")):
        ad = os.path.basename(dz)
        if yalniz and ad != yalniz: continue
        A = list(csv.DictReader(open(dz + "/annotations.csv")))
        if azami: A = A[:azami]
        for g in ("TARGET_TRACK_ID", "TARGET_TRACK_BOX", "TARGET_CANDIDATE_BOX"):     # her dizide izleyici sifirdan
            if hasattr(T, g): setattr(T, g, None)
        if hasattr(T, "TARGET_CANDIDATE_COUNT"): T.TARGET_CANDIDATE_COUNT = 0
        S = []
        for a in A:
            L = cv2.imread(dz + "/" + a["left_image"]); R_ = cv2.imread(dz + "/" + a["right_image"])
            if L is None or R_ is None: continue
            L = cv2.remap(L, ml[0], ml[1], cv2.INTER_LINEAR); R_ = cv2.remap(R_, mr[0], mr[1], cv2.INTER_LINEAR)
            pw = np.array([float(a["x_m"]), float(a["y_m"]), float(a["z_m"])])
            g = K["R1"] @ (K["Rw"] @ pw + K["tw"])                                  # rektifiye sol kamera: X sag, Y asagi, Z ileri
            s = {"i": int(a["frame_id"]), "t": zaman_s(a["camera_timestamp"]), "gt_X": g[0], "gt_Y": g[1], "gt_Z": g[2]}
            _, kutu, _ = T.perform_object_tracking(L.copy(), model)
            if kutu is not None and bool(getattr(T, "TARGET_BOX_FRESH", True)):
                x1, y1, x2, y2 = [float(v) for v in kutu]
                s.update(x1=x1, y1=y1, x2=x2, y2=y2, w=x2 - x1, h=y2 - y1, uc=0.5 * (x1 + x2), vc=0.5 * (y1 + y2))
                o = T.zncc_match_right_roi(L, R_, (int(x1), int(y1), int(x2), int(y2)))
                if o[0] is not None and o[0] > 0 and o[4] >= T.MIN_GLUE_INLIERS and o[0] >= T.MIN_DISP_MED_PX:
                    s.update(disp=float(o[0]), Z_st=f * K["b"] / float(o[0]))
            S.append(s)
        an = ["i", "t", "gt_X", "gt_Y", "gt_Z", "x1", "y1", "x2", "y2", "w", "h", "uc", "vc", "disp", "Z_st"]
        with open(f"{cd}/{bolme}_{ad}.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=an); wr.writeheader(); wr.writerows(S)
        print(bolme, ad, "kare", len(S), "kutu", sum("w" in s for s in S), "stereo", sum("Z_st" in s for s in S), flush=True)


def egitim_boyu(K):
    """Hedef boyu W (m): yalniz EGITIM bolmesinin etiket kutulari + yer dogrusu derinligi (sol kamera, ham goruntu)."""
    ad2z = {}
    for dz in glob.glob(f"{HAM}/data/train/sequence_*"):
        for a in csv.DictReader(open(dz + "/annotations.csv")):
            p = K["Rw"] @ np.array([float(a["x_m"]), float(a["y_m"]), float(a["z_m"])]) + K["tw"]
            ad2z[os.path.basename(a["left_image"])[:-4]] = p[2]
    W = []
    for e in glob.glob(f"{HAM}/yolo/labels/train/*.txt"):
        z = ad2z.get(os.path.basename(e)[:-4])
        for s in open(e):
            v = s.split()
            if z and len(v) == 5: W.append(float(v[3]) * GEN * z / K["Kl"][0, 0])
    return float(np.median(W)), len(W), float(np.percentile(W, 25)), float(np.percentile(W, 75))


def olcut(E, G, n):
    """E: hata (k,3), G: yer dogrusu (k,3), n: dizideki toplam kare."""
    if len(E) == 0: return dict(n=0, kapsama=0.0)
    E = np.asarray(E); G = np.asarray(G); m = np.linalg.norm(G, axis=1); mh = np.linalg.norm(G + E, axis=1)
    return dict(n=len(E), kapsama=round(len(E) / n, 4), rmse3d_m=round(float(np.sqrt(np.mean(np.sum(E ** 2, 1)))), 4),
                medyan3d_m=round(float(np.median(np.linalg.norm(E, axis=1))), 4),
                eksen_rmse_xyz_m=[round(float(v), 4) for v in np.sqrt(np.mean(E ** 2, 0))], yanlilik_xyz_m=[round(float(v), 4) for v in E.mean(0)],
                menzil_hata_yuzde_medyan=round(float(100 * np.median(np.abs(mh - m) / m)), 2),
                menzil_hata_yuzde_p95=round(float(100 * np.percentile(np.abs(mh - m) / m, 95)), 2))


def kestirim(cd, bolme, cikti, d0=0.0):
    from filter_replay import run_filter
    K = kalibrasyon(); T = ogretmen(K); f = K["f"]; cx, cy = GEN / 2.0, YUK / 2.0
    Wt, nW, W25, W75 = egitim_boyu(K)
    I3 = np.eye(3); sifir = np.zeros(3)
    kol = {k: {"E": [], "G": [], "N": 0} for k in ("stereo_ham", "mono_ham", "stereo_suzgec", "mono_suzgec", "melez_suzgec")}
    dizi = {}
    for yol in sorted(glob.glob(f"{cd}/{bolme}_sequence_*.csv")):
        R = list(csv.DictReader(open(yol))); n = len(R); ad = os.path.basename(yol)[:-4]
        if d0:                                                    # kayiklik kaymasi duzeltmesi (yalniz EGITIM dizilerinden kestirilen sabit)
            for r in R:
                if r["Z_st"]: r["Z_st"] = f * K["b"] / (float(r["disp"]) - d0) if float(r["disp"]) - d0 > 1 else ""
        st = [r for r in R if r["Z_st"]]
        W0 = float(np.median([float(r["w"]) * float(r["Z_st"]) / f for r in st[:20]])) if st else float("nan")   # melez: GT'siz, ilk 20 stereo
        gir = {"stereo": [], "mono": [], "melez": []}; ham = {"stereo_ham": ([], []), "mono_ham": ([], [])}
        for r in R:
            gc = np.array([float(r["gt_X"]), float(r["gt_Y"]), float(r["gt_Z"])]); gb = np.array(T._cam_to_body(gc))
            x = {"t": float(r["t"]), "R_wb": I3, "v_f": sifir, "gt": gb, "stereo": None, "mono": None, "Rs": None, "Rm": None}
            xs, xm, xh = dict(x), dict(x), dict(x)
            if r["w"]:
                uc, vc, w = float(r["uc"]), float(r["vc"]), float(r["w"])
                if r["Z_st"]:
                    Z = float(r["Z_st"]); c = np.array([(uc - cx) * Z / f, (vc - cy) * Z / f, Z])
                    Rs = T._sigma_cam_to_R_body(T.measurement_sigma_xyz(Z, f, True, disp_sigma_px=T.ZNCC_DISP_SIGMA_PX))
                    xs.update(stereo=T._cam_to_body(c), Rs=Rs); xh.update(stereo=T._cam_to_body(c), Rs=Rs)
                    ham["stereo_ham"][0].append(c - gc); ham["stereo_ham"][1].append(gc)
                Zm = f * Wt / w; c = np.array([(uc - cx) * Zm / f, (vc - cy) * Zm / f, Zm])          # mono kolu: egitimden bilinen boy
                xm.update(mono=T._cam_to_body(c), Rm=T._sigma_cam_to_R_body(T.measurement_sigma_xyz(Zm, f, False, target_width_m=Wt)))
                ham["mono_ham"][0].append(c - gc); ham["mono_ham"][1].append(gc)
                if np.isfinite(W0):
                    Zh = f * W0 / w; c = np.array([(uc - cx) * Zh / f, (vc - cy) * Zh / f, Zh])      # melez: W0 stereodan
                    xh.update(mono=T._cam_to_body(c), Rm=T._sigma_cam_to_R_body(T.measurement_sigma_xyz(Zh, f, False, target_width_m=W0)))
            gir["stereo"].append(xs); gir["mono"].append(xm); gir["melez"].append(xh)
        D = {"kare": n, "W0_stereodan": round(W0, 4) if np.isfinite(W0) else None}
        for k, (E, G) in ham.items():
            kol[k]["E"] += E; kol[k]["G"] += G; kol[k]["N"] += n; D[k] = olcut(E, G, n)
        for a in ("stereo", "mono", "melez"):
            T.tracking_stats.clear() if hasattr(T, "tracking_stats") else None
            S = run_filter(T, gir[a], frame="world", sensors="both")
            t2g = {x["t"]: x["gt"] for x in gir[a]}
            E = [s[1] for s in S]; G = [t2g[s[0]] for s in S]
            k = a + "_suzgec"; kol[k]["E"] += E; kol[k]["G"] += G; kol[k]["N"] += n; D[k] = olcut(E, G, n)
            D[k]["sayac"] = {kk: int(v) for kk, v in getattr(T, "tracking_stats", {}).items() if "nis_gate" in kk}
        dizi[ad] = D
        print(ad, {k: (D[k].get("rmse3d_m"), D[k].get("kapsama")) for k in kol}, flush=True)
    O = dict(bolme=bolme, d0_px=d0, f_px=f, taban_m=K["b"], W_egitim_m=round(Wt, 4), W_egitim_n=nW, W_egitim_p25_p75=[round(W25, 4), round(W75, 4)],
             toplam={k: olcut(v["E"], v["G"], v["N"]) for k, v in kol.items()}, dizi=dizi)
    json.dump(O, open(cikti, "w"), indent=1)
    print(json.dumps(dict(W_egitim_m=O["W_egitim_m"], toplam=O["toplam"]), indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "kareler":
        az = int(a[a.index("--max") + 1]) if "--max" in a else None
        yz = a[a.index("--dizi") + 1] if "--dizi" in a else None
        kareler(a[1], a[2], a[3], az, yz)
    elif a[0] == "d0":                                             # egitim dizilerinden kayiklik kaymasi: medyan(olculen - f b / Z_gt)
        K = kalibrasyon(); D = []; S = {}
        for yol in sorted(glob.glob(f"{a[1]}/train_sequence_*.csv")):
            d = [float(r["disp"]) - K["f"] * K["b"] / float(r["gt_Z"]) for r in csv.DictReader(open(yol)) if r["disp"]]
            D += d; S[os.path.basename(yol)[6:-4]] = round(float(np.median(d)), 2) if d else None
        O = dict(d0_px=round(float(np.median(D)), 3), n=len(D), p25_p75=[round(float(v), 2) for v in np.percentile(D, [25, 75])], dizi_medyan=S)
        json.dump(O, open(a[2], "w"), indent=1); print(O)
    else:
        kestirim(a[1], a[2], a[3], float(a[a.index("--d0") + 1]) if "--d0" in a else 0.0)
