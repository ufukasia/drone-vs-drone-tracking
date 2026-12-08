# -*- coding: utf-8 -*-
"""Platform tanilama (sistem tanima): SimpleFlight multirotorun GERCEK hareket zarfi.

Amac (kullanici karari, secenek a): takipci ve hedef AYNI fiziksel sinirlarla calisacak;
kontrol sinirlari (hiz, ivme, donus hizi) keyfi degil OLCULMUS zarftan turetilecek.
Komutlar kontrol dongusuyle ayni: moveByVelocityBodyFrameAsync + YawMode(is_rate).

Guvenlik: guney koridoru (300 m+ acik, ogrenci carpisma olcumuyle dogrulanmis); ayni anda
yalniz bir dron ucar, test edilmeyen dron 10 m yukari cekilir; her testten sonra carpisma
kontrolu, carpisma olursa tanilama durur.

Cikti: akademik_notlar/figurler/platform_zarfi.json (+ ham zaman serileri .npz)
Kullanim: python parkur_sistemi/platform_id.py [--vehicles drone1,drone2]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import airsim  # noqa: E402
import parkur_runtime as PR  # noqa: E402

OUT = os.path.join(ROOT, "akademik_notlar", "figurler", "platform_zarfi.json")
ROUTE = "cevik_C1_hiz_kademesi"   # guney koridoru baslangic geometrisi (hedef (15,0,-25), yaw -90)


class Collision(RuntimeError):
    pass


class Probe:
    def __init__(self, client, v, offsets):
        self.c, self.v, self.off = client, v, offsets
        self.mark()

    def mark(self):
        # AirSim has_collided SON carpismayi tutar (kalkis oncesi yer temasi dahil) -> yalniz YENI
        # zaman damgasi carpismadir (parkur_runtime ile ayni kural).
        self.stamp = self.c.simGetCollisionInfo(vehicle_name=self.v).time_stamp

    def state(self):
        s = self.c.getMultirotorState(vehicle_name=self.v)
        k = s.kinematics_estimated
        q = k.orientation
        yaw = math.atan2(2 * (q.w_val * q.z_val + q.x_val * q.y_val), 1 - 2 * (q.y_val ** 2 + q.z_val ** 2))
        return (s.timestamp * 1e-9, PR.xyz(k.position), PR.xyz(k.linear_velocity), yaw,
                PR.xyz(k.angular_velocity))

    def collided(self):
        ci = self.c.simGetCollisionInfo(vehicle_name=self.v)
        return bool(ci.has_collided and ci.time_stamp != self.stamp)


    def run(self, cmd, duration, rec_extra=0.0):
        """cmd=(vx, vy, vz, yaw_rate_deg) govde cercevesi; duration s boyunca 20 Hz yenilenir;
        rec_extra s boyunca sifir komutla (fren) kayda devam."""
        rows = []
        t0 = time.monotonic()
        phase_end = t0 + duration
        while True:
            now = time.monotonic()
            if now > phase_end + rec_extra:
                break
            c = cmd if now <= phase_end else (0.0, 0.0, 0.0, 0.0)
            self.c.moveByVelocityBodyFrameAsync(c[0], c[1], c[2], 0.2,
                                               yaw_mode=airsim.YawMode(True, c[3]), vehicle_name=self.v)
            t, p, vel, yaw, w = self.state()
            rows.append([now - t0, t, *p, *vel, yaw, *w, 1.0 if now <= phase_end else 0.0])
            time.sleep(0.02)
        return np.array(rows)

    def hover(self, s=1.5):
        self.c.hoverAsync(vehicle_name=self.v).join(); time.sleep(s)

    def goto(self, pos_common, yaw_deg, speed=5.0):
        loc = PR.local_position(pos_common, self.v, self.off)
        self.c.moveToPositionAsync(*loc, velocity=speed, timeout_sec=60,
                                   yaw_mode=airsim.YawMode(False, yaw_deg), vehicle_name=self.v).join()
        self.hover(1.0)


def step_metrics(a, axis, cmd_val, yaw0):
    """Govde ekseni hiz basamagi metrikleri: erisilen hiz, ivme (10-90%), gecikme, fren."""
    t = a[:, 0]; on = a[:, -1] > 0.5
    vw = a[:, 5:8]
    c, s = math.cos(yaw0), math.sin(yaw0)
    if axis == "fwd":
        v = vw[:, 0] * c + vw[:, 1] * s
    elif axis == "lat":
        v = -vw[:, 0] * s + vw[:, 1] * c
    else:
        v = -vw[:, 2]                                 # yukari pozitif
    sgn = 1.0 if cmd_val >= 0 else -1.0
    v = v * sgn
    vmax = float(np.max(v[on])) if on.any() else float("nan")
    vss = float(np.median(v[on][-10:])) if on.sum() > 10 else vmax
    def t_at(frac):
        idx = np.where(on & (v >= frac * vss))[0]
        return float(t[idx[0]]) if len(idx) else float("nan")
    t10, t63, t90 = t_at(0.1), t_at(0.63), t_at(0.9)
    acc = (0.8 * vss) / (t90 - t10) if np.isfinite(t90 - t10) and t90 > t10 else float("nan")
    off = ~on
    dec = float("nan"); t_stop = float("nan")
    if off.any():
        i0 = np.where(off)[0][0]
        vv = v[i0:]; tt = t[i0:]
        j = np.where(vv <= 0.1 * max(vv[0], 1e-3))[0]
        if len(j):
            t_stop = float(tt[j[0]] - tt[0])
            dec = float(vv[0] / t_stop) if t_stop > 0 else float("nan")
    return {"cmd": cmd_val, "v_ss": vss, "v_max": vmax, "acc_mean_10_90": acc,
            "delay_10pct_s": t10, "t63_s": t63, "brake_decel_mean": dec, "brake_time_s": t_stop}


def yaw_metrics(a, cmd_dps):
    t = a[:, 0]; on = a[:, -1] > 0.5
    wz = np.degrees(a[:, 11]) * (1 if cmd_dps >= 0 else -1)      # sutunlar: t,t,p3,v3,yaw,w3(9-11),on
    wss = float(np.median(wz[on][-15:])) if on.sum() > 15 else float("nan")
    idx = np.where(on & (wz >= 0.9 * wss))[0]
    t90 = float(t[idx[0]]) if len(idx) else float("nan")
    i10 = np.where(on & (wz >= 0.1 * wss))[0]
    t10 = float(t[i10[0]]) if len(i10) else float("nan")
    acc = 0.8 * wss / (t90 - t10) if np.isfinite(t90 - t10) and t90 > t10 else float("nan")
    return {"cmd_dps": cmd_dps, "w_ss_dps": wss, "w_max_dps": float(np.max(wz[on])),
            "acc_dps2": acc, "delay_10pct_s": t10}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicles", default="drone1,drone2")
    a = ap.parse_args()
    import run_parkur
    routes = run_parkur.load_routes()
    route = routes[ROUTE]
    client = airsim.MultirotorClient(); client.confirmConnection()
    offsets, _ = PR.prepare(client, route)
    start_t = route["nodes"][0]["position"]; start_f = route["follower_start"]
    yaw0 = math.radians(float(route["target_yaw_deg"]))
    res = {"route_geometry": ROUTE, "vehicles": {}, "t": time.strftime("%Y-%m-%d %H:%M:%S")}
    raw = {}
    for v in a.vehicles.split(","):
        other = "drone2" if v == "drone1" else "drone1"
        P = Probe(client, v, offsets); O = Probe(client, other, offsets)
        home = start_f if v == "drone1" else start_t
        oth = start_t if v == "drone1" else start_f
        O.goto([oth[0], oth[1], oth[2] - 10.0], math.degrees(yaw0), 3)     # yoldan cekil (10 m yukari)
        P.goto(home, math.degrees(yaw0), 4)
        out = {"forward": [], "lateral": [], "vertical": [], "yaw": []}
        speeds = [3, 5, 7, 9, 12, 15] if v == "drone1" else [5, 9, 15]
        for sp in speeds:
            hold = max(2.5, sp / 3.0)
            arr = P.run((sp, 0, 0, 0), hold, rec_extra=4.0)
            m = step_metrics(arr, "fwd", sp, yaw0); out["forward"].append(m); raw[f"{v}_fwd_{sp}"] = arr
            print(f"[{v}] ileri {sp:>4} m/s -> v_ss {m['v_ss']:.2f} ivme {m['acc_mean_10_90']:.2f} m/s2 "
                  f"gecikme {m['delay_10pct_s']:.2f} s fren {m['brake_decel_mean']:.2f} m/s2", flush=True)
            if P.collided():
                raise Collision(f"{v} ileri {sp} m/s testinde carpisti")
            P.goto(home, math.degrees(yaw0), 6)
        if v == "drone1":
            for sp in (2, 4):
                for sgn in (1, -1):
                    arr = P.run((0, sgn * sp, 0, 0), 1.5, rec_extra=2.5)
                    m = step_metrics(arr, "lat", sgn * sp, yaw0); out["lateral"].append(m)
                    print(f"[{v}] yanal {sgn*sp:+d} m/s -> v_ss {m['v_ss']:.2f} ivme {m['acc_mean_10_90']:.2f}", flush=True)
                    if P.collided():
                        raise Collision(f"{v} yanal {sgn*sp} m/s testinde carpisti")
                    P.goto(home, math.degrees(yaw0), 3)
            for sp in (1, 2, 3, 4, 6):
                for sgn in (1, -1):        # +: yukari (NED vz negatif)
                    dur = min(2.5, 8.0 / sp)
                    arr = P.run((0, 0, -sgn * sp, 0), dur, rec_extra=2.5)
                    m = step_metrics(arr, "vert", sgn * sp, yaw0); out["vertical"].append(m)
                    print(f"[{v}] dikey {sgn*sp:+d} m/s -> v_ss {m['v_ss']:.2f} ivme {m['acc_mean_10_90']:.2f}", flush=True)
                P.goto(home, math.degrees(yaw0), 3)
            for w in (30, 60, 90, 120, 180, 360):
                arr = P.run((0, 0, 0, w), 3.0, rec_extra=2.0)
                m = yaw_metrics(arr, w); out["yaw"].append(m)
                print(f"[{v}] donus {w:>4} der/s -> w_ss {m['w_ss_dps']:.1f} ivme {m['acc_dps2']:.0f} der/s2 "
                      f"gecikme {m['delay_10pct_s']:.2f} s", flush=True)
                if P.collided():
                    raise Collision(f"{v} donus {w} testinde carpisti")
                P.goto(home, math.degrees(yaw0), 3)
        if P.collided() or O.collided():
            raise Collision(f"{v} test dizisinde carpisma")
        res["vehicles"][v] = out
        P.goto(home, math.degrees(yaw0), 4)
        O.goto(oth, math.degrees(yaw0), 3)
    # zarf ozeti
    f = res["vehicles"].get("drone1", {})
    if f.get("forward"):
        res["envelope"] = {
            "v_max_horizontal": max(m["v_ss"] for m in f["forward"]),
            "acc_horizontal_at_max": f["forward"][-1]["acc_mean_10_90"],
            "brake_decel_at_max": f["forward"][-1]["brake_decel_mean"],
            "delay_s_median": float(np.nanmedian([m["delay_10pct_s"] for m in f["forward"]])),
            "v_max_vertical_up": max((m["v_ss"] for m in f["vertical"] if m["cmd"] > 0), default=None),
            "v_max_vertical_down": max((m["v_ss"] for m in f["vertical"] if m["cmd"] < 0), default=None),
            "yaw_rate_max_dps": max((m["w_ss_dps"] for m in f["yaw"]), default=None),
            "yaw_acc_dps2_at_max": f["yaw"][-1]["acc_dps2"] if f.get("yaw") else None}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    np.savez_compressed(OUT.replace(".json", "_ham.npz"), **raw)
    print(json.dumps(res.get("envelope", {}), indent=1), flush=True)
    print("->", OUT)


if __name__ == "__main__":
    try:
        main()
    except Collision as e:
        print(f"[!] CARPISMA - TUM TANILAMA DURDURULDU: {e}", flush=True)
        c = airsim.MultirotorClient(); c.confirmConnection()
        for v_ in ("drone1", "drone2"):
            c.hoverAsync(vehicle_name=v_)
        sys.exit(2)
