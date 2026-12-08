"""Parkur orchestration; instructor perception/control functions remain unchanged.

RPC clients are created and used by one thread only. The common map frame is
drone1's spawn NED frame; per-vehicle API origins are translated at the boundary.
"""
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

import airsim


def xyz(vector):
    return [float(vector.x_val), float(vector.y_val), float(vector.z_val)]


class OwnedClient:
    """Own an RPC event loop in the calling thread, and pump async writes."""
    def __init__(self, timeout_value=35):
        self.owner = threading.get_ident()
        self.raw = airsim.MultirotorClient(timeout_value=timeout_value)
        if not self.raw.ping():
            raise RuntimeError("AirSim RPC cevap vermedi")

    def __getattr__(self, name):
        method = getattr(self.raw, name)
        def call(*args, **kwargs):
            if threading.get_ident() != self.owner:
                raise RuntimeError("RPC client baska thread'den kullanilamaz")
            value = method(*args, **kwargs)
            if name.endswith("Async"):
                # call_async alone does not run msgpackrpc's event loop. A short
                # synchronous ping flushes sends/replies without waiting for flight.
                self.raw.ping()
            return value
        return call

    def close(self):
        self.raw.client.close()


class CommonPoseView:
    def __init__(self, client, offsets):
        self.client, self.offsets = client, offsets

    def simGetVehiclePose(self, vehicle_name):
        pose = self.client.simGetVehiclePose(vehicle_name=vehicle_name)
        offset = self.offsets[vehicle_name]
        pose.position.x_val += offset[0]
        pose.position.y_val += offset[1]
        pose.position.z_val += offset[2]
        return pose

    def __getattr__(self, name):
        # getMultirotorState vb. (hiz/acisal hiz/zaman damgasi) ofsetten bagimsiz
        return getattr(self.client, name)


class Tee:
    def __init__(self, terminal, logfile, lock):
        self.terminal, self.logfile, self.lock = terminal, logfile, lock

    def write(self, value):
        with self.lock:
            try:
                self.terminal.write(value)
            except UnicodeEncodeError:
                encoding = getattr(self.terminal, "encoding", None) or "utf-8"
                self.terminal.write(value.encode(encoding, errors="replace").decode(encoding))
            self.logfile.write(value)
            self.logfile.flush()
        return len(value)

    def flush(self):
        with self.lock:
            self.terminal.flush()
            self.logfile.flush()


def target_bearing_in_follower(client, offsets, target_xyz, follower_xyz):
    """GT: hedefin takipci GOVDE cercevesindeki yatay/dikey acisi (derece).

    Sol kamera govdenin X=+0.4 m onunde; aci kamera merkezinden olculur.
    Yalniz degerlendirme icindir; algoritmaya geri beslenmez."""
    q = client.simGetVehiclePose(vehicle_name="drone1").orientation
    w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
    r = [[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
         [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
         [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]]
    d = [t - f for t, f in zip(target_xyz, follower_xyz)]
    body = [sum(r[i][j] * d[i] for i in range(3)) for j in range(3)]  # R^T d
    fwd = body[0] - 0.4
    yaw = math.degrees(math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
    return (math.degrees(math.atan2(body[1] + 0.125, fwd)),
            math.degrees(math.atan2(body[2], fwd)), yaw)


def common_position(client, vehicle, offsets):
    return xyz(CommonPoseView(client, offsets).simGetVehiclePose(vehicle).position)


def local_position(position, vehicle, offsets):
    return [p - o for p, o in zip(position, offsets[vehicle])]


def prepare_plot_backend(plt, no_plot_show):
    """Validate the plot window before flight; leave metric/plot equations intact."""
    candidates = ("Agg",) if no_plot_show else ("QtAgg", "TkAgg")
    failures = []
    for backend in candidates:
        try:
            plt.switch_backend(backend)
            figure = plt.figure()
            plt.close(figure)
            # Sinama figurunun Tk nesneleri (PhotoImage, Variable) burada, ANA is parcaciginda yok edilmeli.
            # Aksi halde cop toplayici onlari kamera is parcaciginda siler -> "main thread is not in main
            # loop" + "Tcl_AsyncDelete: async handler deleted by the wrong thread" ile surec coker
            # (6 Eki 2026; yalniz grafik penceresi acik kosularda, --no-plot-show'da Agg oldugu icin yok).
            del figure
            gc.collect()
            return backend
        except Exception as exc:
            failures.append(f"{backend}: {exc}")
    raise RuntimeError("Grafik penceresi acilamadi; ucus baslatilmadi. " + " | ".join(failures))


def reference_at(route, elapsed):
    nodes = route["nodes"]
    for a, b in zip(nodes, nodes[1:]):
        if elapsed <= b["t_s"]:
            dt = b["t_s"] - a["t_s"]
            u = max(0.0, min(1.0, (elapsed - a["t_s"]) / dt))
            velocity = [(q - p) / dt for p, q in zip(a["position"], b["position"])]
            position = [p + u * (q - p) for p, q in zip(a["position"], b["position"])]
            return position, velocity
    return nodes[-1]["position"], [0.0, 0.0, 0.0]


def waypoint_command(position, previous, goal, speed):
    delta = [b-a for a,b in zip(position, goal)]
    remaining = math.dist(position, goal)
    velocity = [d / max(remaining, 1e-9) * min(speed, .8*remaining) for d in delta]
    segment = [b-a for a,b in zip(previous, goal)]
    length2 = sum(v*v for v in segment)
    u = max(0, min(1, sum((p-a)*v for p,a,v in zip(position,previous,segment)) / max(length2, 1e-9)))
    nearest = [a+u*v for a,v in zip(previous,segment)]
    return velocity, remaining, math.dist(position, nearest)


def validate_spatial_path(route):
    if route.get("repeat", "once") not in ("once", "ping_pong"):
        raise ValueError("repeat: once veya ping_pong olmali")
    for field in ("speed_mps", "arrival_tolerance_m", "max_path_error_m",
                  "stall_timeout_s", "safe_distance_m"):
        value = route[field]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Gecersiz {field}")
    points = route["points"]
    if len(points) < 2:
        raise ValueError("En az baslangic ve bitis koordinati gerekli")
    for position in [route["follower_start"]] + [p["position"] for p in points]:
        if len(position) != 3 or not all(isinstance(v, (float,int)) and not isinstance(v,bool) and math.isfinite(v) for v in position):
            raise ValueError("Gecersiz koordinat")
    for a,b in zip(points, points[1:]):
        if math.dist(a["position"], b["position"]) <= route["arrival_tolerance_m"]:
            raise ValueError("Ardisik noktalar varis toleransindan yakin olamaz")
    target_yaw = float(route.get("target_yaw_deg", 0))
    follower_yaw = float(route.get("follower_yaw_deg", target_yaw))
    if not all(math.isfinite(yaw) and -180 <= yaw <= 180 for yaw in (target_yaw, follower_yaw)):
        raise ValueError("Baslangic yaw -180..180 derece ve sonlu olmali")
    first_delta = [b-a for a,b in zip(points[0]["position"], points[1]["position"])]
    first_heading = math.degrees(math.atan2(first_delta[1], first_delta[0]))
    heading_error = abs((target_yaw-first_heading+180) % 360 - 180)
    if heading_error > route.get("initial_heading_tolerance_deg", 5):
        raise ValueError(f"Baslangic yaw ilk rota yonuyle uyumsuz: {heading_error:.1f} derece")
    if math.dist(points[0]["position"], route["follower_start"]) < route["safe_distance_m"]:
        raise ValueError("Baslangicta dronelar guvenli mesafeden yakin")
    forward = (math.cos(math.radians(target_yaw)), math.sin(math.radians(target_yaw)))
    target_from_follower = [points[0]["position"][i] - route["follower_start"][i] for i in range(2)]
    longitudinal = sum(a*b for a,b in zip(target_from_follower, forward))
    lateral = abs(target_from_follower[0]*forward[1] - target_from_follower[1]*forward[0])
    if longitudinal < route["safe_distance_m"] or lateral > 2:
        raise ValueError("Takipci hedefin arkasinda ve kamerada baslamali")
    envelope = route.get("safety_envelope")
    if envelope:
        for point in points:
            for index, axis in enumerate("xyz"):
                low, high = envelope[axis]
                if not low <= point["position"][index] <= high:
                    raise ValueError(f"{axis} koordinati guvenli koridor disinda")
    max_turn = route.get("max_turn_deg")
    if max_turn:
        for first, middle, last in zip(points, points[1:], points[2:]):
            incoming = [b-a for a,b in zip(first["position"], middle["position"])]
            outgoing = [b-a for a,b in zip(middle["position"], last["position"])]
            cosine = sum(a*b for a,b in zip(incoming, outgoing)) / math.sqrt(
                sum(a*a for a in incoming) * sum(b*b for b in outgoing))
            angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            if angle > max_turn:
                raise ValueError(f"Keskin donus: {angle:.1f} > {max_turn:.1f} derece")
    if "duration_s" in route or any("t_s" in p for p in points):
        raise ValueError("spatial_path sureyle sinirlandirilamaz")


class SpatialCursor:
    """Coordinate arrival advances the route; wall clock never completes a leg."""
    def __init__(self, count, repeat="once"):
        self.count, self.repeat = count, repeat
        self.previous, self.goal, self.direction, self.legs = 0, 1, 1, 0

    def arrive(self):
        self.previous = self.goal
        candidate = self.goal + self.direction
        if not 0 <= candidate < self.count:
            self.legs += 1
            if self.repeat == "once":
                return False
            self.direction *= -1
            candidate = self.goal + self.direction
        self.goal = candidate
        return True


def run_stopped_cleanly(outcome):
    return outcome["status"] in ("completed", "user_stopped") and not outcome["errors"]


def validate_timed_path(route):
    nodes = route["nodes"]
    for name in ("duration_s", "speed_limit_mps", "max_path_error_m", "safe_distance_m"):
        value = route[name]
        if isinstance(value, bool) or not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"Gecersiz {name}")
    if len(nodes) < 2 or nodes[0]["t_s"] != 0 or nodes[-1]["t_s"] != route["duration_s"]:
        raise ValueError("Koordinat-zaman noktalarinin baslangic/bitis suresi gecersiz")
    for node in nodes:
        if (not math.isfinite(float(node["t_s"])) or len(node["position"]) != 3
                or not all(math.isfinite(float(v)) for v in node["position"])):
            raise ValueError("Gecersiz koordinat")
    if len(route["follower_start"]) != 3 or not all(math.isfinite(float(v)) for v in route["follower_start"]):
        raise ValueError("Gecersiz takipci baslangici")
    for a, b in zip(nodes, nodes[1:]):
        dt = b["t_s"] - a["t_s"]
        if dt <= 0 or math.dist(a["position"], b["position"]) / dt > route["speed_limit_mps"]:
            raise ValueError("Noktalarin zamani/hizi gecersiz")


EXPECTED_SPAWNS = {"drone1": (0.0, 0.0, 0.0), "drone2": (5.0, 0.0, 0.0)}


def check_simulator_settings(settings):
    """Parkur koridorlari bu dogus noktalarina ve stereo kameralara gore olculdu.
    Farkli bir settings.json ile rota haritada kayar ve drone binaya carpabilir;
    bu yuzden drone'lar kalkmadan once durdurulur."""
    vehicles = settings.get("Vehicles", {})
    problems = []
    for name, expected in EXPECTED_SPAWNS.items():
        vehicle = vehicles.get(name, {})
        actual = tuple(float(vehicle.get(axis, 0.0)) for axis in ("X", "Y", "Z"))
        if math.dist(actual, expected) > 0.01:
            problems.append(f"{name} dogus noktasi {actual}, beklenen {expected}")
    cameras = vehicles.get("drone1", {}).get("Cameras", {})
    for camera in ("left_cam", "right_cam"):
        if camera not in cameras:
            problems.append(f"drone1 uzerinde '{camera}' kamerasi yok")
    if problems:
        raise RuntimeError(
            "Simulator parkur ayarlariyla acilmamis (" + "; ".join(problems) + ").\n"
            "Simulatoru kapatip parkur ayariyla yeniden acin (Linux: ./AirSimNH_Parkur_Baslat.sh; Windows: CityEnviron_Parkur_Baslat.bat) "
            "(parkur_dokumantasyon/AirSim_settings.json'u kullanir, Documents\\AirSim\\settings.json'a dokunmaz).")


CS_KONSOL = ("r.EyeAdaptation.MethodOverride 3", "r.ExposureOffset 7")   # dedektorun egitim goruntuleriyle ayni pozlama
CS_HEDEF_OLCEK = 0.80 / 0.368                                               # egitim verisindeki hedef govde (0.80 m)


def ned_to_geo(home, position):
    """drone1 yerel NED (m) -> GeoPoint (kucuk ofset, kuresel yaklasim); gorus hatti testi icin (cs_veri_uret.ned2geo ile ayni)."""
    radius = 6378137.0
    g = airsim.GeoPoint()
    g.latitude = home.latitude + math.degrees(position[0] / radius)
    g.longitude = home.longitude + math.degrees(position[1] / (radius * math.cos(math.radians(home.latitude))))
    g.altitude = home.altitude - position[2]
    return g


def prepare_city_sample(client, route):
    """City Sample (Colosseum, UE 5.6): reset YOK (dogus park halindeki arabanin icinde; reset sonrasi drone devrik kalabiliyor).
    Dogus sutununda dikey tirmanis -> hedef olcegi + pozlama -> iki dron baslangic noktalarina isinlanir -> ayni noktaya
    moveToPosition (isinlama sonrasi hover hedefini sifirlar) -> sinirli konum geri beslemesiyle ince hizalama.
    Isinlama ve hazirlik carpismalari sayilmaz (execute carpisma damgalarini hazirliktan SONRA alir)."""
    client.simPause(False)
    settings = json.loads(client.getSettingsString())
    check_simulator_settings(settings)
    if not {"drone1", "drone2"}.issubset(client.listVehicles()):
        raise RuntimeError("Simulatorde drone1 ve drone2 bulunmali")
    origins = {}
    for vehicle in ("drone1", "drone2"):
        obj = xyz(client.simGetObjectPose(vehicle).position)
        loc = xyz(client.simGetVehiclePose(vehicle_name=vehicle).position)
        origins[vehicle] = [a - b for a, b in zip(obj, loc)]
        if not all(math.isfinite(x) for x in origins[vehicle]):
            raise RuntimeError(f"{vehicle} harita koordinati okunamadi")
    offsets = {v: [a - b for a, b in zip(o, origins["drone1"])] for v, o in origins.items()}
    print(f"[Baslangic][CS] API -> ortak harita ofsetleri: {offsets}", flush=True)
    for vehicle in offsets:
        client.enableApiControl(True, vehicle)
        if not client.armDisarm(True, vehicle):
            raise RuntimeError(f"{vehicle} arm basarisiz")
        client.simSetTraceLine([0.0, 0.0, 0.0, 0.0], 0.0, vehicle)
    climb = -abs(float(route.get("cs_tirmanis_m", 14.0)))
    futures = [client.moveToZAsync(climb - offsets[v][2], 4, timeout_sec=30, vehicle_name=v) for v in offsets]
    for future in futures:
        future.join()
    k = float(route.get("hedef_olcek", CS_HEDEF_OLCEK))
    client.simSetObjectScale("drone2", airsim.Vector3r(k, k, k))
    for command in route.get("konsol", CS_KONSOL):
        client.simRunConsoleCommand(command)
    nodes = route["points"] if route["route_type"] == "spatial_path" else route["nodes"]
    destinations = {"drone2": nodes[0]["position"], "drone1": route["follower_start"]}
    yaws = {"drone2": float(route.get("target_yaw_deg", 0)),
            "drone1": float(route.get("follower_yaw_deg", route.get("target_yaw_deg", 0)))}
    for v, p in destinations.items():
        pose = airsim.Pose(airsim.Vector3r(*local_position(p, v, offsets)), airsim.to_quaternion(0, 0, math.radians(yaws[v])))
        client.simSetVehiclePose(pose, True, vehicle_name=v)
    time.sleep(0.2)
    futures = [client.moveToPositionAsync(*local_position(p, v, offsets), velocity=1, timeout_sec=15,
               yaw_mode=airsim.YawMode(False, yaws[v]), vehicle_name=v) for v, p in destinations.items()]
    for future in futures:
        future.join()
    aligned_since = None
    deadline = time.monotonic() + 40   # 4060 Ti simulatorunde oturma daha yavas (02.12)
    while time.monotonic() < deadline:
        aligned = True
        for v, p in destinations.items():
            actual = common_position(client, v, offsets)
            command = [max(-1.0, min(1.0, d - c)) for d, c in zip(p, actual)]
            client.moveByVelocityAsync(*command, duration=0.3, yaw_mode=airsim.YawMode(False, yaws[v]), vehicle_name=v)
            aligned = aligned and math.dist(actual, p) < 0.2
        if aligned:
            aligned_since = aligned_since or time.monotonic()
            if time.monotonic() - aligned_since > 1.5:
                break
        else:
            aligned_since = None
        time.sleep(0.05)
    for v, p in destinations.items():
        actual = common_position(client, v, offsets)
        if math.dist(actual, p) > 0.4:
            raise RuntimeError(f"{v} baslangic hatasi buyuk: {actual} != {p}")
        print(f"[Baslangic][CS] {v} harita NED={tuple(round(x, 2) for x in actual)} yaw={yaws[v]:.1f}")
    return offsets, settings


def prepare(client, route):
    if route.get("ortam") == "city_sample":
        return prepare_city_sample(client, route)
    client.reset()
    client.simPause(False)
    time.sleep(0.7)
    # After reset the drones spawn ~1.7 m above ground and fall for ~1.5 s;
    # takeoff during the fall is rejected ("already moving"). Wait until settled.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        speeds = [math.sqrt(sum(v*v for v in xyz(client.getMultirotorState(
                  vehicle_name=name).kinematics_estimated.linear_velocity)))
                  for name in ("drone1", "drone2")]
        if max(speeds) < 0.05:
            break
        time.sleep(0.2)
    settings = json.loads(client.getSettingsString())
    check_simulator_settings(settings)
    if not {"drone1", "drone2"}.issubset(client.listVehicles()):
        raise RuntimeError("Simulatorde drone1 ve drone2 bulunmali")
    # Actor poses are map-wide; vehicle poses have distinct home origins.
    origins = {}
    for vehicle in ("drone1", "drone2"):
        obj = xyz(client.simGetObjectPose(vehicle).position)
        loc = xyz(client.simGetVehiclePose(vehicle_name=vehicle).position)
        origins[vehicle] = [a - b for a, b in zip(obj, loc)]
        if not all(math.isfinite(x) for x in origins[vehicle]):
            raise RuntimeError(f"{vehicle} harita koordinati okunamadi")
    offsets = {v: [a - b for a, b in zip(o, origins["drone1"])] for v, o in origins.items()}
    print(f"[Baslangic] API -> ortak harita ofsetleri: {offsets}", flush=True)
    for vehicle in offsets:
        client.enableApiControl(True, vehicle)
        if not client.armDisarm(True, vehicle):
            raise RuntimeError(f"{vehicle} arm basarisiz")
    futures = {v: client.takeoffAsync(timeout_sec=12, vehicle_name=v) for v in offsets}
    for vehicle, future in futures.items():
        result = future.get()
        state = client.getMultirotorState(vehicle_name=vehicle)
        if result is False and state.landed_state != airsim.LandedState.Flying:
            raise RuntimeError(f"{vehicle} kalkis basarisiz")
    if route.get("route_type") in ("timed_path", "spatial_path"):
        points = route["points"] if route["route_type"] == "spatial_path" else route["nodes"]
        destinations = {"drone2": points[0]["position"], "drone1": route["follower_start"]}
    else:
        start = route["start"]
        target = list(start["target_position_ned_m"][:2]) + [start["target_altitude_ned_m"]]
        follower = start.get("follower_position_ned_m", [-(start["safe_distance_m"] + 2), 0, 0])
        # Legacy JSON stores each vehicle's own API coordinates. Preserve its
        # original physical placement when presenting positions in the map frame.
        follower = list(follower[:2]) + [start["follower_altitude_ned_m"]]
        destinations = {"drone2": [p+o for p,o in zip(target, offsets["drone2"])],
                        "drone1": [p+o for p,o in zip(follower, offsets["drone1"])]}
    futures = [client.moveToZAsync(local_position(p, v, offsets)[2], 3,
                                  timeout_sec=25, vehicle_name=v) for v, p in destinations.items()]
    for future in futures:
        if future.get() is False:
            raise RuntimeError("Irtifaya ulasilamadi")
    yaws = {"drone2": float(route.get("target_yaw_deg", 0)),
            "drone1": float(route.get("follower_yaw_deg", route.get("target_yaw_deg", 0)))}
    futures = [client.moveToPositionAsync(*local_position(p, v, offsets), velocity=2,
               timeout_sec=25, yaw_mode=airsim.YawMode(False, yaws[v]), vehicle_name=v)
               for v, p in destinations.items()]
    for future in futures:
        if future.get() is False:
            raise RuntimeError("Parkur baslangicina ulasilamadi")
    # AirSim's moveToPosition completion tolerance is too loose for a repeated
    # starting geometry. Finish with bounded position feedback for both vehicles.
    aligned_since = None
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        aligned = True
        for v, p in destinations.items():
            actual = common_position(client, v, offsets)
            error = [desired - current for desired, current in zip(p, actual)]
            command = [max(-1.0, min(1.0, e)) for e in error]
            client.moveByVelocityAsync(*command, duration=0.3,
                       yaw_mode=airsim.YawMode(False, yaws[v]), vehicle_name=v)
            aligned = aligned and math.dist(actual, p) < 0.2
        if aligned:
            aligned_since = aligned_since or time.monotonic()
            if time.monotonic() - aligned_since > 1:
                break
        else:
            aligned_since = None
        time.sleep(0.05)
    for v, p in destinations.items():
        actual = common_position(client, v, offsets)
        if math.dist(actual, p) > 0.25:
            raise RuntimeError(f"{v} baslangic hatasi buyuk: {actual} != {p}")
        print(f"[Baslangic] {v} harita NED={tuple(round(x, 2) for x in actual)} yaw={yaws[v]:.1f}")
    return offsets, settings


def execute(root, route_id, route, *, survey=False, no_plot_show=False, profile=False, asl=True, harici=False):
    # harici=True: takipci (drone1) DISARIDAN (rakip planlayici kopru) surulur; takip kodu yuklenmez, hedef rotasi ve olcumler aynidir.
    survey = survey or harici
    root = Path(root)
    # Kullanici karari (3 Eki 2026): kosular dosya biriktirmemeli; yeni kosu baslarken onceki
    # kosu dizinleri silinir (sha/ ve KEEP isaretli dizinler korunur). Coklu karsilastirma
    # deneyleri icin PARKUR_KEEP_RUNS=N (son N kosu tutulur).
    try:
        from cleanup_outputs import prune
        prune(keep_last=int(os.environ.get("PARKUR_KEEP_RUNS", "0")))
    except Exception as e:
        print(f"[Temizlik] atlandi: {e}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    from cs_dedektor_kollari import kol_secimi, KOLLAR, uygula as kol_uygula
    dedektor_kolu = None if (survey or harici) else kol_secimi()
    if dedektor_kolu:                                   # dedektor kolu (hbb/obb/poz_kutu/poz_pnp): rotanin dedektorunu ezer
        route = dict(route); route["dedektor"], route["yolo_imgsz"] = KOLLAR[dedektor_kolu]
    kol_eki = f"_kol-{dedektor_kolu}" if dedektor_kolu and dedektor_kolu != "hbb" else ""
    run_dir = root / "parkur_sonuclari" / f"{stamp}_{route_id}{'_harici' if harici else ('_survey' if survey else '')}{kol_eki}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "ACTIVE").write_text(str(os.getpid()), encoding="utf-8")   # temizlik calisan kosuya dokunmaz
    with (run_dir / "parkur.json").open("w", encoding="utf-8") as f:
        json.dump(route, f, indent=2, ensure_ascii=False)
    stdout, stderr = sys.stdout, sys.stderr
    log = (run_dir / "run.log").open("w", encoding="utf-8", buffering=1)
    # Yerel (native) cokmelerde Python izi kaybolur; faulthandler tum thread'lerin
    # yiginini fault.log'a yazar (test_04 ardisik kosuda sessizce cokuyordu).
    import faulthandler
    fault_file = (run_dir / "fault.log").open("w", encoding="utf-8")
    faulthandler.enable(file=fault_file, all_threads=True)
    log_lock = threading.Lock()
    sys.stdout, sys.stderr = Tee(stdout, log, log_lock), Tee(stderr, log, log_lock)
    client = teacher = profiler = started = None
    workers = []
    errors = []
    telemetry = []
    stop = threading.Event()
    outcome = {"route": route_id, "status": "starting", "survey": survey and not harici, "harici_takipci": harici,
               "run_dir": str(run_dir), "errors": errors}
    hud = None                                          # deney bilgi seridi (yalniz gosterim; cs_deney_hud.py)
    try:
        if os.environ.get("CS_HUD", "1") != "0":
            import cs_deney_hud as _hudm
            hud = _hudm.Hud(_hudm.bilgi_olustur(route_id, route, "elastic" if harici else ("survey" if survey else (dedektor_kolu or "hbb"))),
                            dosyaya_yaz=harici)
    except Exception as _e:
        print(f"[Hud] kurulamadi: {_e}")
    try:
        from msgpack_fast import metadata
        outcome["transport"] = metadata()
        print(f"[Parkur] Kayit: {run_dir}")
        print(f"[Durdurma] Kamera penceresinde Q / terminalde Ctrl+C. Alternatif: {run_dir / 'STOP'} dosyasi.")
        if not survey:
            # Hocanin kodu proje kokunden "models"/"lightglue" gibi paketleri import eder;
            # bu calistirici parkur_sistemi/ altina tasindigi icin kok sys.path'te olmayabilir.
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            if route.get("dedektor"):                       # City Sample parkurlari kendi dedektorunu secer
                os.environ["DEDEKTOR"] = route["dedektor"]
            spec = importlib.util.spec_from_file_location("teacher", root / "drone vs drone.py")
            teacher = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(teacher)
            if route.get("yolo_imgsz"):                     # 752x480 tam kare cikarim boyutu (val'de secildi)
                teacher.YOLO_IMG_SIZE_EUROC = int(route["yolo_imgsz"])
                outcome["yolo_imgsz"] = teacher.YOLO_IMG_SIZE_EUROC
            if dedektor_kolu:
                outcome["dedektor_kolu"] = kol_uygula(teacher, dedektor_kolu)
                print(f"[Kol] dedektor kolu: {outcome['dedektor_kolu']}", flush=True)
            outcome["plot_backend"] = prepare_plot_backend(teacher.plt, no_plot_show)
            if hud:
                try:
                    _hudm.kur(teacher, hud)
                except Exception as _e:
                    print(f"[Hud] pencereye baglanamadi: {_e}")
            print(f"[Grafik] Pencere altyapisi hazir: {outcome['plot_backend']}")
            outcome["teacher_sha256"] = hashlib.sha256((root / "drone vs drone.py").read_bytes()).hexdigest()
            model = next(root / "drone_detection" / c / "weights" / "best.pt"
                         for c in teacher.DETECTOR_CANDIDATES
                         if (root / "drone_detection" / c / "weights" / "best.pt").exists())
            outcome["model"] = str(model)
            print(f"[Parkur] Model: {model}")
            stop = teacher.stop_event
            teacher.FRAME_LOG_PATH = str(run_dir / "frame_log.csv")
            # Parkur guvenli mesafesi varsayilandir; CTRL_SET="SAFE_DISTANCE=..." (deney/arama) ona USTUN gelir.
            # (5 Eki: bu ust yazma CTRL_SET'i sessizce siliyordu -> D0 aramasinin iki kolu da 6 m kosmustu.)
            if "SAFE_DISTANCE=" not in os.environ.get("CTRL_SET", ""):
                teacher.SAFE_DISTANCE = route.get("safe_distance_m", route.get("start", {}).get("safe_distance_m", 6))
            outcome["safe_distance_used_m"] = float(teacher.SAFE_DISTANCE)
            outcome["yontem"] = teacher._yontem_adi() if hasattr(teacher, "_yontem_adi") else None
            outcome["kontrol"] = getattr(teacher, "CONTROL_LIMITS", None)
            outcome["dedektor"] = getattr(teacher, "DEDEKTOR", None)
            if hasattr(teacher, "calistirma_ozeti"):
                print(teacher.calistirma_ozeti(), flush=True)
            outcome["ctrl_set"] = os.environ.get("CTRL_SET", "")
            if asl:
                asl_kok = os.environ.get("CS_ASL_KOK")          # buyuk kayitlar veri diskine; kosu dizininde baglanti kalir
                if asl_kok:
                    hedef = Path(asl_kok) / run_dir.name; hedef.mkdir(parents=True, exist_ok=True)
                    (run_dir / "asl").symlink_to(hedef, target_is_directory=True)
                    teacher.ASL_RECORD_DIR = str(hedef)
                else:
                    teacher.ASL_RECORD_DIR = str(run_dir / "asl")
        client = OwnedClient()
        offsets, settings = prepare(client, route)
        outcome["coordinate_offsets"] = offsets
        with (run_dir / "simulator_settings.json").open("w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2, ensure_ascii=False)
        left_capture = settings["Vehicles"]["drone1"]["Cameras"]["left_cam"].get("CaptureSettings", [{}])[0]
        outcome["camera_resolution"] = [left_capture.get("Width"), left_capture.get("Height")]
        print(f"[Kamera] left_cam {outcome['camera_resolution'][0]}x{outcome['camera_resolution'][1]}")
        if teacher:
            if route.get("camera_calibration") == "simulator_projection":
                camera = client.simGetCameraInfo("left_cam", vehicle_name="drone1")
                matrix = camera.proj_mat.matrix
                # AirSim NED projection: horizontal image axis is camera Y,
                # homogeneous divisor is camera X (both signs cancel in magnitude).
                scale = abs(matrix[0][1] / matrix[3][0])
                if not math.isfinite(scale) or scale <= 0:
                    raise RuntimeError("Kamera projeksiyon matrisi anlasilamadi")
                old_fov = teacher.CAMERA_FOV
                teacher.CAMERA_FOV = math.degrees(2 * math.atan(1 / scale))
                right = client.simGetCameraInfo("right_cam", vehicle_name="drone1")
                teacher.STEREO_BASELINE_M = math.dist(xyz(camera.pose.position), xyz(right.pose.position))
                outcome["camera_calibration"] = {
                    "source": "live AirSim projection matrix", "old_fov_deg": old_fov,
                    "fov_deg": teacher.CAMERA_FOV, "baseline_m": teacher.STEREO_BASELINE_M,
                    "projection_matrix": matrix}
                print(f"[Kalibrasyon] FOV {old_fov:.2f} -> {teacher.CAMERA_FOV:.2f} derece; "
                      f"baseline={teacher.STEREO_BASELINE_M:.4f}m (canli kamera)")
            outcome["runtime_parameters"] = route.get("runtime_parameters", {})
            for name, value in outcome["runtime_parameters"].items():
                if name not in {"DETECTION_TIMEOUT", "TRACK_TIMEOUT_SEC"}:
                    raise ValueError(f"Desteklenmeyen calisma zamani ayari: {name}")
                if not math.isfinite(value) or not 0 < value <= 2:
                    raise ValueError(f"Gecersiz ayar: {name}")
                setattr(teacher, name, value)
                print(f"[Ayar] {name}={value}")
            # The instructor's metric equations are retained; their input poses
            # are brought into one common frame before subtracting them.
            metrics = teacher.get_ground_truth_metrics
            distance = teacher.get_ground_truth_distance
            teacher.get_ground_truth_metrics = lambda c, *a, **kw: metrics(CommonPoseView(c, offsets), *a, **kw)
            teacher.get_ground_truth_distance = lambda c, *a, **kw: distance(CommonPoseView(c, offsets), *a, **kw)
            if hasattr(teacher, "ground_truth_at_image_time"):
                gt_at_img = teacher.ground_truth_at_image_time
                teacher.ground_truth_at_image_time = lambda c, *a, **kw: gt_at_img(CommonPoseView(c, offsets), *a, **kw)
            if profile:
                from parkur_profile import PipelineProfile
                profiler = PipelineProfile()
                profiler.install(teacher)
            if os.environ.get("CS_HESAP_HZ"):
                # Hesap butcesi deneyi (05.12): daha yavas bir bilgisayari taklit eder. Takip kodu DEGISMEZ; dedektor cagrisi
                # sarilir ve kare periyodu en az 1/Hz olacak bicimde tespit asamasi uzatilir (hem kare hizi duser hem gecikme artar).
                _hz = float(os.environ["CS_HESAP_HZ"]); _pot = teacher.perform_object_tracking; _son = [None]

                def _yavas_tespit(*a, **kw):
                    r = _pot(*a, **kw)
                    if _son[0] is not None:
                        _kalan = 1.0 / _hz - (time.perf_counter() - _son[0])
                        if _kalan > 0:
                            time.sleep(_kalan)
                    _son[0] = time.perf_counter()
                    return r
                teacher.perform_object_tracking = _yavas_tespit
                outcome["hesap_hz"] = _hz
                print(f"[Parkur] Hesap butcesi: kare hizi en cok {_hz:g} Hz (tespit asamasi uzatilir)", flush=True)

            def worker(name, fn, ready=None, go=None):
                owned = None
                try:
                    owned = OwnedClient()
                    if ready:
                        ready.set()
                    if go:
                        while not stop.is_set() and not go.wait(0.1):
                            pass
                    if not stop.is_set():
                        fn(owned, "drone1")
                    if not stop.is_set():
                        raise RuntimeError(f"{name} gorev bitmeden sonlandi")
                except Exception as exc:
                    errors.append(f"{name}: {exc}")
                    traceback.print_exc()
                    stop.set()
                finally:
                    if owned:
                        owned.close()

            camera = threading.Thread(target=worker, args=("Kamera", teacher.camera_stream_thread), daemon=True)
            workers.append(camera)
            camera.start()
            print("[Hazirlik] Model ve ilk gecerli tespit bekleniyor; parkur suresi henuz baslamadi.")
            ready_deadline, last_ts, seen = time.monotonic() + 60, 0, 0
            while not stop.is_set() and time.monotonic() < ready_deadline:
                with teacher.detection_lock:
                    d = dict(teacher.latest_detection)
                if (d["timestamp"] > last_ts and d.get("metric_coords") is not None
                        and time.time() - d["timestamp"] < teacher.DETECTION_TIMEOUT):
                    seen += 1
                    last_ts = d["timestamp"]
                if seen >= 3:
                    break
                time.sleep(0.05)
            if seen < 3 or stop.is_set():
                raise RuntimeError("Algi hazir olmadi; hareketli test baslatilmadi")
            if getattr(teacher, "MONO_REQUIRES_STEREO_W", False):
                # OZ-KALIBRASYON FAZI: hedefin gercek boyu bilinmez. Iki drone da
                # baslangic noktasinda dururken stereo W'yi ogrenir; guven kapisi
                # acilmadan parkur (ve mono) baslamaz. Sure summary.json'a yazilir.
                print("[Hibrit] Oz-kalibrasyon: dronelar baslangicta bekliyor, stereo hedef genisligini ogreniyor...",
                      flush=True)
                calib_start = time.monotonic()
                next_info = calib_start + 5
                while not teacher.adaptive_target_width.is_reliable():
                    if stop.is_set() or (run_dir / "STOP").exists():
                        raise RuntimeError("Oz-kalibrasyon sirasinda durduruldu")
                    if time.monotonic() - calib_start > 120:
                        raise RuntimeError("Stereo hedef genisligini 120 s icinde ogrenemedi; "
                                           "mono gercek boy olmadan calistirilmaz, parkur baslatilmadi")
                    if time.monotonic() >= next_info:
                        st = teacher.adaptive_target_width.get_stats()
                        print(f"[Hibrit] ... W ornegi n={st['count']} "
                              f"medyan={st.get('median', float('nan')):.3f} std={st['std']:.3f}", flush=True)
                        next_info += 5
                    time.sleep(0.1)
                outcome["stereo_self_calibration_s"] = time.monotonic() - calib_start
                outcome["stereo_width_at_start_m"] = teacher.adaptive_target_width.get_estimated_width()
                print(f"[Hibrit] Kalibrasyon tamam: {outcome['stereo_self_calibration_s']:.1f} s, "
                      f"W={outcome['stereo_width_at_start_m']:.3f} m (stereo'dan; gercek boy kullanilmadi)",
                      flush=True)
            follower_ready, mission_go = threading.Event(), threading.Event()
            follower = threading.Thread(target=worker, args=("Takipci", teacher.follower_drone_behaviour,
                                       follower_ready, mission_go), daemon=True)
            workers.append(follower)
            follower.start()
            if not follower_ready.wait(8):
                import faulthandler
                faulthandler.dump_traceback(file=sys.__stderr__, all_threads=True)
                raise RuntimeError("Takipci baglantisi hazir olmadi")
        collision_stamps = {v: client.simGetCollisionInfo(vehicle_name=v).time_stamp for v in offsets}
        harici_fov = None
        if harici:
            _m = client.simGetCameraInfo("left_cam", vehicle_name="drone1").proj_mat.matrix
            harici_fov = math.degrees(2 * math.atan(1 / abs(_m[0][1] / _m[3][0])))
            outcome["camera_calibration"] = {"source": "live AirSim projection matrix (harici)", "fov_deg": harici_fov}
        los_home = client.getHomeGeoPoint(vehicle_name="drone1") if route.get("ortam") == "city_sample" else None
        if los_home is not None:                        # ilk gorus hatti sorgusu ~11 s takiliyor (olculdu); gorev saatinden once isit
            _t = time.monotonic()
            client.simTestLineOfSightBetweenPoints(ned_to_geo(los_home, [0, 0, -20]), ned_to_geo(los_home, [1, 0, -20]))
            print(f"[Baslangic][CS] gorus hatti sorgusu isitildi {time.monotonic() - _t:.1f} s", flush=True)
        # TEKRARLANABILIRLIK: gorev basindaki durum kaydi (oz-kalibrasyon beklemesinde kayma olabilir).
        # Esik asimi uyari olarak yazilir; tekrar sacilimi summary.json'dan denetlenir.
        if route.get("route_type") in ("timed_path", "spatial_path"):
            _pts = route["points"] if route["route_type"] == "spatial_path" else route["nodes"]
            _dest = {"drone2": _pts[0]["position"], "drone1": route["follower_start"]}
            _yaws = {"drone2": float(route.get("target_yaw_deg", 0)),
                     "drone1": float(route.get("follower_yaw_deg", route.get("target_yaw_deg", 0)))}
            start_state = {}
            for v, p0 in _dest.items():
                st = client.getMultirotorState(vehicle_name=v).kinematics_estimated
                q = st.orientation
                yaw = math.degrees(math.atan2(2 * (q.w_val * q.z_val + q.x_val * q.y_val),
                                              1 - 2 * (q.y_val * q.y_val + q.z_val * q.z_val)))
                lv = st.linear_velocity
                start_state[v] = {"konum_hatasi_m": round(math.dist(common_position(client, v, offsets), p0), 3),
                                  "hiz_mps": round(math.sqrt(lv.x_val ** 2 + lv.y_val ** 2 + lv.z_val ** 2), 3),
                                  "yaw_hatasi_deg": round((yaw - _yaws[v] + 180) % 360 - 180, 2)}
            outcome["start_state"] = start_state
            bad = {v: s_ for v, s_ in start_state.items() if s_["konum_hatasi_m"] > 0.5 or s_["hiz_mps"] > 0.3
                   or abs(s_["yaw_hatasi_deg"]) > 3}
            outcome["start_state_ok"] = not bad
            print(f"[Baslangic] gorev basi durum: {start_state}{'  UYARI: esik asimi ' + str(list(bad)) if bad else ''}",
                  flush=True)
        started = time.monotonic()
        outcome["mission_start_epoch"] = time.time()   # frame_log / control_log (epoch) <-> telemetri t eslemesi
        if hud:
            hud.guncelle(asama="takip")
        if harici:
            (run_dir / "GOREV_BASLADI").write_text(str(outcome["mission_start_epoch"]), encoding="utf-8")
            print("[Harici] GOREV_BASLADI yazildi; takipci kopruye birakildi", flush=True)
        loop_prev, stall_max = started, 0.0
        if teacher:
            mission_go.set()
        spatial = route.get("route_type") == "spatial_path"
        completion = "son koordinata varis (sure siniri yok)" if spatial else f"sure={route['duration_s']:.1f}s"
        cursor = SpatialCursor(len(route["points"]), route.get("repeat", "once")) if spatial else None
        if spatial and route.get("repeat") == "ping_pong":
            completion = "SUREKLI gidis-donus; Q / Ctrl+C ile durdur"
            print("[Parkur] Donus deneysel: takipci algoritmasi ayni; hedefi donuste yeniden bulmasi garanti degil.")
        print(f"[Parkur] BASLADI: {route_id}, {completion}", flush=True)
        outcome["status"] = "running"
        next_report, next_sample = 0.0, 0.0
        from cs_takip_kaybi import TakipKaybi
        kayip_izle = TakipKaybi() if os.environ.get("CS_TAKIP_KAYBI", "1") != "0" else None   # 02.12: kayip -> kosu biter
        last_node = -1
        waypoint_index = 1 if spatial else 0
        best_remaining, progress_at = math.inf, started
        last_target_yaw, last_label = None, None
        width_learned_at = None
        while not stop.is_set():
            if (run_dir / "STOP").exists():
                outcome["status"] = "user_stopped"
                outcome["completion_reason"] = "stop_file"
                break
            _now = time.monotonic()
            stall_max = max(stall_max, _now - loop_prev); loop_prev = _now
            outcome["timing_stall_max_s"] = round(stall_max, 3)
            elapsed = _now - started
            if not spatial and elapsed >= route["duration_s"]:
                outcome["status"] = "completed"
                break
            p = common_position(client, "drone2", offsets)
            route_type = route.get("route_type", "timed_velocity")
            reference, reference_error = p, 0.0
            if spatial:
                point = route["points"][waypoint_index]
                reference = point["position"]
                active_speed = route.get("survey_speed_mps", route["speed_mps"]) if survey else route["speed_mps"]
                command, remaining, reference_error = waypoint_command(
                    p, route["points"][cursor.previous]["position"], reference, active_speed)
                if remaining <= route["arrival_tolerance_m"]:
                    print(f"[Parkur] {waypoint_index}. koordinata varildi t={elapsed:.1f}s hata={remaining:.2f}m", flush=True)
                    if not cursor.arrive():
                        outcome["status"] = "completed"
                        outcome["completion_reason"] = "final_coordinate_reached"
                        outcome["final_position"] = p
                        outcome["final_error_m"] = remaining
                        break
                    waypoint_index = cursor.goal
                    outcome["completed_legs"] = cursor.legs
                    outcome["completed_round_trips"] = cursor.legs // 2
                    best_remaining, progress_at = math.inf, time.monotonic()
                    continue
                if reference_error > route["max_path_error_m"]:
                    raise RuntimeError(f"Hedef koridordan saptı: {reference_error:.2f}m")
                if remaining < best_remaining - .2:
                    best_remaining, progress_at = remaining, time.monotonic()
                elif time.monotonic()-progress_at > route["stall_timeout_s"]:
                    raise RuntimeError("Hedef ilerlemiyor; basarili bitis degil, guvenlik durusu")
                client.moveByVelocityAsync(*command, duration=.3,
                       yaw_mode=airsim.YawMode(False, math.degrees(math.atan2(command[1], command[0]))),
                       vehicle_name="drone2")
                if waypoint_index != last_node:
                    print(f"[Parkur] Hedef nokta {waypoint_index}: {reference} {point.get('label', '')}", flush=True)
                    last_node = waypoint_index
            elif route_type == "timed_path":
                reference, feedforward = reference_at(route, elapsed)
                reference_error = math.dist(p, reference)
                if reference_error > route.get("max_path_error_m", 4):
                    raise RuntimeError(f"Hedef rota disina cikti: {reference_error:.2f}m")
                command = [v + 0.8 * (r - a) for v, r, a in zip(feedforward, reference, p)]
                magnitude = math.sqrt(sum(x*x for x in command))
                limit = route["speed_limit_mps"]
                if magnitude > limit:
                    command = [v * limit / magnitude for v in command]
                # Cevik parkurlar: hedef yaw'i hiz yonunu izler (gercekci bakis acisi degisimi)
                target_yaw = 0.0
                if route.get("yaw_follows_velocity"):
                    if math.hypot(feedforward[0], feedforward[1]) > 0.3:
                        last_target_yaw = math.degrees(math.atan2(feedforward[1], feedforward[0]))
                    target_yaw = last_target_yaw if last_target_yaw is not None else float(route.get("target_yaw_deg", 0))
                client.moveByVelocityAsync(*command, duration=0.3,
                       yaw_mode=airsim.YawMode(False, target_yaw), vehicle_name="drone2")
                node = max(i for i, n in enumerate(route["nodes"]) if n["t_s"] <= elapsed)
                label = route["nodes"][node].get("label", "")
                if node != last_node and (len(route["nodes"]) < 200 or label != last_label):
                    print(f"[Parkur] t={elapsed:.1f}s bolum={node+1} {label}")
                    last_label = label
                last_node = node
            elif route_type == "waypoints":
                point = route["waypoints"][waypoint_index]
                reference = [point[k]+o for k,o in zip(("x", "y", "z"), offsets["drone2"])]
                reference_error = math.dist(p, reference)
                if waypoint_index != last_node:
                    client.moveToPositionAsync(*local_position(reference, "drone2", offsets),
                           velocity=point["speed_mps"], timeout_sec=max(1, point["end_s"]-elapsed),
                           yaw_mode=airsim.YawMode(False, 0), vehicle_name="drone2")
                    print(f"[Parkur] {waypoint_index+1}. nokta: {reference}")
                    last_node = waypoint_index
                if reference_error <= 0.7:
                    waypoint_index += 1
                    if waypoint_index == len(route["waypoints"]):
                        outcome["status"] = "completed"
                        break
                elif elapsed > point["end_s"]:
                    raise RuntimeError("Koordinat noktasina zamaninda ulasilamadi")
            else:
                from run_parkur import command_at
                c = command_at(route, elapsed)
                client.moveByVelocityBodyFrameAsync(c["vx"], c["vy"], c["vz"], duration=0.3,
                       yaw_mode=airsim.YawMode(False, 0), vehicle_name="drone2")
            if teacher and width_learned_at is None and teacher.adaptive_target_width.is_reliable():
                width_learned_at = elapsed
                outcome["stereo_width_learned_at_s"] = elapsed
                print(f"[Hibrit] Stereo W guven kapisi acildi t={elapsed:.1f}s "
                      f"W={teacher.adaptive_target_width.get_estimated_width():.3f} m; mono devrede", flush=True)
            if elapsed >= next_sample:
                follower_position = common_position(client, "drone1", offsets)
                row = {"t": elapsed, "ref_x": reference[0], "ref_y": reference[1], "ref_z": reference[2],
                       "target_x": p[0], "target_y": p[1], "target_z": p[2],
                       "follower_x": follower_position[0], "follower_y": follower_position[1],
                       "follower_z": follower_position[2], "path_error_m": reference_error,
                       "gap_m": math.dist(p, follower_position),
                       "leg": cursor.legs if cursor else 0,
                       "direction": cursor.direction if cursor else 1,
                       "waypoint_index": waypoint_index}
                if teacher or harici_fov:
                    az, el, follower_yaw = target_bearing_in_follower(client, offsets, p, follower_position)
                    w_px, h_px = outcome.get("camera_resolution") or [None, None]
                    hfov = teacher.CAMERA_FOV if teacher else harici_fov
                    vfov = (math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * h_px / w_px))
                            if w_px and h_px else hfov)
                    row.update(gt_azimuth_deg=az, gt_elevation_deg=el, follower_yaw_deg=follower_yaw,
                               gt_in_fov=abs(az) <= hfov / 2 and abs(el) <= vfov / 2)
                if los_home is not None:                    # uclar 1 m kisaltilir: dron govdeleri isini kesmesin (olculdu)
                    _d = [b - a for a, b in zip(follower_position, p)]; _n = max(1e-9, math.sqrt(sum(x * x for x in _d)))
                    _k = 1.5 if _n > 4.0 else 0.35 * _n   # yakinda da govdeler isini kesmesin
                    row["gorus_acik"] = bool(client.simTestLineOfSightBetweenPoints(
                        ned_to_geo(los_home, [a + x / _n * _k for a, x in zip(follower_position, _d)]),
                        ned_to_geo(los_home, [b - x / _n * _k for b, x in zip(p, _d)])))
                for vehicle in offsets:
                    collision = client.simGetCollisionInfo(vehicle_name=vehicle)
                    if collision.has_collided and collision.time_stamp != collision_stamps[vehicle]:
                        outcome["carpisma"] = {"arac": vehicle, "nesne": collision.object_name, "t_s": round(elapsed, 2),
                                               "hedefle": collision.object_name in ("drone1", "drone2")}
                        raise RuntimeError(f"CARPISMA: {vehicle} / {collision.object_name}")
                if teacher:
                    with teacher.detection_lock:
                        d = dict(teacher.latest_detection)
                    row.update(mode=d["mode"], source=d.get("meas_src"), scale=d.get("scale_s"),
                               glue_inliers=d.get("glue_inliers"), detected=d.get("left_box") is not None,
                               detection_age_s=time.time()-d["timestamp"])
                    if time.time() - d["timestamp"] > 8:
                        raise RuntimeError("Kamera 8 saniyedir yeni kare uretmiyor")
                telemetry.append(row)
                if hud:
                    try:
                        _kb = {k: v for k, v in (kayip_izle._bas.items() if kayip_izle is not None else ()) if v is not None}
                        _kn = min(_kb, key=_kb.get) if _kb else ""
                        hud.guncelle(t=elapsed, mesafe=row["gap_m"], gorus=row.get("gt_in_fov"),
                                     kayip_s=(elapsed - _kb[_kn]) if _kn else 0.0, kayip_neden=_kn)
                    except Exception:
                        pass
                if kayip_izle is not None and "gt_in_fov" in row:
                    _kay = kayip_izle.guncelle(elapsed, bool(row["gt_in_fov"]), row["gap_m"])
                    if _kay:
                        outcome["takip_kaybi"] = _kay
                        raise RuntimeError(f"TAKIP KAYBI: {_kay['neden']} t={_kay['t_s']}s")
                next_sample = elapsed + 0.2
                if elapsed >= next_report:
                    print(f"[Durum] t={elapsed:.1f}s hedef=({p[0]:.1f},{p[1]:.1f},{p[2]:.1f}) "
                          f"takipci_x={follower_position[0]:.1f} mesafe={row['gap_m']:.1f}m "
                          f"rota_hatasi={reference_error:.2f}m")
                    next_report = elapsed + 5
            time.sleep(0.05)
        outcome["elapsed_s"] = time.monotonic() - started
        if outcome["status"] == "running":
            outcome["status"] = "failed" if errors else "user_stopped"
            outcome["completion_reason"] = "worker_error" if errors else "camera_q_or_close"
    except KeyboardInterrupt:
        outcome["status"] = "user_stopped"
        outcome["completion_reason"] = "keyboard_interrupt"
    except Exception as exc:
        outcome["status"] = "failed"
        errors.append(str(exc))
        traceback.print_exc()
    finally:
        if started is not None:
            outcome["elapsed_s"] = time.monotonic() - started
        if hud:
            _h = " ".join(str(e) for e in errors)
            hud.guncelle(asama="sonuc", sonuc=("BAŞARILI" if outcome.get("status") == "completed" and not errors else
                                               "BAŞARISIZ · takip kaybı" if "TAKIP KAYBI" in _h else
                                               "BAŞARISIZ · çarpışma" if "CARPISMA" in _h else "KOŞU GEÇERSİZ / DURDU"))
        cleanup_started = time.monotonic()
        stop.set()
        stopper = None
        if client:
            print("[Kapanis] Fren komutlari gonderiliyor; grafik hazirlanacak.", flush=True)
            try:
                stopper = OwnedClient(timeout_value=3)
                for vehicle in ("drone1", "drone2"):
                    stopper.moveByVelocityAsync(0, 0, 0, .5, vehicle_name=vehicle)
            except Exception as exc:
                errors.append(f"Fren: {exc}")
        for worker_thread in workers:
            # Kamera thread'i kapanista ASL kuyrugunu diske yazar; yuksek FPS'te
            # (seyrek stereo, ~11 olcum/s) bu 8 s'yi asabiliyordu.
            worker_thread.join(timeout=60)
            if worker_thread.is_alive():
                errors.append("Is parcacigi zamaninda kapanmadi")
                outcome["status"] = "failed"
        if stopper:
            # Retain API control, otherwise SimpleFlight may descend after shutdown.
            for vehicle in ("drone1", "drone2"):
                try:
                    # Do not wait for flight-completion futures when the simulator
                    # may be paused. ping confirms transport, not physical motion.
                    stopper.hoverAsync(vehicle_name=vehicle)
                except Exception as exc:
                    errors.append(f"Durdurma {vehicle}: {exc}")
                    break
            stopper.close()
        if client:
            client.close()
        outcome["shutdown_s"] = time.monotonic() - cleanup_started
        print(f"[Kapanis] {outcome['shutdown_s']:.2f}s; sonuclar yaziliyor.", flush=True)
        if profiler:
            profiler.restore()
            profiler.save(run_dir / "pipeline_profile.json")
        if telemetry:
            with (run_dir / "telemetry.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(telemetry[0]))
                writer.writeheader()
                writer.writerows(telemetry)
            outcome["max_path_error_m"] = max(r["path_error_m"] for r in telemetry)
            if teacher:
                outcome["detection_fraction_by_direction"] = {
                    str(direction): sum(bool(r.get("detected")) for r in telemetry if r["direction"] == direction)
                    / sum(r["direction"] == direction for r in telemetry)
                    for direction in {r["direction"] for r in telemetry}}
                fractions = outcome["detection_fraction_by_direction"]
                outcome["tracking_continuity_ok"] = all(value >= 0.5 for value in fractions.values())
                if not outcome["tracking_continuity_ok"]:
                    outcome["tracking_warning"] = (
                        "En az bir ucus yonunde tespit orani %50 altinda; "
                        "RMSE tek basina basarili takip sonucu sayilamaz.")
                    print(f"[Uyari] {outcome['tracking_warning']} Oranlar={fractions}", flush=True)
            for name in ("target", "follower"):
                points = [[r[f"{name}_{axis}"] for axis in "xyz"] for r in telemetry]
                outcome[f"{name}_travel_m"] = sum(math.dist(a,b) for a,b in zip(points, points[1:]))
        if teacher:
            teacher.save_frame_log_csv(str(run_dir / "frame_log.csv"))
            if hasattr(teacher, "save_control_log_csv"):
                teacher.save_control_log_csv(str(run_dir / "control_log.csv"))
            with teacher.distance_data_lock:
                estimates = list(teacher.estimated_distances)
                truths = list(teacher.ground_truth_distances)
                rows = list(teacher.frame_log_rows)
            outcome["measurements"] = len(rows)
            outcome["rmse_excluded_outliers"] = int(getattr(teacher, "rmse_outlier_count", [0])[0])
            outcome["tracking_stats"] = dict(getattr(teacher, "tracking_stats", {}))
            outcome["controller"] = {k: getattr(teacher, k, None) for k in (
                "YAW_CONTROL_MODE", "Z_CONTROL_MODE", "EKF_EGO_YAW_COMPENSATION", "TRACK_COAST_MAX_S",
                "EKF_GATE_CHI2", "STEREO_DISPARITY_ESTIMATOR", "FOLLOWER_FF_MODE", "LQR_Q_INT_XY",
                "STEREO_MATCHER", "FUSION_MODE", "STEREO_DUTY_CYCLE", "TRACK_ASSOC_MODE", "FUSION_ADAPTIVE_R", "FUSION_AR_ALPHA", "FUSION_DELAY_COMP", "GT_AT_IMAGE_TIME", "STEREO_REFRESH_S", "STEREO_BURST_FRAMES", "FUSION_FRAME", "FUSION_DECORR_MONO_LATERAL", "FUSION_GM_BIAS", "FUSION_GM_TAU_S", "FUSION_GM_SIGMA_DEG", "FUSION_NIS_GATE", "FUSION_NIS_GATE_MAX_STREAK", "ZNCC_MODE_LEGACY", "ZNCC_FAR_Z_M", "FUSION_Q_MODEL", "FUSION_Q_PSD", "FUSION_SENSORS", "FUSION_K_RW_SIGMA", "STEREO_DUTY_CYCLE", "STEREO_REFRESH_S", "STEREO_BURST_FRAMES", "STEREO_ASPECT_TRIGGER")}
            width_stats = teacher.adaptive_target_width.get_stats()
            outcome["stereo_learned_width"] = {
                **width_stats, "reliable": teacher.adaptive_target_width.is_reliable(),
                "mono_requires_stereo_width": getattr(teacher, "MONO_REQUIRES_STEREO_W", False),
                "note": "Mono yalniz reliable=True iken olcum uretir; REAL_TARGET_WIDTH kullanilmaz."}
            if getattr(teacher, "ASL_SUMMARY", None):
                outcome["asl"] = teacher.ASL_SUMMARY
            outcome["stereo_measurements"] = sum(r["mode"] == "STEREO" for r in rows)
            if estimates:
                outcome["rmse_m"] = math.sqrt(sum((a-b)**2 for a,b in zip(estimates,truths))/len(estimates))
            # A user-ended continuous run is usable, not a completed finite route.
            outcome["valid_measurement_run"] = run_stopped_cleanly(outcome) and len(rows) >= 10
        else:
            outcome["valid_measurement_run"] = False
        with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(outcome, f, indent=2, ensure_ascii=False)
        print(f"[Sonuc] {outcome['status']} | olcum={outcome.get('measurements', 0)} "
              f"stereo={outcome.get('stereo_measurements', 0)} | {run_dir}")
        if teacher and outcome.get("measurements", 0) >= 2:
            original_save = teacher.plt.savefig
            teacher.plt.savefig = lambda _path, *a, **kw: original_save(str(run_dir / "rmse_comparison_plot.png"), *a, **kw)
            original_show = teacher.plt.show
            def show_result(*args, **kwargs):
                outcome["finish_to_plot_ready_s"] = time.monotonic() - cleanup_started
                plot_path = run_dir / "rmse_comparison_plot.png"
                if plot_path.is_file():
                    outcome["plot"] = str(plot_path)
                outcome["workflow_ok"] = (run_stopped_cleanly(outcome)
                                          and outcome.get("valid_measurement_run", False)
                                          and outcome.get("tracking_continuity_ok", True)
                                          and plot_path.is_file())
                with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
                    json.dump(outcome, f, indent=2, ensure_ascii=False)
                print(f"[Grafik] Bitisten {outcome['finish_to_plot_ready_s']:.2f}s sonra hazir. Dosya: {plot_path}", flush=True)
                # AKADEMIK SONUC PANELI (sonuc_figuru.py): eski grafik dosyasi uyumluluk icin kalir, ekranda panel acilir
                try:
                    from sonuc_figuru import build_figure, load_run
                    teacher.plt.close("all")
                    fr_, te_, su_, ro_ = load_run(str(run_dir))
                    panel = build_figure(fr_, te_, su_, ro_)
                    panel.savefig(str(run_dir / "sonuc_paneli.png"), dpi=300, facecolor="white")
                    panel.savefig(str(run_dir / "sonuc_paneli.pdf"), facecolor="white")
                    outcome["panel"] = str(run_dir / "sonuc_paneli.png")
                    print(f"[Grafik] Akademik sonuc paneli: {run_dir / 'sonuc_paneli.png'} (+ .pdf)", flush=True)
                except Exception as exc:
                    print(f"[Grafik] sonuc paneli olusturulamadi: {exc}", flush=True)
                if not no_plot_show:
                    return original_show(*args, **kwargs)
            teacher.plt.show = show_result
            teacher.PARKUR_RUNTIME_ACTIVE = True   # serbest-ucus paneli ogretmen tarafinda uretilmesin
            try:
                teacher.show_rmse_comparison_plot()
                plot_path = run_dir / "rmse_comparison_plot.png"
                if not plot_path.is_file():
                    raise RuntimeError("Grafik dosyasi olusmadi")
                outcome["plot"] = str(plot_path)
            except Exception as exc:
                print(f"[Grafik] {exc}")
                errors.append(f"Grafik: {exc}")
            outcome["workflow_ok"] = (run_stopped_cleanly(outcome)
                                      and outcome.get("valid_measurement_run", False)
                                      and outcome.get("tracking_continuity_ok", True))
            with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
                json.dump(outcome, f, indent=2, ensure_ascii=False)
        sys.stdout, sys.stderr = stdout, stderr
        log.close()
        try:
            (run_dir / "ACTIVE").unlink()
        except OSError:
            pass
    return 0 if run_stopped_cleanly(outcome) and (survey or harici or outcome.get("valid_measurement_run")) else 1
