# -*- coding: utf-8 -*-
"""parkurlar.json rotasini 8 Eylul drone vs drone.py sisteminde calistirir.

Hocanin detection, tracking, stereo ve metrik kodlarina dokunulmaz.
Ayri calistirici RPC thread sahipligini, ortak koordinatlari, parkuru ve
canli kamera kalibrasyonu gibi calisma zamani ayarlarini yonetir.
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent  # parkur_sistemi/ (bu dosyanin kendi klasoru)
ROOT = SCRIPT_DIR.parent  # proje koku
ROUTES_FILE = ROOT / "parkurlar.json"
SCENARIOS_FILE = ROOT / "test_scenarios.json"
AGILE_FILE = ROOT / "agile_scenarios.json"   # parkur_sistemi/agile_routes.py ile uretilir
CS_FILE = ROOT / "cs_parkurlar.json"         # City Sample parkurlari: parkur_sistemi/cs_parkur_tasarim.py ile uretilir
CS2_FILE = ROOT / "cs_parkurlar_v2.json"     # City Sample degerlendirme seti v2 (D1-D10 x L1-L4 x 5 tekrar): cs_parkur_v2.py
FAST_MSGPACK_VENV_PYTHON = (ROOT / ".venv-msgpack" / "Scripts" / "python.exe" if os.name == "nt"
                            else ROOT / ".venv-msgpack" / "bin" / "python")
EPSILON = 1e-9


FAST_MSGPACK_CHECK = ("import msgpack, airsim; "
                      "assert msgpack.Unpacker.__module__.startswith('msgpack._cmsgpack')")


def _fast_venv_error():
    """Ortam saglamsa None, degilse hata metnini dondurur."""
    if not FAST_MSGPACK_VENV_PYTHON.is_file():
        return "venv yok"
    try:
        proc = subprocess.run([str(FAST_MSGPACK_VENV_PYTHON), "-c", FAST_MSGPACK_CHECK],
                              capture_output=True, text=True, errors="replace", timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc)
    return None if proc.returncode == 0 else (proc.stderr.strip().splitlines() or ["?"])[-1]


def ensure_fast_msgpack_venv():
    """.venv-msgpack yoksa ya da baska bilgisayardan kopyalanmis/bozuksa, su an
    calisan Python'dan (torch, airsim... bunda kurulu) otomatik olusturur.
    Global paketlere dokunmaz; venv'e yalniz msgpack==1.1.1 kurulur
    (once parkur_sistemi/wheels icinden cevrimdisi, olmazsa internetten)."""
    if _fast_venv_error() is None:
        return
    import shutil
    venv_dir = FAST_MSGPACK_VENV_PYTHON.parent.parent
    print(f"[Kurulum] Hizli MessagePack ortami hazirlaniyor: {venv_dir} (bir kez, ~1 dk)", flush=True)
    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)], check=True)
    pip = [str(FAST_MSGPACK_VENV_PYTHON), "-m", "pip", "install", "--disable-pip-version-check",
           "--only-binary=:all:", "--no-deps", "msgpack==1.1.1"]
    if subprocess.run(pip + ["--no-index", "--find-links", str(SCRIPT_DIR / "wheels")]).returncode != 0:
        subprocess.run(pip, check=True)
    error = _fast_venv_error()
    if error is not None:
        raise SystemExit(
            f"Hizli MessagePack ortami dogrulanamadi: {venv_dir}\n"
            f"Hata: {error}\n"
            f"Kullanilan Python: {sys.executable}\n"
            "Bu Python'da 'airsim' ve 'msgpack-rpc-python' kurulu olmali "
            "(bkz. parkur_dokumantasyon/KURULUM_VE_TEST_REHBERI.md, Bolum 2.1). "
            "'DLL load failed' hatasinda klasor yolu cok uzun olabilir (Windows 260 karakter siniri).")
    print("[Kurulum] Hizli MessagePack ortami hazir.", flush=True)


def _reexec_with_fast_msgpack_if_requested():
    """--fast-msgpack: kendini .venv-msgpack Python'u ile (C hizlandirmali
    msgpack) yeniden calistirir. Bayrak verilmezse davranis TAMAMEN eskisi
    gibidir (varsayilan Python, pure-Python msgpack) -- istediginiz an
    bayragi kaldirip eski yola donebilirsiniz."""
    if "--fast-msgpack" not in sys.argv:
        return
    if os.environ.get("_FAST_MSGPACK_ACTIVE") == "1":
        return  # msgpack_fast.py uzerinden zaten yeniden calistirildik
    ensure_fast_msgpack_venv()
    forwarded_args = [a for a in sys.argv[1:] if a != "--fast-msgpack"]
    env = dict(os.environ, _FAST_MSGPACK_ACTIVE="1")
    proc = subprocess.run(
        [str(FAST_MSGPACK_VENV_PYTHON), str(SCRIPT_DIR / "msgpack_fast.py"), str(SCRIPT_DIR / "run_parkur.py")]
        + forwarded_args,
        env=env)
    raise SystemExit(proc.returncode)


def _number(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} sayi olmali")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{field} sonlu olmali")
    return value


def _validate_segments(segments, end_s, field):
    if not isinstance(segments, list) or not segments:
        raise ValueError(f"{field} bos olamaz")
    last_end = 0.0
    for index, segment in enumerate(segments):
        begin = _number(segment["start_s"], f"{field}[{index}].start_s")
        finish = _number(segment["end_s"], f"{field}[{index}].end_s")
        if abs(begin - last_end) > EPSILON or finish <= begin:
            raise ValueError(f"{field}[{index}] zaman araligi bosluklu/cakisik")
        for axis in ("vx", "vy", "vz"):
            _number(segment[axis], f"{field}[{index}].{axis}")
        if not isinstance(segment["label"], str) or not segment["label"]:
            raise ValueError(f"{field}[{index}].label bos olamaz")
        last_end = finish
    if abs(last_end - end_s) > EPSILON:
        raise ValueError(f"{field} {end_s} saniyeyi tamamen kapsamali")


def validate_route(name, route):
    if route.get("route_type") == "spatial_path":
        from parkur_runtime import validate_spatial_path
        validate_spatial_path(route)
        return
    if route.get("route_type") == "timed_path":
        from parkur_runtime import validate_timed_path
        validate_timed_path(route)
        return
    duration = _number(route["duration_s"], f"{name}.duration_s")
    route_type = route.get("route_type", "timed_velocity")
    if duration <= 0:
        raise ValueError(f"{name}: gecersiz sure")
    if route_type == "waypoints":
        waypoints = route["waypoints"]
        if not isinstance(waypoints, list) or not waypoints:
            raise ValueError(f"{name}.waypoints bos olamaz")
        last_end = 0.0
        for index, point in enumerate(waypoints):
            end = _number(point["end_s"], f"{name}.waypoints[{index}].end_s")
            if end <= last_end or end > duration:
                raise ValueError(f"{name}.waypoints[{index}] zaman sirasi gecersiz")
            for field in ("x", "y", "z", "speed_mps"):
                _number(point[field], f"{name}.waypoints[{index}].{field}")
            if point["speed_mps"] <= 0 or point["z"] >= 0:
                raise ValueError(f"{name}.waypoints[{index}] hiz/irtifa gecersiz")
            last_end = end
        if abs(last_end - duration) > EPSILON:
            raise ValueError(f"{name}.waypoints gorev suresini kapsamali")
    elif route_type == "timed_velocity":
        cycle = _number(route["cycle_s"], f"{name}.cycle_s")
        if cycle <= 0 or (not route["repeat_cycle"] and abs(duration - cycle) > EPSILON):
            raise ValueError(f"{name}: gecersiz sure/dongu")
        _validate_segments(route["segments"], cycle, f"{name}.segments")
        overrides = route.get("overrides", [])
        last_end = 0.0
        for index, item in enumerate(overrides):
            begin = _number(item["start_s"], f"{name}.overrides[{index}].start_s")
            finish = _number(item["end_s"], f"{name}.overrides[{index}].end_s")
            if begin < last_end or finish <= begin or finish > duration:
                raise ValueError(f"{name}.overrides[{index}] zaman araligi gecersiz")
            for axis in ("vx", "vy", "vz"):
                _number(item[axis], f"{name}.overrides[{index}].{axis}")
            last_end = finish
    else:
        raise ValueError(f"{name}: bilinmeyen route_type={route_type}")

    # Eski parkur dosyalarinin baslangic alanlarini da dogrula.
    start = route["start"]
    target_position = start["target_position_ned_m"]
    if not isinstance(target_position, list) or len(target_position) != 3:
        raise ValueError(f"{name}: hedef baslangici 3 koordinat olmali")
    for index, value in enumerate(target_position):
        _number(value, f"{name}.target_position_ned_m[{index}]")
    if route_type == "timed_velocity" and target_position != [0.0, 0.0, 0.0]:
        raise ValueError(f"{name}: sure-hiz rotasi hedef baslangici (0,0,0) bekliyor")
    if route_type == "waypoints":
        follower_position = start["follower_position_ned_m"]
        if not isinstance(follower_position, list) or len(follower_position) != 3:
            raise ValueError(f"{name}: takipci baslangici 3 koordinat olmali")
        for index, value in enumerate(follower_position):
            _number(value, f"{name}.follower_position_ned_m[{index}]")
    if _number(start["target_yaw_deg"], f"{name}.target_yaw_deg") != 0.0:
        raise ValueError(f"{name}: bu calistirici baslangic yaw=0 bekliyor")
    if _number(start["follower_initial_gap_extra_m"], f"{name}.gap") != 2.0:
        raise ValueError(f"{name}: hocanin kalkis kodu ekstra 2 m bosluk kullaniyor")
    safe = _number(start["safe_distance_m"], f"{name}.safe_distance_m")
    target_alt = _number(start["target_altitude_ned_m"], f"{name}.target_altitude_ned_m")
    follower_alt = _number(start["follower_altitude_ned_m"], f"{name}.follower_altitude_ned_m")
    if safe <= 0 or target_alt >= 0 or follower_alt >= 0:
        raise ValueError(f"{name}: baslangic mesafesi/irtifasi gecersiz")


def load_routes():
    with ROUTES_FILE.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if data.get("schema_version") != 1:
        raise ValueError("parkurlar.json schema_version=1 olmali")
    routes = data["parkurlar"]
    if SCENARIOS_FILE.is_file():
        with SCENARIOS_FILE.open("r", encoding="utf-8") as stream:
            suite = json.load(stream)
        if suite.get("schema_version") != 1:
            raise ValueError("test_scenarios.json schema_version=1 olmali")
        defaults = suite["scenario_defaults"]
        for name, specific in suite["scenarios"].items():
            if name in routes:
                raise ValueError(f"Tekrarlanan parkur ID: {name}")
            route = copy.deepcopy(defaults)
            route.update(copy.deepcopy(specific))
            if "local_points" in route:
                yaw = math.radians(route["target_yaw_deg"])
                forward = (math.cos(yaw), math.sin(yaw))
                right = (-math.sin(yaw), math.cos(yaw))
                start = route["start_position"]
                route["points"] = []
                for node in route["local_points"]:
                    along, lateral, vertical = node["offset"]
                    route["points"].append({
                        "position": [start[0] + along*forward[0] + lateral*right[0],
                                     start[1] + along*forward[1] + lateral*right[1],
                                     start[2] + vertical],
                        "label": node["label"]})
                gap = route["initial_gap_m"]
                lateral = route.get("follower_lateral_m", 0)
                route["follower_start"] = [
                    start[0] - gap*forward[0] + lateral*right[0],
                    start[1] - gap*forward[1] + lateral*right[1],
                    start[2] + route.get("follower_vertical_offset_m", -1)]
            routes[name] = route
    if AGILE_FILE.is_file():
        with AGILE_FILE.open("r", encoding="utf-8") as stream:
            agile = json.load(stream)
        for name, route in agile["parkurlar"].items():
            if name in routes:
                raise ValueError(f"Tekrarlanan parkur ID: {name}")
            routes[name] = route
    for cs_file in (CS_FILE, CS2_FILE, ROOT / "cs_parkurlar_bc.json"):   # 07.12: ikinci harita (Big City) seti bc2_*
        if not cs_file.is_file():
            continue
        with cs_file.open("r", encoding="utf-8") as stream:
            cs = json.load(stream)
        for name, route in cs["parkurlar"].items():
            if name in routes:
                raise ValueError(f"Tekrarlanan parkur ID: {name}")
            routes[name] = route
    for name, route in routes.items():
        try:
            validate_route(name, route)
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return routes


def command_at(route, elapsed):
    """Once mutlak zamanli override, sonra dongu icindeki segment secilir."""
    for item in route.get("overrides", []):
        if item["start_s"] <= elapsed < item["end_s"]:
            return item
    phase = elapsed % route["cycle_s"] if route["repeat_cycle"] else elapsed
    for item in route["segments"]:
        if item["start_s"] <= phase < item["end_s"]:
            return item
    raise ValueError(f"t={elapsed:.3f} icin parkur komutu bulunamadi")




def main():
    _reexec_with_fast_msgpack_if_requested()

    parser = argparse.ArgumentParser(description="JSON tabanli Unreal hedef parkuru")
    parser.add_argument("--parkur", default="koordinat_01", help="parkurlar.json icindeki ID")
    parser.add_argument("--list", action="store_true", help="parkurlari listele; Unreal gerekmez")
    parser.add_argument("--check", action="store_true", help="JSON'u dogrula; Unreal gerekmez")
    parser.add_argument("--survey", action="store_true", help="Yalniz hedef rotasini carpisma acisindan dene")
    parser.add_argument("--harici-takipci", action="store_true", help="Takipciyi disaridaki rakip planlayici (kopru) surer; takip kodu yuklenmez")
    parser.add_argument("--no-plot-show", action="store_true", help="Grafigi kaydet, grafik penceresinde bekleme")
    parser.add_argument("--profile", action="store_true", help="Algoritmayi degistirmeden asama surelerini olc")
    parser.add_argument("--no-asl", action="store_true",
                        help="EuRoC/ASL formatinda stereo+GT kaydini kapat (varsayilan: acik, <kosu>/asl/mav0)")
    parser.add_argument("--fast-msgpack", action="store_true",
                        help="C hizlandirmali msgpack ile calistir (.venv-msgpack Python'una "
                             "kendini yeniden calistirir); FPS darbogazini azaltir. "
                             "Bayragi kaldirin: eski (varsayilan Python, pure-Python msgpack) "
                             "davranisa donersiniz.")
    args = parser.parse_args()

    routes = load_routes()
    if args.list:
        for name, route in routes.items():
            duration = f"{route['duration_s']:.0f} sn" if "duration_s" in route else ("surekli gidis-donus" if route.get("repeat") == "ping_pong" else "koordinatta bitis")
            print(f"{name}: {duration} - {route['description']}")
        return 0
    if args.parkur not in routes:
        parser.error(f"Bilinmeyen parkur: {args.parkur}. Secenekler: {', '.join(routes)}")
    route = routes[args.parkur]
    if args.check:
        if route.get("route_type") == "spatial_path":
            end = "Q / Ctrl+C ile bitis, surekli gidis-donus" if route.get("repeat") == "ping_pong" else "son koordinata varinca bitis"
            print(f"[OK] {args.parkur}: sure siniri yok; {end}; tolerans={route['arrival_tolerance_m']}m")
            print(f"  takipci baslangic: {route['follower_start']} "
                  f"yaw={route.get('follower_yaw_deg', 0.0):g}")
            for i, point in enumerate(route["points"]):
                print(f"  nokta {i}: {point['position']} {point.get('label', '')}")
        elif route.get("route_type") == "timed_path":
            print(f"[OK] {args.parkur}: tam {route['duration_s']:.0f} sn, ortak harita NED koordinatlari")
            print(f"  takipci baslangic: {route['follower_start']}")
            for node in route["nodes"]:
                print(f"  t={node['t_s']:>5.1f}s: {node['position']} {node.get('label', '')}")
        elif route.get("route_type") == "waypoints":
            print(f"[OK] {args.parkur}: {len(route['waypoints'])} nokta, "
                  f"azami {route['duration_s']:.0f} sn (erken varista bekleme yok)")
            print(f"  hedef baslangic: {route['start']['target_position_ned_m']}")
            print(f"  takipci baslangic: {route['start']['follower_position_ned_m']}")
            for point in route["waypoints"]:
                print(f"  {point['end_s']:>5.1f}s: "
                      f"({point['x']:+.1f}, {point['y']:+.1f}, {point['z']:+.1f}) "
                      f"{point['speed_mps']:.1f}m/s {point['label']}")
        else:
            print(f"[OK] {args.parkur}: {len(route['segments'])} bolum, {route['duration_s']:.0f} sn")
            for item in route["segments"]:
                print(f"  {item['start_s']:>5.1f}-{item['end_s']:>5.1f}s  "
                      f"vx={item['vx']:+.1f} vy={item['vy']:+.1f} vz={item['vz']:+.1f}  {item['label']}")
            for item in route.get("overrides", []):
                print(f"  override {item['start_s']:.1f}-{item['end_s']:.1f}s: {item['label']}")
        return 0

    if not (ROOT / "drone vs drone.py").is_file():
        raise SystemExit(
            f"'drone vs drone.py' bulunamadi: {ROOT}\n"
            "Parkur dosyalari yanlis klasore cikarilmis. Zip icerigi dogrudan WindowsNoEditor "
            "klasorune cikarilmali; parkur_sistemi klasoru 'drone vs drone.py' ile ayni yerde olmali.")
    os.chdir(ROOT)
    from parkur_runtime import execute
    return execute(ROOT, args.parkur, route, survey=args.survey, harici=args.harici_takipci, no_plot_show=args.no_plot_show,
                   profile=args.profile, asl=not args.no_asl)



if __name__ == "__main__":
    raise SystemExit(main())
