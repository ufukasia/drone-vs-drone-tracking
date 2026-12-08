"""Optional wall-clock instrumentation, without changing instructor decisions."""
import functools
import json
import statistics
import threading
import time


class PipelineProfile:
    def __init__(self):
        self.local = threading.local()
        self.frames = []
        self.captures = []  # PIPELINED_CAPTURE: capture ayri thread'de olculur
        self.originals = []

    def patch(self, owner, name, make_wrapper):
        original = getattr(owner, name)
        self.originals.append((owner, name, original))
        setattr(owner, name, make_wrapper(original))

    def timed(self, name):
        def decorate(fn):
            @functools.wraps(fn)
            def wrapped(*args, **kwargs):
                before = time.perf_counter()
                try:
                    return fn(*args, **kwargs)
                finally:
                    row = getattr(self.local, "row", None)
                    if row is None:
                        # Paralel capture: bu thread'de capture yok, satiri burada ac.
                        row = self.local.row = {"cameras": None, "started": before}
                    row[name] = row.get(name, 0) + (time.perf_counter()-before)*1000
            return wrapped
        return decorate

    def install(self, teacher):
        def capture(fn):
            @functools.wraps(fn)
            def wrapped(client, requests, *args, **kwargs):
                start = time.perf_counter()
                row = {"cameras": len(requests), "started": start}
                self.local.row = row
                responses = fn(client, requests, *args, **kwargs)
                row["capture_ms"] = (time.perf_counter()-start)*1000
                row["image_shapes"] = [[r.width, r.height] for r in responses]
                row["bytes"] = sum(len(r.image_data_uint8) for r in responses)
                if getattr(teacher, "PIPELINED_CAPTURE", False):
                    self.captures.append({"cameras": len(requests), "capture_ms": row["capture_ms"]})
                    self.local.row = None
                return responses
            return wrapped

        def finish(fn):
            @functools.wraps(fn)
            def wrapped(*args, **kwargs):
                start = time.perf_counter()
                result = fn(*args, **kwargs)
                row = getattr(self.local, "row", None)
                now = time.perf_counter()
                if row is not None:
                    row["wait_key_ms"] = (now-start)*1000
                    row["frame_ms"] = (now-row.pop("started"))*1000
                    last = getattr(self.local, "last_finish", None)
                    row["period_ms"] = (now-last)*1000 if last is not None else None
                    if row["cameras"] is None:
                        row["cameras"] = 2 if row.get("stereo_ms") else 1
                    self.frames.append(row)
                    self.local.row = None
                self.local.last_finish = now
                return result
            return wrapped

        self.patch(teacher.airsim.MultirotorClient, "simGetImages", capture)
        self.patch(teacher, "perform_object_tracking", self.timed("detection_ms"))
        self.patch(teacher, "glue_match_right_roi", self.timed("stereo_ms"))
        self.patch(teacher, "get_ground_truth_metrics", self.timed("gt_ms"))
        self.patch(teacher.cv2, "imshow", self.timed("display_ms"))
        if getattr(teacher, "DISPLAY_IN_THREAD", False):
            # waitKey ekran thread'inde; kare sonu isleme dongusunun kancasindan olculur.
            self.patch(teacher, "camera_frame_done", finish)
        else:
            self.patch(teacher.cv2, "waitKey", finish)

    def save(self, path):
        groups = {}
        for cameras in (1, 2):
            rows = [r for r in self.frames if r["cameras"] == cameras]
            usable = rows[3:]  # discard first three frames of EACH capture mode
            metrics = {}
            for name in ("period_ms", "frame_ms", "capture_ms", "detection_ms", "stereo_ms",
                         "gt_ms", "display_ms", "wait_key_ms"):
                values = sorted(r[name] for r in usable if r.get(name) is not None)
                if values:
                    metrics[name] = {"mean": statistics.mean(values),
                                     "median": statistics.median(values),
                                     "p90": values[min(len(values)-1, int(.9*len(values)))]}
            groups[str(cameras)] = {"frames": len(rows), "measured_frames": len(usable),
                                    "metrics": metrics}
        for cameras in (1, 2):
            values = sorted(c["capture_ms"] for c in self.captures if c["cameras"] == cameras)[3:]
            if values:
                groups.setdefault("capture_thread", {})[str(cameras)] = {
                    "n": len(values), "median": statistics.median(values), "mean": statistics.mean(values)}
        payload = {"method": "Wall clock around original calls; first 3 frames per mode excluded. "
                   "No CUDA synchronization added. frame_ms ends after waitKey, before loop sleep.",
                   "groups_by_camera_count": groups, "frames": self.frames}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        for count, group in groups.items():
            if count == "capture_thread":
                print("[Profil] capture thread: " + " ".join(
                    f"{c}kamera med={v['median']:.1f}ms n={v['n']}" for c, v in group.items()), flush=True)
                continue
            metrics = group["metrics"]
            if metrics:
                print(f"[Profil] {count} kamera n={group['measured_frames']}: " +
                      " ".join(f"{key}={value['median']:.1f}" for key, value in metrics.items()), flush=True)

    def restore(self):
        for owner, name, original in reversed(self.originals):
            setattr(owner, name, original)
        self.originals.clear()
