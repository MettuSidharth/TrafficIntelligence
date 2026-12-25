"""Fair, detector-fixed tracking replay. Each adapter sees identical frame bytes
and detection arrays. Timings exclude decoding, detector and visualization.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

# Keep CPU comparisons bounded and repeatable.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import cv2
import numpy as np

TRACKERS = ("ocsort", "bytetrack", "deepsort")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cache(path):
    """Strict provenance checks: all frames present, same sequence and detector."""
    cache = json.loads(Path(path).read_text(encoding="utf-8"))
    if cache.get("source_kind") not in {"synthetic", "development", "held-out"}:
        raise ValueError("Explicit source_kind required")
    if not isinstance(cache.get("detector"), dict) or not cache["detector"].get("name"):
        raise ValueError("Detector provenance required")
    frames = cache.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Missing cache frames")
    names = set()
    for i, f in enumerate(frames, 1):
        name = f["name"]
        if (f["index"] != i or not isinstance(name, str) or not name
                or name in (".", "..") or "/" in name or "\\" in name or name in names):
            raise ValueError("Frame names must be unique, ordered and local basenames")
        names.add(f["name"])
        if not re.fullmatch(r"[0-9a-f]{64}", f["sha256"]):
            raise ValueError("Frame checksum required")
        w, h = f["width"], f["height"]
        if type(w) is not int or type(h) is not int or w < 1 or h < 1:
            raise ValueError("Invalid frame size")
        rows = np.asarray(f["detections"], dtype=float)
        if rows.size:
            if rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all():
                raise ValueError("Detections must be Nx6 finite xyxy,confidence,class")
            if np.any(rows[:, 2:4] <= rows[:, :2]) or np.any(rows[:, :4] < 0):
                raise ValueError("Invalid detection box")
            if np.any(rows[:, 2] > w) or np.any(rows[:, 3] > h):
                raise ValueError("Detection outside image")
            if np.any((rows[:, 4] < 0) | (rows[:, 4] > 1)) or np.any(rows[:, 5] % 1):
                raise ValueError("Invalid confidence/class")
    return cache


def iter_frames(cache, image_dir):
    for f in cache["frames"]:
        path = Path(image_dir) / f["name"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != f["sha256"]:
            raise ValueError(f"Frame checksum mismatch: {f['name']}")
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (f["height"], f["width"]):
            raise ValueError(f"Frame decode/size mismatch: {f['name']}")
        yield f["index"], img, np.asarray(f["detections"], dtype=np.float32).reshape(-1, 6)


class BoxMOTAdapter:
    """Use the project's actual vendored BoxMOT tracker and defaults."""
    def __init__(self, name, fps):
        import sys
        import yaml
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "boxmot"))
        from boxmot.trackers.tracker_zoo import create_tracker, get_tracker_config
        config = get_tracker_config(name)
        params = {k: v["default"] for k, v in yaml.safe_load(config.read_text()).items()}
        # ByteTrack expresses its track buffer relative to 30 FPS.
        if name == "bytetrack" and "frame_rate" in params:
            params["frame_rate"] = fps
        self.impl = create_tracker(name, device="cpu", half=False, per_class=False,
                                   evolve_param_dict=params)
        self.config = {"implementation": f"vendored BoxMOT {name}",
                       "config_sha256": sha256(config), "parameters": params}

    def update(self, dets, frame):
        rows = self.impl.update(dets.copy(), frame.copy())
        return [(int(t[4]), *map(float, t[:4]), float(t[5])) for t in rows]


class DeepSORTAdapter:
    """Explicit DeepSORT implementation using packaged MobileNetV2 ReID."""
    def __init__(self, fps):
        from deep_sort_realtime.deepsort_tracker import DeepSort
        import torch
        self.torch = torch
        self.config = {"implementation": "deep-sort-realtime 1.3.2 / MobileNetV2",
                       "input_confidence": .6, "max_age": 30, "n_init": 3, "max_iou_distance": .7,
                       "max_cosine_distance": .2, "nn_budget": 100, "nms_max_overlap": 1.0}
        opts = {k: v for k, v in self.config.items() if k not in {"implementation","input_confidence"}}
        with torch.inference_mode():
            self.impl = DeepSort(**opts, embedder="mobilenet", embedder_gpu=False,
                                 half=False, bgr=True)

    def update(self, dets, frame):
        inputs = [([float(x1), float(y1), float(x2-x1), float(y2-y1)], float(c), int(cls))
                  for x1,y1,x2,y2,c,cls in dets if c >= self.config["input_confidence"]]
        with self.torch.inference_mode():
            tracks = self.impl.update_tracks(inputs, frame=frame.copy())
        result = []
        for t in tracks:
            if not t.is_confirmed() or t.time_since_update != 0:
                continue
            box = t.to_ltrb()
            result.append((int(t.track_id), *map(float, box),
                           float(t.det_conf if t.det_conf is not None else -1)))
        return result


def new_adapter(name, fps):
    return DeepSORTAdapter(fps) if name == "deepsort" else BoxMOTAdapter(name, fps)


def replay(cache, image_dir, adapter, output):
    rows, times = [], []
    for idx, img, dets in iter_frames(cache, image_dir):
        start = time.perf_counter()
        tracks = adapter.update(dets, img)
        times.append(time.perf_counter() - start)
        seen = set()
        for ident,x1,y1,x2,y2,confidence in tracks:
            # Clip estimated boxes against the same image ROI boundary.
            h,w = img.shape[:2]
            x1,x2 = np.clip([x1,x2],0,w); y1,y2 = np.clip([y1,y2],0,h)
            if ident < 1 or ident in seen or not np.isfinite([x1,y1,x2,y2,confidence]).all() or x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid tracker output in frame {idx}, id {ident}")
            seen.add(ident)
            rows.append(f"{idx},{ident},{x1:.4f},{y1:.4f},{x2-x1:.4f},{y2-y1:.4f},{confidence:.6f},-1,-1,-1")
    output = Path(output)
    output.write_text("\n".join(rows)+("\n" if rows else ""), encoding="utf-8")
    return {"frames": len(times), "tracks_rows": len(rows), "output_sha256": sha256(output),
            "tracker_only_fps": len(times)/sum(times),
            "median_update_ms": float(np.median(times)*1000),
            "p95_update_ms": float(np.percentile(times,95)*1000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trackers", nargs="+", choices=TRACKERS, default=list(TRACKERS))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeats required")
    cache = load_cache(args.cache)
    fps = float(cache["fps"])
    if not np.isfinite(fps) or fps <= 0: parser.error("positive source fps required")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    try:
        import torch
        torch.set_num_threads(2)
    except ImportError:
        pass
    report = {"source_kind": cache["source_kind"], "detector": cache["detector"],
              "cache_sha256": sha256(args.cache), "frames": len(cache["frames"]),
              "source_fps": fps, "platform": platform.platform(), "cpu_threads": 2,
              "timing_scope": "tracker update including appearance embedding; excludes I/O/detector; 1 discarded warm-up sequence",
              "repeats": args.repeats, "trackers": {}}
    for name in args.trackers:
        try:
            adapter = new_adapter(name, fps)
            replay(cache,args.images,adapter,args.output/f"{name}.warmup.txt")
            data=[]
            for i in range(args.repeats):
                adapter = new_adapter(name, fps)
                result = replay(cache,args.images,adapter,args.output/f"{name}.{i+1}.txt")
                data.append(result)
            report["trackers"][name] = {"status":"complete","config":adapter.config,
               "runs":data,"median_fps":float(np.median([r["tracker_only_fps"] for r in data]))}
        except Exception as exc:
            report["trackers"][name]={"status":"failed","error":f"{type(exc).__name__}: {exc}"}
    (args.output/"replay_report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    if any(v["status"]!="complete" for v in report["trackers"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
