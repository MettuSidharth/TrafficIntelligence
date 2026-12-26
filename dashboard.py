"""
BoxMOT Analytics Dashboard
Run with:  python dashboard.py
Opens at:  http://127.0.0.1:5000
"""

import csv
import json
import os
from pathlib import Path

from flask import Flask, abort, render_template, request, send_from_directory

from eval.evaluate_metrics import evaluate_occlusion_events

# ── Paths (relative to this script) ──────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "boxmot" / "runs"
PREDICT_DIR = RUNS_DIR / "predict"
EXP_DIR = RUNS_DIR / "exp"
LOGS_DIR = BASE_DIR / "logs"
INPUT_VIDEO = BASE_DIR / "traffic.mp4"
EXTERNAL_VIDEOS_DIR = BASE_DIR / "external_videos"

app = Flask(__name__, static_folder='static')


# ── helpers ───────────────────────────────────────────────────────────
def load_csv(filepath):
    """Return a list-of-dicts from a CSV file, or [] if missing."""
    p = Path(filepath)
    if not p.is_file():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_json(filepath):
    """Return parsed JSON (list or dict), or [] if missing."""
    p = Path(filepath)
    if not p.is_file():
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def available_runs():
    """Enumerate only actual analysis runs under the run root."""
    root = RUNS_DIR.resolve()
    paths = set()
    for filename in ("prediction_log.csv", "lane_validation_log.csv",
                     "planning_log.csv", "occlusion_status.json"):
        for artifact in RUNS_DIR.rglob(filename):
            parent = artifact.parent.resolve()
            if parent != root and parent.is_relative_to(root):
                paths.add(parent.relative_to(root).as_posix())
    return sorted(paths)


def latest_analytics_run():
    paths = [RUNS_DIR / name for name in available_runs()]
    return max(paths, key=lambda path: path.stat().st_mtime, default=PREDICT_DIR)


def run_occlusion(run_dir):
    """Never substitute a global log. Missing/partial/invalid data are not zero."""
    manifest = run_dir / "occlusion_status.json"
    log = run_dir / "occlusion_log.json"
    if not manifest.is_file():
        return [], None, "No run-scoped occlusion evidence. Re-run tracking to measure events."
    try:
        meta = load_json(manifest)
        if not isinstance(meta, dict):
            raise ValueError("Invalid manifest")
        status = meta.get("status")
        if status != "complete":
            return [], None, f"Occlusion evidence unavailable: run status {status or 'unknown'}."
        events = load_json(log)
        if not log.is_file() or not isinstance(events, list) or len(events) != meta.get("event_count"):
            raise ValueError("Missing or mismatched event file")
        if any(not isinstance(e, dict) or type(e.get("frame")) is not int
               or type(e.get("track_id")) is not int
               or e.get("status") not in {"occluded", "reappeared", "expired"}
               for e in events):
            raise ValueError("Invalid event row")
        return events, evaluate_occlusion_events(events), None
    except (OSError, ValueError, TypeError):
        return [], None, "Occlusion evidence is invalid or incomplete for this run."


def source_video_for_run(run_dir):
    """Resolve the local input video that produced a named saved run."""
    try:
        meta = load_json(run_dir / "occlusion_status.json")
        name = meta.get("source") if isinstance(meta, dict) else None
        if name:
            for video in (INPUT_VIDEO, *EXTERNAL_VIDEOS_DIR.glob("*.mp4")):
                if video.is_file() and video.name == name:
                    return video
            return None
    except (OSError, ValueError, TypeError):
        return None
    run_name = run_dir.name
    
    # 1. Exact deterministic mappings
    if run_name == "predict":
        return INPUT_VIDEO
    
    # 2. Map highway_traffic_X variants
    # E.g., 'highway_traffic_1' -> 'highway_traffic-1.mp4'
    # 'highway_traffic_2_run' -> 'highway_traffic-2.mp4'
    if "highway_traffic_1" in run_name:
        video = EXTERNAL_VIDEOS_DIR / "highway_traffic-1.mp4"
        if video.is_file():
            return video
            
    if "highway_traffic_2" in run_name:
        video = EXTERNAL_VIDEOS_DIR / "highway_traffic-2.mp4"
        if video.is_file():
            return video

    # 3. If no deterministic match is found, return None!
    # DO NOT fall back to traffic.mp4.
    return None


# ── routes ────────────────────────────────────────────────────────────
@app.route("/")
def index():
    all_runs = available_runs()
    selected_run = request.args.get("run")
    if selected_run:
        if selected_run not in all_runs:
            abort(404)
        run_dir = RUNS_DIR / selected_run
    else:
        run_dir = latest_analytics_run()

    run_path = run_dir.relative_to(RUNS_DIR).as_posix() if run_dir.is_relative_to(RUNS_DIR) else "predict"
    source_video = source_video_for_run(run_dir)
    lane_data = load_csv(run_dir / "lane_validation_log.csv")
    prediction_data = load_csv(run_dir / "prediction_log.csv")
    planning_data = load_csv(run_dir / "planning_log.csv")

    occlusion_data, occlusion_audit, occlusion_status = run_occlusion(run_dir)

    # A nested analytics run is independent, even when its parent also has
    # logs. Only scan this run's media, excluding all known child-run trees.
    run_root = run_dir.resolve()
    child_runs = [(RUNS_DIR / name).resolve() for name in all_runs
                  if name != run_path and (RUNS_DIR / name).resolve().is_relative_to(run_root)]
    video_exts = {".mp4", ".avi", ".mkv", ".webm"}
    videos = []
    if run_dir.is_dir():
        for artifact in run_dir.rglob("*"):
            if (artifact.suffix.lower() not in video_exts
                    or artifact.name.startswith("temp_") or not artifact.is_file()):
                continue
            resolved = artifact.resolve()
            if not resolved.is_relative_to(run_root):
                continue
            if any(resolved.is_relative_to(child) or artifact.absolute().is_relative_to(child)
                   for child in child_runs):
                continue
            videos.append(artifact)

    selected_video = max(videos, key=lambda f: f.stat().st_mtime) if videos else None
    video_file = selected_video.name if selected_video else None

    # Build video_path from the video's actual location relative to RUNS_DIR.
    video_path = None
    if selected_video:
        if selected_video.is_relative_to(RUNS_DIR):
            video_path = "/runs/" + selected_video.relative_to(RUNS_DIR).as_posix()
        else:
            video_path = "/video/" + selected_video.name

    # ── Detailed debug logging ────────────────────────────────────────
    print("[RUN VIDEO DEBUG]")
    print(f"Selected run:          {run_path}")
    print(f"Source video:          {source_video}")
    print(f"Source video exists:   {source_video.is_file() if source_video else False}")
    print(f"Tracked video:         {selected_video}")
    print(f"Tracked video exists:  {selected_video.is_file() if selected_video else False}")
    print(f"Source filename:       {source_video.name if source_video else 'None'}")
    print(f"Tracked filename:      {video_file}")
    print("END DEBUG")
    
    return render_template(
        "dashboard.html",
        lane_data=lane_data,
        prediction_data=prediction_data,
        planning_data=planning_data,
        occlusion_data=occlusion_data,
        video_file=video_file,
        video_path=video_path,
        run_name=run_path,
        all_runs=all_runs,
        lane_count=len(lane_data),
        prediction_count=len(prediction_data),
        planning_count=len(planning_data),
        occlusion_count=len(occlusion_data),
        occlusion_audit=occlusion_audit,
        occlusion_status=occlusion_status,
        row_preview_limit=250,
        planning_file=f"/runs/{run_path}/planning_log.csv",
        lane_file=f"/runs/{run_path}/lane_validation_log.csv",
        prediction_file=f"/runs/{run_path}/prediction_log.csv",
        occlusion_file=f"/runs/{run_path}/occlusion_log.json" if occlusion_audit is not None else None,
        input_video_path=f"/source-video/{source_video.name}" if source_video and source_video.is_file() else None,
    )


@app.route("/video/<path:filename>")
def video(filename):
    return send_from_directory(str(EXP_DIR), filename)

@app.route('/runs/<path:filename>')
def runs_files(filename):
    # Resolve symlinks as well as traversal before serving local run files.
    if not (RUNS_DIR / filename).resolve().is_relative_to(RUNS_DIR.resolve()):
        abort(404)
    # Serve run files with explicit MIME type for video files to ensure proper playback
    if filename.lower().endswith('.mp4'):
        return send_from_directory(str(RUNS_DIR), filename, mimetype='video/mp4')
    return send_from_directory(str(RUNS_DIR), filename)


@app.route('/source-video/<filename>')
def source_video(filename):
    allowed = [INPUT_VIDEO, *EXTERNAL_VIDEOS_DIR.glob("*.mp4")]
    for video in allowed:
        if video.is_file() and video.name == filename:
            return send_from_directory(str(video.parent), video.name)
    abort(404)

if __name__ == "__main__":
    print(f"\n[*] Predict logs : {PREDICT_DIR}")
    print(f"[*] Occlusion log: {LOGS_DIR / 'occlusion_log.json'}")
    print(f"[*] Tracked video: {EXP_DIR}\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
