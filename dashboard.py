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
    """Return all available run names containing prediction logs."""
    runs = []
    if RUNS_DIR.is_dir():
        for p in RUNS_DIR.rglob("prediction_log.csv"):
            if p.parent.is_dir() and p.parent != RUNS_DIR:
                rel = p.parent.relative_to(RUNS_DIR).as_posix()
                runs.append(rel)
    return sorted(list(set(runs)))


def latest_analytics_run():
    """Return the most recently updated run that contains analytics logs."""
    candidates = [
        path.parent for path in RUNS_DIR.rglob("prediction_log.csv")
        if path.parent.is_dir()
    ] if RUNS_DIR.is_dir() else []
    return max(candidates, key=lambda path: path.stat().st_mtime, default=PREDICT_DIR)


def source_video_for_run(run_dir):
    """Resolve the local input video that produced a named saved run."""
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
    if selected_run and (RUNS_DIR / selected_run).is_dir():
        run_dir = RUNS_DIR / selected_run
    else:
        run_dir = latest_analytics_run()

    run_path = run_dir.relative_to(RUNS_DIR).as_posix() if run_dir.is_relative_to(RUNS_DIR) else "predict"
    source_video = source_video_for_run(run_dir)
    lane_data = load_csv(run_dir / "lane_validation_log.csv")
    prediction_data = load_csv(run_dir / "prediction_log.csv")
    planning_data = load_csv(run_dir / "planning_log.csv")

    # JSON log from logs/
    occlusion_data = load_json(LOGS_DIR / "occlusion_log.json")
    occlusion_audit = evaluate_occlusion_events(occlusion_data) if isinstance(occlusion_data, list) else None

    # ── Tracked-video detection ────────────────────────────────────────
    VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".webm")

    def _find_videos(directory):
        """Return all video files under *directory* (recursive)."""
        if directory and directory.is_dir():
            return [f for f in directory.rglob("*") if f.suffix.lower() in VIDEO_EXTS]
        return []

    # STRICT MATCHING: Only look inside the selected run directory.
    # Do NOT fall back to EXP_DIR or other runs to prevent mixing datasets.
    videos = _find_videos(run_dir)
    
    # Exclude temporary ffmpeg files if any exist
    videos = [v for v in videos if not v.name.startswith("temp_")]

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
        planning_file=f"/runs/{run_path}/planning_log.csv",
        lane_file=f"/runs/{run_path}/lane_validation_log.csv",
        prediction_file=f"/runs/{run_path}/prediction_log.csv",
        occlusion_file="/occlusion-log",
        input_video_path=f"/source-video/{source_video.name}" if source_video.is_file() else None,
    )


@app.route("/video/<path:filename>")
def video(filename):
    return send_from_directory(str(EXP_DIR), filename)

@app.route('/runs/<path:filename>')
def runs_files(filename):
    # Serve run files with explicit MIME type for video files to ensure proper playback
    if filename.lower().endswith('.mp4'):
        return send_from_directory(str(RUNS_DIR), filename, mimetype='video/mp4')
    return send_from_directory(str(RUNS_DIR), filename)


@app.route('/occlusion-log')
def occlusion_log():
    return send_from_directory(str(LOGS_DIR), 'occlusion_log.json', as_attachment=True)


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
