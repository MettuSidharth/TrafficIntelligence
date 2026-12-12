"""
BoxMOT Analytics Dashboard
Run with:  python dashboard.py
Opens at:  http://127.0.0.1:5000
"""

import csv
import json
from pathlib import Path

from flask import Flask, abort, render_template, request, send_from_directory, url_for

from eval.evaluate_metrics import evaluate_occlusion_events

# ── Paths (relative to this script) ──────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "boxmot" / "runs"
EXP_DIR = RUNS_DIR / "exp"
INPUT_VIDEO = BASE_DIR / "traffic.mp4"
EXTERNAL_VIDEOS_DIR = BASE_DIR / "external_videos"

app = Flask(__name__, static_folder='static')


# ── helpers ───────────────────────────────────────────────────────────
def read_log(path, reader):
    """Return rows and a user-facing state without hiding corrupt data."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = reader(handle)
    except FileNotFoundError:
        return [], "missing"
    except (OSError, ValueError, csv.Error):
        app.logger.warning("Unable to read %s", path, exc_info=True)
        return [], "unreadable"
    return rows, "ready" if rows else "empty"


def csv_rows(handle):
    reader = csv.DictReader(handle, strict=True)
    fields = reader.fieldnames
    if fields is None:
        return []
    if any(not field.strip() for field in fields) or len(set(fields)) != len(fields):
        raise ValueError("Invalid CSV header")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV row does not match its header")
    return rows


def occlusion_rows(handle):
    rows = json.load(handle)
    if not isinstance(rows, list) or any(
        not isinstance(row, dict)
        or type(row.get("frame")) is not int
        or type(row.get("track_id")) is not int
        or not isinstance(row.get("status"), str)
        for row in rows
    ):
        raise ValueError("Expected a list of occlusion event objects")
    return rows


def contained_file(root, path):
    """Accept only regular files whose resolved location is inside root."""
    try:
        return path.resolve().is_relative_to(root.resolve()) and path.is_file()
    except (OSError, RuntimeError):
        return False


def available_runs():
    """Index analytics runs by their relative name; omit linked directories."""
    root = RUNS_DIR.resolve()
    if not root.is_dir():
        return {}
    runs = {}
    for log in root.rglob("prediction_log.csv"):
        folder = log.parent
        if folder != root and folder == folder.resolve() and contained_file(folder, log):
            runs[folder.relative_to(root).as_posix()] = folder
    return runs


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
    runs = available_runs()
    run_name = request.args.get("run")
    if run_name is not None and run_name not in runs:
        abort(404)
    if run_name is None and runs:
        run_name = max(runs, key=lambda name: (runs[name].stat().st_mtime, name))
    run_dir = runs.get(run_name)
    source = source_video_for_run(run_dir) if run_dir else None

    logs = {}
    notices = []
    links = {}
    for key, label, filename, reader in (
        ("lane", "Lane log", "lane_validation_log.csv", csv_rows),
        ("prediction", "Behavior log", "prediction_log.csv", csv_rows),
        ("planning", "Planning log", "planning_log.csv", csv_rows),
        ("occlusion", "Occlusion log", "occlusion_log.json", occlusion_rows),
    ):
        path = run_dir / filename if run_dir else None
        rows, state = read_log(path, reader) if path and contained_file(run_dir, path) else ([], "missing")
        logs[key] = rows
        links[key] = (
            url_for("runs_files", filename=f"{run_name}/{filename}")
            if state in {"ready", "empty"} else None
        )
        if run_dir and state != "ready":
            notices.append(f"{label}: {state}.")

    video_exts = {".mp4", ".avi", ".mkv", ".webm"}
    videos = (
        [path for path in run_dir.rglob("*")
         if path.suffix.lower() in video_exts and not path.name.startswith("temp_")
         and contained_file(run_dir, path)]
        if run_dir else []
    )
    selected_video = max(videos, key=lambda path: path.stat().st_mtime, default=None)
    video_path = (
        url_for("runs_files", filename=selected_video.relative_to(RUNS_DIR.resolve()).as_posix())
        if selected_video else None
    )
    app.logger.debug("Selected analytics run: %s", run_name)

    return render_template(
        "dashboard.html",
        lane_data=logs["lane"],
        prediction_data=logs["prediction"],
        planning_data=logs["planning"],
        occlusion_data=logs["occlusion"],
        video_file=selected_video.name if selected_video else None,
        video_path=video_path,
        run_name=run_name,
        all_runs=sorted(runs),
        log_notices=notices,
        lane_count=len(logs["lane"]),
        prediction_count=len(logs["prediction"]),
        planning_count=len(logs["planning"]),
        occlusion_count=len(logs["occlusion"]),
        occlusion_audit=(
            evaluate_occlusion_events(logs["occlusion"]) if links["occlusion"] else None
        ),
        planning_file=links["planning"],
        lane_file=links["lane"],
        prediction_file=links["prediction"],
        occlusion_file=links["occlusion"],
        input_video_path=(
            url_for("source_video", filename=source.name) if source and source.is_file() else None
        ),
    )


@app.route("/video/<path:filename>")
def video(filename):
    return send_from_directory(str(EXP_DIR), filename)

@app.route('/runs/<path:filename>')
def runs_files(filename):
    if not contained_file(RUNS_DIR, RUNS_DIR / filename):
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
    app.run(host="127.0.0.1", port=5000, debug=False)
