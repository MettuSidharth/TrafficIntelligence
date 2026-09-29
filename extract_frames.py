"""
Extract comparison frames from input video and tracked output video.
Saves frames to static/frames/ for the dashboard.
"""
import cv2
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
INPUT_VIDEO = BASE / "traffic.mp4"
OUTPUT_VIDEO = BASE / "boxmot" / "runs" / "exp" / "traffic_tracked.mp4"
FRAMES_DIR = BASE / "static" / "frames"

# Create output dirs
(FRAMES_DIR / "input").mkdir(parents=True, exist_ok=True)
(FRAMES_DIR / "output").mkdir(parents=True, exist_ok=True)

def extract_frames(video_path, out_dir, label, frame_indices):
    """Extract specific frames from a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open {video_path}")
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[{label}] {video_path.name}: {total} frames, {fps:.1f} FPS, {w}x{h}")

    saved = []
    for idx in frame_indices:
        if idx >= total:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            fname = f"frame_{idx:04d}.jpg"
            fpath = Path(out_dir) / fname
            cv2.imwrite(str(fpath), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved.append((idx, fname))
            print(f"  Saved {fname}")
    cap.release()
    return saved


# Pick frames that correspond to interesting events in the logs
# (frames 76-94 have track 1, 205-217 have track 2, 233-235 have track 4, 327-329 have track 6)
frame_indices = [1, 30, 76, 85, 90, 150, 205, 210, 235, 327]

print("\n=== Extracting INPUT frames ===")
input_frames = extract_frames(INPUT_VIDEO, FRAMES_DIR / "input", "INPUT", frame_indices)

print("\n=== Extracting OUTPUT frames ===")
output_frames = extract_frames(OUTPUT_VIDEO, FRAMES_DIR / "output", "OUTPUT", frame_indices)

print(f"\nDone! {len(input_frames)} input frames, {len(output_frames)} output frames")
print(f"Saved to: {FRAMES_DIR}")
