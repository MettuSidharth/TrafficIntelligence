"""Evaluate preprocessed, class-agnostic vehicle MOT data with TrackEval.

All input rows must already be filtered to the agreed labelled vehicle ROI.
This is not the official UA-DETRAC challenge protocol (ignore masks and class
handling must be applied before creating canonical files).
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from trackeval.metrics import CLEAR, HOTA, Identity


def load_mot(path, num_frames, *, ground_truth=False):
    """Strict MOT CSV parser: one-based frames, unique frame/identity pairs."""
    frames = defaultdict(list)
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    for line, row in enumerate(rows, 1):
        if not row or not any(x.strip() for x in row):
            continue
        try:
            if len(row) < 7:
                raise ValueError("expected at least seven columns")
            raw = [float(x) for x in row[:7]]
            if not all(math.isfinite(x) for x in raw):
                raise ValueError("non-finite field")
            frame, ident, left, top, width, height, confidence = raw
            if not frame.is_integer() or not ident.is_integer():
                raise ValueError("frame and identity must be integers")
            frame, ident = int(frame), int(ident)
            if not 1 <= frame <= num_frames or ident < 1:
                raise ValueError("frame/identity out of range")
            if width <= 0 or height <= 0:
                raise ValueError("non-positive box size")
            if ground_truth and confidence != 1:
                raise ValueError("ignored GT must be preprocessed before evaluation")
            if not ground_truth and not -1 <= confidence <= 1:
                raise ValueError("confidence outside [-1,1]")
            if (frame, ident) in seen:
                raise ValueError("duplicate frame / identity pair")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{path}:{line}: {exc}") from exc
        seen.add((frame, ident))
        frames[frame].append((ident, (left, top, width, height)))
    return frames


def iou_matrix(a, b):
    """Continuous xywh boxes: all pairwise intersection-over-union."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum((a[:, :2] + a[:, 2:])[:, None, :],
                    (b[:, :2] + b[:, 2:])[None, :, :])
    inter = np.maximum(0, br - tl).prod(axis=2)
    union = a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def prepare(gt, prediction, num_frames):
    gt_ids = {ident for rows in gt.values() for ident, _ in rows}
    pred_ids = {ident for rows in prediction.values() for ident, _ in rows}
    gt_index = {ident: i for i, ident in enumerate(sorted(gt_ids))}
    pred_index = {ident: i for i, ident in enumerate(sorted(pred_ids))}
    if not gt_ids:
        raise ValueError("No labelled vehicles: accuracy is undefined")
    data = {"num_gt_ids": len(gt_ids), "num_tracker_ids": len(pred_ids),
            "num_gt_dets": sum(map(len, gt.values())),
            "num_tracker_dets": sum(map(len, prediction.values())),
            "num_timesteps": num_frames,
            "gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    for frame in range(1, num_frames + 1):
        g, p = gt.get(frame, []), prediction.get(frame, [])
        data["gt_ids"].append(np.array([gt_index[i] for i, _ in g], dtype=int))
        data["tracker_ids"].append(np.array([pred_index[i] for i, _ in p], dtype=int))
        data["similarity_scores"].append(iou_matrix([box for _, box in g], [box for _, box in p]))
    return data


def evaluate(gt_file, prediction_file, num_frames):
    gt = load_mot(gt_file, num_frames, ground_truth=True)
    prediction = load_mot(prediction_file, num_frames)
    data = prepare(gt, prediction, num_frames)
    hota = HOTA().eval_sequence(data)
    clear = CLEAR({"THRESHOLD": .5, "PRINT_CONFIG": False}).eval_sequence(data)
    identity = Identity({"THRESHOLD": .5, "PRINT_CONFIG": False}).eval_sequence(data)
    return {"HOTA": float(np.mean(hota["HOTA"])), "DetA": float(np.mean(hota["DetA"])),
            "AssA": float(np.mean(hota["AssA"])), "MOTA": float(clear["MOTA"]),
            "IDF1": float(identity["IDF1"]), "ID_switches": int(clear["IDSW"]),
            "FP": int(clear["CLR_FP"]), "FN": int(clear["CLR_FN"]),
            "GT_detections": data["num_gt_dets"], "tracker_detections": data["num_tracker_dets"]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--source-kind", choices=["synthetic", "development", "held-out"], required=True)
    parser.add_argument("--tracker", action="append", nargs=2, metavar=("NAME", "MOT_FILE"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if len({name for name, _ in args.tracker}) != len(args.tracker):
        parser.error("duplicate tracker name")
    result = {"protocol": "preprocessed class-agnostic vehicle MOT / TrackEval 1.3.0",
              "source_kind": args.source_kind, "frames": args.frames, "gt_sha256": digest(args.gt),
              "metrics_scale": "fractions; HOTA averaged over TrackEval thresholds; CLEAR/Identity IoU=0.5",
              "warning": "No official UA-DETRAC score; compare only identical preprocessed GT and detections",
              "trackers": {}}
    for name, filename in args.tracker:
        result["trackers"][name] = {"prediction_sha256": digest(filename),
                                      **evaluate(args.gt, filename, args.frames)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
