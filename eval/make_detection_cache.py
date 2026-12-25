"""Run YOLO once and cache precisely the same boxes for each tracker replay."""
import argparse
import json
import os
import time
import statistics
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import cv2
import numpy as np
from eval.replay_trackers import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--fps", required=True, type=float)
    parser.add_argument("--source-kind", choices=["development", "held-out"], required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=.05)
    parser.add_argument("--iou", type=float, default=.7)
    parser.add_argument("--classes", type=int, nargs="+", default=[2,3,5,7])
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Use an existing official/authorized local checkpoint")
    if args.fps<=0: parser.error("positive frame rate required")
    files = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in {".jpg",".jpeg",".png"})
    if not files: parser.error("no image sequence found")
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model = YOLO(str(args.weights))
    detector = {"name":"YOLO", "checkpoint_sha256":sha256(args.weights),
                "ultralytics_version":version("ultralytics"),"imgsz":args.imgsz,"conf":args.conf,
                "iou":args.iou,"classes":args.classes,"device":"cpu"}
    opts = dict(imgsz=args.imgsz,conf=args.conf,iou=args.iou,classes=detector["classes"],device="cpu",verbose=False,save=False)
    model.predict(str(files[0]), **opts)  # discarded warmup
    frames = []; times=[]; inference=[]
    for i,p in enumerate(files,1):
        start=time.perf_counter()
        result = model.predict(str(p), **opts)[0]
        times.append((time.perf_counter()-start)*1000)
        inference.append(result.speed.get("inference",0))
        h,w=result.orig_shape
        dets=result.boxes.data.cpu().numpy().tolist()
        # Sort paths once and record each exact file and decoded size.
        frames.append({"index":i,"name":p.name,"width":w,"height":h,"sha256":sha256(p),"detections":dets})
    detector["timing"]={"wall_fps":len(times)*1000/sum(times),"median_predict_ms":statistics.median(times),
                        "p95_predict_ms":float(np.percentile(times,95)),
                        "median_inference_ms":statistics.median(inference),"discarded_warmup_frames":1}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({"source_kind":args.source_kind,"detector":detector,
                                       "fps":args.fps,"frames":frames},indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
