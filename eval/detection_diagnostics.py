"""Fixed-frame detection precision/recall, not tracking accuracy or COCO mAP."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from eval.mot_eval import iou_matrix,load_mot,digest
from eval.replay_trackers import load_cache


def score(gt,cache,confidence,iou_threshold=.5):
    tp=fp=fn=0
    for f in cache["frames"]:
        g=[box for _,box in gt.get(f["index"],[])]
        d=[(x1,y1,x2-x1,y2-y1) for x1,y1,x2,y2,conf,cls in f["detections"] if conf>=confidence]
        similarity=iou_matrix(g,d)
        valid=similarity>=iou_threshold
        rows,cols=linear_sum_assignment(-(valid.astype(float)*(1+min(similarity.shape))+similarity))
        matches=int(valid[rows,cols].sum())
        tp+=matches;fp+=len(d)-matches;fn+=len(g)-matches
    return {"confidence":confidence,"iou_threshold":iou_threshold,"TP":tp,"FP":fp,"FN":fn,
            "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--gt",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    c=load_cache(args.cache);gt=load_mot(args.gt,len(c["frames"]),ground_truth=True)
    output={"source_kind":c["source_kind"],"cache_sha256":digest(args.cache),"gt_sha256":digest(args.gt),
            "rows":[score(gt,c,t) for t in (.05,.10,.30,.60)],"note":"Framewise IoU=.5, not mAP or identity metrics; no threshold selected using these results."}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps(output,indent=2,allow_nan=False))
if __name__=="__main__": main()
