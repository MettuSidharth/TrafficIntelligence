"""Canonical class-agnostic UA-DETRAC development-slice preprocessing.

Not the official PR-MOT protocol. Frames are contiguous and selected before
evaluation. Clip boxes, then exclude a box if more than 50% of its area
intersects any annotated ignore rectangle. Apply exactly the same rule to
GT, shared detections and final tracker output; retain counts for transparency.
"""
import argparse
import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import math

from eval.replay_trackers import load_cache, sha256


def rectangle(node):
    x,y,w,h=(float(node.attrib[k]) for k in ("left","top","width","height"))
    return (x,y,x+w,y+h)


def clip(box,w,h):
    x1,y1,x2,y2=box
    return (max(0,min(x1,w)),max(0,min(y1,h)),max(0,min(x2,w)),max(0,min(y2,h)))


def excluded(box,regions):
    x1,y1,x2,y2=box
    area=(x2-x1)*(y2-y1)
    if area<=0:return True
    for a,b,c,d in regions:
        overlap=max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))
        if overlap/area>.5:return True
    return False


def prepare(xml,cache_path,output,first_frame=1):
    tree=ET.parse(xml).getroot()
    cache=load_cache(cache_path)
    if cache["source_kind"]=="synthetic":
        raise ValueError("UA-DETRAC preprocessor requires actual frame cache")
    regions=[rectangle(n) for n in tree.findall("./ignored_region/box")]
    original={int(f.attrib["num"]):f for f in tree.findall("frame")}
    gt_rows=[]; raw_gt=raw_det=kept_det=0; raw_truncation_high=0
    for item in cache["frames"]:
        idx=item["index"]
        expected=first_frame+idx-1
        if item["name"]!=f"img{expected:05}.jpg":
            raise ValueError("Input image names do not match contiguous annotated source frames")
        if expected not in original: raise ValueError(f"No annotated frame {expected}")
        w,h=item["width"],item["height"]
        for target in original[expected].findall("./target_list/target"):
            ident=int(target.attrib["id"]); node=target.find("box")
            if node is None: raise ValueError("Target has no box")
            raw_gt+=1
            attr=target.find("attribute")
            if attr is not None and float(attr.attrib.get("truncation_ratio",0))>.5:
                raw_truncation_high+=1
            box=clip(rectangle(node),w,h)
            if excluded(box,regions):continue
            x,y,x2,y2=box
            gt_rows.append(f"{idx},{ident},{x:.4f},{y:.4f},{x2-x:.4f},{y2-y:.4f},1,-1,1")
        kept=[]
        for det in item["detections"]:
            raw_det+=1
            box=clip(det[:4],w,h)
            if excluded(box,regions):continue
            kept.append([*box,*det[4:]])
        kept_det+=len(kept)
        item["detections"]=kept
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    (output/"gt.txt").write_text("\n".join(gt_rows)+"\n")
    cache["detector"]["raw_cache_sha256"]=sha256(cache_path)
    cache["detector"]["roi_policy"]="Clip boxes; ignore if >0.5 box area overlaps any ignore rectangle"
    (output/"cache.json").write_text(json.dumps(cache,indent=2,allow_nan=False)+"\n")
    meta={"source":f"UA-DETRAC {cache['source_kind']} subset (not official test leaderboard)",
          "sequence":tree.attrib.get("name"),"first_source_frame":first_frame,
          "frames":len(cache["frames"]),"annotation_sha256":sha256(xml),
          "raw_gt_count":raw_gt,"kept_gt_count":len(gt_rows),
          "raw_detections":raw_det,"kept_detections":kept_det,
          "gt_truncation_over_50pct_before_roi":raw_truncation_high,
          "ignore_rectangles":regions,"roi_policy":cache["detector"]["roi_policy"]}
    (output/"preprocessing.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta,indent=2))


def filter_mot(mot_path,meta_path,cache_path,output):
    meta=json.loads(Path(meta_path).read_text())
    cache=load_cache(cache_path)
    shapes={f["index"]:(f["width"],f["height"]) for f in cache["frames"]}
    out=[]; count=0
    with Path(mot_path).open(newline="") as stream:
        for row in csv.reader(stream):
            if not row:continue
            count+=1
            frame=int(row[0]); x,y,w,h=map(float,row[2:6])
            box=clip((x,y,x+w,y+h),*shapes[frame])
            if excluded(box,meta["ignore_rectangles"]):continue
            a,b,c,d=box
            out.append(",".join([*row[:2],f"{a:.4f}",f"{b:.4f}",f"{c-a:.4f}",f"{d-b:.4f}",*row[6:]]))
    Path(output).write_text("\n".join(out)+("\n" if out else ""))
    return count,len(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare");a.add_argument("--xml",type=Path,required=True);a.add_argument("--cache",type=Path,required=True);a.add_argument("--output",type=Path,required=True);a.add_argument("--first-frame",type=int,default=1)
    b=sub.add_parser("filter");b.add_argument("--mot",type=Path,required=True);b.add_argument("--meta",type=Path,required=True);b.add_argument("--cache",type=Path,required=True);b.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.command=="prepare":prepare(args.xml,args.cache,args.output,args.first_frame)
    else: print("raw, retained",filter_mot(args.mot,args.meta,args.cache,args.output))
if __name__=="__main__": main()
