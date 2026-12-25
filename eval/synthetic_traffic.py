"""Generate deterministic toy traffic sequences with exact simulation identities.
The detector cache is perturbed GT, NOT a learned detector or road footage.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from eval.replay_trackers import sha256

SCENARIOS=("clear","crossing","low_confidence","occlusion_clutter")
W,H=640,360
FPS=25


def generate(dest, scenario, seed, frames=80):
    rng=np.random.default_rng(seed)
    dest=Path(dest); image_dir=dest/"images";image_dir.mkdir(parents=True,exist_ok=True)
    gt=[]; cached=[]
    for i in range(1,frames+1):
        t=(i-1)/max(1,frames-1)
        image=np.full((H,W,3),46,dtype=np.uint8)
        for y in (70,145,220,295):
            for x in range(0,W,45):
                cv2.line(image,(x,y),(x+24,y),(105,105,105),2)
        detections=[]
        n=6 if scenario!="occlusion_clutter" else 9
        for j in range(n):
            ident=j+1
            # Two opposite-direction paths; crossing variant temporarily shares a lane.
            lane=j%4
            x=48+int(420*t) if j%2==0 else 468-int(420*t)
            x+= (j//4)*32
            y=35+lane*73
            if scenario=="crossing" and j in (0,1):
                y=120+int((1 if j==0 else -1)*40*np.cos(np.pi*t))
            if scenario=="occlusion_clutter":
                y=38+(j%3)*79+int(16*np.sin(t*np.pi+j))
                x+=int(12*np.sin(t*6+j))
            w,h=50+(j%3)*5,26+(j%2)*4
            x=int(np.clip(x,4,W-w-4));y=int(np.clip(y,4,H-h-4))
            gt.append(f"{i},{ident},{x},{y},{w},{h},1,-1,1")
            colors=[(80,180,230),(190,130,70),(125,210,110),(180,90,190),
                    (180,200,90),(50,120,220),(140,170,190),(200,140,160),(90,90,220)]
            color=colors[j]
            if scenario=="crossing" and j<2: color=colors[0]
            cv2.rectangle(image,(x,y),(x+w,y+h),color,-1)
            cv2.rectangle(image,(x+w//3,y+4),(x+2*w//3,y+h-4),(30,40,50),-1)
            cv2.line(image,(x+4,y+h-4),(x+w-4,y+h-4),(235,235,235),2)
            # Controlled missing detections: GT identity stays defined in simulation.
            hidden=(scenario=="occlusion_clutter" and j in (1,4) and 24<=i<=44)
            absent=hidden or (scenario=="crossing" and j==0 and 38<=i<=42) or (
                scenario=="occlusion_clutter" and rng.random()<.10)
            if absent: continue
            scale=1 if scenario=="clear" else 2.5
            if scenario=="occlusion_clutter": scale=4.5
            noise=rng.normal(0,scale,4)
            box=np.clip([x+noise[0],y+noise[1],x+w+noise[2],y+h+noise[3]],
                        [0,0,0,0],[W,H,W,H])
            score=float(rng.uniform(.76,.98))
            if scenario=="low_confidence" and 25<=i<=47 and j in (0,1,2,3):
                score=float(rng.uniform(.15,.48))
            if scenario=="occlusion_clutter" and rng.random()<.22:
                score=float(rng.uniform(.11,.50))
            if box[2]>box[0] and box[3]>box[1]:
                detections.append([*map(float,box),score,2])
        if scenario=="occlusion_clutter":
            # A few random low-score false positives; visible as neutral texture.
            for _ in range(int(rng.integers(0,3))):
                x,y=int(rng.integers(20,W-45)),int(rng.integers(20,H-30))
                detections.append([x,y,x+35,y+20,float(rng.uniform(.10,.48)),2])
        name=f"{i:06d}.png";path=image_dir/name
        if not cv2.imwrite(str(path),image): raise OSError("write frame failed")
        cached.append({"index":i,"name":name,"width":W,"height":H,
                       "sha256":sha256(path),"detections":detections})
    (dest/"gt.txt").write_text("\n".join(gt)+"\n")
    (dest/"cache.json").write_text(json.dumps({"source_kind":"synthetic","fps":FPS,
       "detector":{"name":"synthetic perturbed ground truth (no model)","scenario":scenario,
                   "seed":seed,"frame_count":frames},"frames":cached},indent=2,allow_nan=False)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=20261225)
    p.add_argument("--frames",type=int,default=80)
    args=p.parse_args()
    if args.frames<1: p.error("frames must be positive")
    for idx,scenario in enumerate(SCENARIOS):
        generate(args.output/scenario,scenario,args.seed+idx,args.frames)
    print(f"Generated {len(SCENARIOS)} synthetic scenarios x {args.frames} frames")


if __name__=="__main__": main()
