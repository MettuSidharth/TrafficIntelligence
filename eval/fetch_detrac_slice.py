"""Fetch a small, pinned research-only UA-DETRAC development slice.

The public SentinelEdge mirror repackages the original UA-DETRAC data.
Do not redistribute its raw images/labels. Cite Wen et al. (CVIU 2020)
and https://sites.google.com/view/daweidu/projects/ua-detrac.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION = "de18d2110ac93e94f9955029ee20341e4cd5ea61"
BASE = f"https://huggingface.co/datasets/kalyan1729/sentineledgedataset/resolve/{REVISION}/DETRAC"


def get(root,pair):
    name,url=pair
    p=root/name
    req=urllib.request.Request(url,headers={"User-Agent":"TrafficIntelligence academic benchmark"})
    with urllib.request.urlopen(req,timeout=35) as r:
        b=r.read(5_000_001)
    if len(b)>5_000_000: raise ValueError("individual file exceeded permitted slice size")
    if name.endswith(".jpg") and b[:2]!=b"\xff\xd8": raise ValueError("invalid JPEG")
    if name.endswith(".xml") and b[:5]!=b"<?xml": raise ValueError("invalid XML")
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(b)
    return name,hashlib.sha256(b).hexdigest(),len(b)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--first-frame",type=int,default=1)
    parser.add_argument("--frames",type=int,default=100)
    args=parser.parse_args()
    if args.first_frame<1 or not 1<=args.frames<=200 or args.first_frame+args.frames-1>664:
        parser.error("choose 1-200 consecutive frames within MVI_20011 (664 frames)")
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    files=[("annotation.xml",BASE+"/DETRAC-Train-Annotations-XML/DETRAC-Train-Annotations-XML/MVI_20011.xml")]
    files += [(f"images/img{i:05}.jpg",BASE+f"/DETRAC-Images/DETRAC-Images/MVI_20011/img{i:05}.jpg")
              for i in range(args.first_frame,args.first_frame+args.frames)]
    results=[];errors=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs={pool.submit(get,root,pair):pair[0] for pair in files}
        for f in as_completed(jobs):
            try:results.append(f.result())
            except Exception as err:errors.append({"file":jobs[f],"reason":str(err)})
    manifest={"revision":REVISION,"sequence":"MVI_20011","first_frame":args.first_frame,
              "frames":args.frames,"source":"SentinelEdge mirror of UA-DETRAC original training annotations",
              "files":sorted(results),"errors":errors}
    (root/"download_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    if errors or len(results)!=len(files):
        raise SystemExit("Incomplete data; inspect manifest rather than evaluating mismatched frames")
    print(f"Verified {len(results)} files at fixed revision {REVISION}")

if __name__=="__main__":main()
