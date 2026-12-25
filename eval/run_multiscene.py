"""Reproduce frozen per-scene pipeline; no training or tracker threshold selection."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,default=Path("eval/benchmarks/detrac_multiscene_plan.json"));p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--tracker-python",default=".tracker-venv/bin/python");p.add_argument("--audit-python",default=".audit-venv/bin/python")
    p.add_argument("--sequences",nargs="+",help="Resume only specified sequences in the frozen plan; settings stay unchanged.")
    p.add_argument("--ready-timeout",type=int,default=0,help="Optional wait for each sequence's completed manifest during download.")
    a=p.parse_args();plan=json.loads(a.plan.read_text());det=plan["detector"]
    if sha(a.weights)!=det["checkpoint_sha256"]:raise ValueError("Detector checkpoint differs from frozen plan")
    env=os.environ.copy();env["OMP_NUM_THREADS"]="2";env["MKL_NUM_THREADS"]="2"
    if a.sequences and not set(a.sequences)<= {s["sequence"] for s in plan["sequences"]}:raise ValueError("Sequence not in frozen plan")
    for spec in plan["sequences"]:
        seq=spec["sequence"]
        if a.sequences and seq not in a.sequences:continue
        root=a.root/seq
        wait=time.monotonic()+a.ready_timeout
        while True:
            try:
                manifest=json.loads(a.manifest.read_text());record=manifest["sequences"][seq];break
            except (FileNotFoundError,KeyError,json.JSONDecodeError):
                if time.monotonic()>=wait:raise RuntimeError(f"Missing complete download for {seq}")
                time.sleep(3)
        if manifest["plan_sha256"]!=sha(a.plan) or manifest["revision"]!=plan["source_revision"]:raise ValueError("Download plan mismatch")
        if sha(root/"annotation.xml")!=spec["annotation_sha256"]:raise ValueError("Wrong annotation")
        if len(record["frames"])!=spec["frames"]:raise ValueError("Wrong frame count")
        expected=[f"img{k:05}.jpg" for k in range(spec["first_frame"],spec["first_frame"]+spec["frames"])]
        if sorted(x.name for x in (root/"images").glob("*.jpg"))!=expected:raise ValueError("Unexpected image set")
        for name,digest,size in record["frames"]:
            f=root/"images"/name
            if sha(f)!=digest or f.stat().st_size!=size:raise ValueError(f"Frame provenance mismatch {seq}/{name}")
        def run(label,args):
            print(seq,label,"START",flush=True)
            with (root/(label+".log")).open("w") as log:
                subprocess.run(args,check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
            print(seq,label,"COMPLETE",flush=True)
        run("detector",[a.tracker_python,"-m","eval.make_detection_cache","--images",str(root/"images"),"--weights",str(a.weights),"--fps",str(plan["source_fps"]),"--source-kind","held-out","--imgsz",str(det["imgsz"]),"--conf",str(det["conf"]),"--iou",str(det["iou"]),"--classes",*map(str,det["classes"]),"--output",str(root/"raw_cache.json")])
        run("prepare",[a.audit_python,"-m","eval.detrac","prepare","--xml",str(root/"annotation.xml"),"--cache",str(root/"raw_cache.json"),"--output",str(root/"prepared"),"--first-frame",str(spec["first_frame"])])
        run("replay",[a.tracker_python,"-m","eval.replay_trackers","--cache",str(root/"prepared/cache.json"),"--images",str(root/"images"),"--output",str(root/"replay"),"--repeats",str(plan["repeats"])])
        run("metrics",[a.audit_python,"-m","eval.summarize_detrac","--prepared",str(root/"prepared"),"--replay",str(root/"replay"),"--output",str(root/"results.json")])
        run("detection_diagnostics",[a.audit_python,"-m","eval.detection_diagnostics","--cache",str(root/"prepared/cache.json"),"--gt",str(root/"prepared/gt.txt"),"--output",str(root/"detection_diagnostics.json")])
        result=json.loads((root/"results.json").read_text())
        print(seq,"HOTA", {name:round(v["median_metrics"]["HOTA"]*100,2) for name,v in result["trackers"].items()},flush=True)
if __name__=="__main__":main()
