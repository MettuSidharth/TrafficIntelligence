"""Fetch only the frozen research test slices described by the plan, with hashes.

The UA-DETRAC mirror contains original test XML. Keep raw files local; the
published manifest records names and digests, not image bytes or annotations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import xml.etree.ElementTree as ET

def download(url,path,limit,expected=None):
    if path.is_file():
        b=path.read_bytes()
        if expected and hashlib.sha256(b).hexdigest()==expected:
            return hashlib.sha256(b).hexdigest(),len(b)
        # Existing JPEGs are re-read from the pinned source on a reproduction.
    for retry in range(3):
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"TrafficIntelligence academic benchmark"})
            with urllib.request.urlopen(req,timeout=45) as r:b=r.read(limit+1)
            if len(b)>limit:raise ValueError("file exceeds size limit")
            if path.suffix==".jpg" and b[:2]!=b"\xff\xd8":raise ValueError("not a JPEG")
            if path.suffix==".xml":ET.fromstring(b)
            digest=hashlib.sha256(b).hexdigest()
            if expected and digest!=expected:raise ValueError("annotation SHA mismatch")
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
            return digest,len(b)
        except Exception:
            if retry==2:raise
            time.sleep(1+retry)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,default=Path("eval/benchmarks/detrac_multiscene_plan.json"))
    p.add_argument("--output",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--workers",type=int,default=10)
    a=p.parse_args();plan=json.loads(a.plan.read_text());base="https://huggingface.co/datasets/kalyan1729/sentineledgedataset/resolve/"+plan["source_revision"]+"/DETRAC"
    manifest={"revision":plan["source_revision"],"plan_sha256":hashlib.sha256(a.plan.read_bytes()).hexdigest(),"sequences":{}}
    for spec in plan["sequences"]:
        seq=spec["sequence"];root=a.output/seq
        sha,size=download(base+f"/DETRAC-Test-Annotations-XML/DETRAC-Test-Annotations-XML/{seq}.xml",root/"annotation.xml",20_000_000,spec["annotation_sha256"])
        jobs=[]
        for i in range(spec["first_frame"],spec["first_frame"]+spec["frames"]):
            f=f"img{i:05}.jpg";jobs.append((f,base+f"/DETRAC-Images/DETRAC-Images/{seq}/{f}",root/"images"/f))
        records=[]
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            pending={pool.submit(download,url,path,5_000_000):name for name,url,path in jobs}
            for future in as_completed(pending):
                digest,n=future.result();records.append([pending[future],digest,n])
        assert len(records)==spec["frames"]
        manifest["sequences"][seq]={"annotation_sha256":sha,"annotation_bytes":size,"frames":sorted(records)}
        print(seq,len(records),"verified frames",flush=True)
        a.manifest.parent.mkdir(parents=True,exist_ok=True);a.manifest.write_text(json.dumps(manifest,indent=2)+"\n")
if __name__=="__main__":main()
