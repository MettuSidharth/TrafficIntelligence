"""Aggregate scene-disjoint MOT results with real TrackEval sequence combining.

Do not concatenate sequence IDs/frames (IDs are local to each video), average
percentages as if they were globally weighted, or convert failed runs to zero.
"""
import argparse,json,statistics
from pathlib import Path
import numpy as np
from trackeval.metrics import HOTA,CLEAR,Identity
from eval.mot_eval import load_mot,prepare,digest

METRICS=("HOTA","DetA","AssA","MOTA","IDF1","ID_switches","FP","FN")

def evaluate_scenes(scenes):
    """Input dict seq -> canonical GT path, prediction path, frame count."""
    hmetric=HOTA();cmetric=CLEAR({"THRESHOLD":.5,"PRINT_CONFIG":False})
    imetric=Identity({"THRESHOLD":.5,"PRINT_CONFIG":False})
    h,c,i={},{},{}
    for seq,(gt,pred,n) in scenes.items():
        data=prepare(load_mot(gt,n,ground_truth=True),load_mot(pred,n),n)
        h[seq]=hmetric.eval_sequence(data);c[seq]=cmetric.eval_sequence(data);i[seq]=imetric.eval_sequence(data)
    if not h:raise ValueError("No scenes")
    combined_h=hmetric.combine_sequences(h)
    combined_c=cmetric.combine_sequences(c)
    combined_i=imetric.combine_sequences(i)
    return {"HOTA":float(np.mean(combined_h["HOTA"])),"DetA":float(np.mean(combined_h["DetA"])),
            "AssA":float(np.mean(combined_h["AssA"])),"MOTA":float(combined_c["MOTA"]),
            "IDF1":float(combined_i["IDF1"]),"ID_switches":int(combined_c["IDSW"]),
            "FP":int(combined_c["CLR_FP"]),"FN":int(combined_c["CLR_FN"])}

def aggregate(plan_path,manifest_path,root):
    plan=json.loads(plan_path.read_text());manifest=json.loads(manifest_path.read_text())
    if manifest["plan_sha256"]!=digest(plan_path) or manifest["revision"]!=plan["source_revision"]:raise ValueError("Plan and manifest mismatch")
    seq_names=[s["sequence"] for s in plan["sequences"]]
    if len(set(seq_names))!=len(seq_names) or set(seq_names)!=set(manifest["sequences"]):raise ValueError("Expected complete distinct sequence set")
    reports={};metadata={}
    for spec in plan["sequences"]:
        seq=spec["sequence"];p=root/seq
        report=json.loads((p/"results.json").read_text())
        cache=json.loads((p/"prepared/cache.json").read_text())
        if report["source_kind"]!="held-out" or cache["source_kind"]!="held-out":raise ValueError("Incorrect source split")
        if len(cache["frames"])!=spec["frames"] or report["dataset"]["frames"]!=spec["frames"]:raise ValueError("Frame count mismatch")
        if report["dataset"]["annotation_sha256"]!=spec["annotation_sha256"] or manifest["sequences"][seq]["annotation_sha256"]!=spec["annotation_sha256"]:raise ValueError("Annotation checksum mismatch")
        if report["dataset"]["sequence"]!=seq or report["dataset"]["first_source_frame"]!=spec["first_frame"]:raise ValueError("Sequence/slice mismatch")
        expected=[(r[0],r[1]) for r in manifest["sequences"][seq]["frames"]]
        actual=[(r["name"],r["sha256"]) for r in cache["frames"]]
        if expected!=actual:raise ValueError("Frame manifest mismatch")
        for k,v in plan["detector"].items():
            if report["detector"].get(k)!=v:raise ValueError(f"Detector changed {seq}: {k}")
        if digest(p/"prepared/gt.txt")!=report["gt_sha256"] or digest(p/"prepared/cache.json")!=report["common_cache_sha256"]:raise ValueError("Prepared files changed")
        if set(report["trackers"])!=set(plan["trackers"]):raise ValueError("Unexpected tracker set")
        for name,cfg in plan["trackers"].items():
            entry=report["trackers"][name]
            if entry["status"]!="complete" or len(entry["runs"])!=plan["repeats"] or entry["implementation"]!=cfg:raise ValueError(f"Tracker incomplete or changed: {seq}, {name}")
        reports[seq]=report
        metadata[seq]={**spec,"retained_gt_boxes":report["dataset"]["kept_gt_count"],
                       "retained_detector_boxes":report["dataset"]["kept_detections"],
                       "detector_timing":report["detector"]["timing"],"common_cache_sha256":report["common_cache_sha256"],"gt_sha256":report["gt_sha256"],
                       "detector_diagnostics":json.loads((p/"detection_diagnostics.json").read_text())}
    total_frames=sum(s["frames"] for s in plan["sequences"]);out={}
    for name,cfg in plan["trackers"].items():
        pooled=[];macro=[];fps=[]
        for run in range(plan["repeats"]):
            paths={}
            for seq in seq_names:
                p=root/seq;pred=p/"replay"/f"{name}.{run+1}.filtered.txt";entry=reports[seq]["trackers"][name]["runs"][run]
                if digest(pred)!=entry["prediction_sha256"]:raise ValueError("Filtered prediction changed")
                paths[seq]=(p/"prepared/gt.txt",pred,metadata[seq]["frames"])
            pooled.append(evaluate_scenes(paths))
            # Explicit equal-sequence average for accuracy, not an official pooled score.
            macro.append({key:statistics.mean(reports[s]["trackers"][name]["runs"][run][key] for s in seq_names)
                          for key in ("HOTA","DetA","AssA","MOTA","IDF1")})
            tracker_seconds=sum(metadata[s]["frames"]/reports[s]["trackers"][name]["runs"][run]["tracker_only_fps"] for s in seq_names)
            fps.append(total_frames/tracker_seconds)
        out[name]={"implementation":cfg,"pooled_metrics":{k:statistics.median([r[k] for r in pooled]) for k in METRICS},
                   "equal_scene_macro_metrics":{k:statistics.median([r[k] for r in macro]) for k in macro[0]},
                   "pooled_repeats":pooled,"pooled_metrics_identical":all(r==pooled[0] for r in pooled),
                   "pooled_tracker_only_fps":statistics.median(fps),"pooled_tracker_fps_repeats":fps,
                   "per_sequence":{s:reports[s]["trackers"][name] for s in seq_names}}
    detection=[]
    for confidence in (.05,.10,.30,.60):
        rows=[next(row for row in meta["detector_diagnostics"]["rows"] if row["confidence"]==confidence) for meta in metadata.values()]
        tp,fp,fn=[sum(row[k] for row in rows) for k in ("TP","FP","FN")]
        detection.append({"confidence":confidence,"TP":tp,"FP":fp,"FN":fn,"precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None})
    return {"source_kind":"held-out","protocol":"Unofficial class-agnostic preprocessed MOT; TrackEval sequence combiner; not official UA-DETRAC PR-MOT",
            "plan_sha256":digest(plan_path),"manifest_sha256":digest(manifest_path),"selection":plan["selection"],
            "original_planned_sequences":plan.get("original_planned_sequences",len(seq_names)),"original_planned_frames":plan.get("original_planned_frames",total_frames),
            "num_sequences":len(seq_names),"frames":total_frames,"gt_boxes":sum(x["retained_gt_boxes"] for x in metadata.values()),
            "detector":plan["detector"],"pooled_detection_diagnostics":detection,"sequences":metadata,"trackers":out}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    report=aggregate(a.plan,a.manifest,a.root);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for k,v in report["trackers"].items():print(k,v["pooled_metrics"],"macro",v["equal_scene_macro_metrics"],"tracker-only FPS",v["pooled_tracker_only_fps"])
if __name__=="__main__":main()
