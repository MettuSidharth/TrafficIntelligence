"""Summarize successfully completed runs without treating missing results as 0."""
import argparse
import json
import statistics
from pathlib import Path

from eval.detrac import filter_mot
from eval.mot_eval import evaluate, digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",type=Path,required=True)
    parser.add_argument("--replay",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    prep=args.prepared
    replay=json.loads((args.replay/"replay_report.json").read_text())
    meta=json.loads((prep/"preprocessing.json").read_text())
    raw_cache=json.loads((prep/"cache.json").read_text())
    gt=prep/"gt.txt"; n=meta["frames"]
    report={"source_kind":raw_cache["source_kind"],"protocol":"Unofficial preprocessed class-agnostic MOT; TrackEval 1.3.0",
            "dataset":meta,"gt_sha256":digest(gt),"common_cache_sha256":digest(prep/"cache.json"),
            "detector":raw_cache["detector"],"platform":replay["platform"],"tracker_timing_scope":replay["timing_scope"],
            "trackers":{}}
    for name,entry in replay["trackers"].items():
        if entry["status"]!="complete":
            report["trackers"][name]=entry
            continue
        scores=[]
        for i,run in enumerate(entry["runs"],1):
            raw=args.replay/f"{name}.{i}.txt"
            if digest(raw)!=run["output_sha256"]:
                raise ValueError(f"Replay output changed: {raw}")
            filtered=args.replay/f"{name}.{i}.filtered.txt"
            before,after=filter_mot(raw,prep/"preprocessing.json",prep/"cache.json",filtered)
            result=evaluate(gt,filtered,n)
            scores.append({**result,"original_output_rows":before,"retained_output_rows":after,
                           "prediction_sha256":digest(filtered),
                           "tracker_only_fps":run["tracker_only_fps"],
                           "p95_update_ms":run["p95_update_ms"]})
        metric_keys=["HOTA","DetA","AssA","MOTA","IDF1","ID_switches","FP","FN"]
        report["trackers"][name]={"status":"complete","implementation":entry["config"],
            "median_metrics":{k:statistics.median([s[k] for s in scores]) for k in metric_keys},
            "metrics_identical_across_repeats":all(all(s[k]==scores[0][k] for k in metric_keys) for s in scores),
            "median_tracker_only_fps":statistics.median([s["tracker_only_fps"] for s in scores]),
            "median_p95_update_ms":statistics.median([s["p95_update_ms"] for s in scores]),
            "runs":scores}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for name,entry in report["trackers"].items():
        print(name,entry.get("median_metrics",entry),entry.get("median_tracker_only_fps"))


if __name__=="__main__":main()
