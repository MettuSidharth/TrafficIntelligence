# TrafficIntelligence — separate-sequence test-slice comparison

**25 December 2026. Partial data availability, no parameter tuning.** The first development experiment used the original UA-DETRAC training sequence MVI_20011. A separate test now evaluates the same detector and tracker settings on previously unseen, originally test-labelled sequences. It is a custom, detector-fixed, class-agnostic preprocessed comparison, **not** the complete official UA-DETRAC PR-MOT benchmark. See [development experiment](TRACKER_BENCHMARK.md).

## Frozen plan and accessible data

We predeclared five test sequence IDs from distinct numeric groups (not verified camera IDs), retaining all candidates after annotation-only inspection; first 100 contiguous frames in each, 25 FPS. There was no algorithm-result-based selection or threshold tuning. The original plan included sunny, cloudy and rainy scenes with very different densities.

| Predeclared sequence | Weather | Camera | First 100 raw vehicle boxes/frame | Available scored frames |
|---|---|---|---:|---:|
| MVI_39031 | Sunny | Unstable | 1.85 | 100 |
| MVI_39211 | Sunny | Stable | 5.87 | 100 |
| MVI_40701 | Cloudy | Stable | 6.28 | 70 (contiguous prefix) |
| MVI_40851 | Cloudy | Stable | 20.17 | 0 |
| MVI_40901 | Rainy | Stable | 17.25 | 0 |

The pinned dataset download was interrupted when network policy blocked access to the CDN; the original authors' official image download is a single Google Drive ZIP, not an immediately accessible small slice. We did not override the block or represent missing data as zero performance. The first two 100-frame sequences completed. The third sequence had exactly frames 1–70 locally; this shorter prefix was declared as an explicit availability-driven protocol deviation before running its detector/trackers. Its inclusion in the separate exploratory comparison is based solely on availability, not algorithm results. The high-density cloudy and rainy sequences remain untested. Only the primary two full slices adhere to the original first-100-frame plan. Original sequence-disjointness is verified by IDs/split; physical camera-site disjointness and possible pretrained-model exposure are not independently established.

- [Frozen five-sequence plan](../eval/benchmarks/detrac_multiscene_plan.json) and [interrupted download manifest](../eval/benchmarks/detrac_multiscene_manifest.json).
- [Completed planned-slice plan](../eval/benchmarks/detrac_completed_test_slices_plan.json) and [manifest](../eval/benchmarks/detrac_completed_test_slices_manifest.json).
- [Available-prefix plan](../eval/benchmarks/detrac_available_test_prefixes_plan.json) and [manifest](../eval/benchmarks/detrac_available_test_prefixes_manifest.json).
- Original source: [UA-DETRAC authors' dataset and citation](https://sites.google.com/view/daweidu/projects/ua-detrac), Wen et al., CVIU 2020, DOI 10.1016/j.cviu.2020.102907. Public research mirror pinned revision `de18d2110ac93e94f9955029ee20341e4cd5ea61`. Image/annotation bytes not redistributed.

## Controlled protocol

The original YOLOv8n official checkpoint hash, image size 640, detection floor 0.05, NMS IoU .70, COCO class IDs car/bus/truck (2/5/7), clip/ignore-region rule and all three tracker configurations are locked to the development comparison. The tracker adapter resets state per sequence and repeat, preserving independent identity spaces. ByteTrack uses low-score association, whereas OC-SORT and DeepSORT retain their earlier high-confidence initiation/gating. DeepSORT uses generic packaged MobileNetV2 appearance features, not a vehicle-trained ReID model. Each tracker sees identical cached detections and exact source frame bytes; each is run three times after one discarded warm-up sequence.

TrackEval 1.3.0 computes HOTA averaged over its overlap thresholds, CLEAR MOTA and IDF1 at IoU .50. The pooled result uses TrackEval's native sequence combination of detection and association sufficient statistics; identity IDs are **not concatenated across scenes**. Equal-sequence macro means are separately reported in machine-readable results. FPS measures tracker-update time (including DeepSORT appearance embedding), excluding detector, decoding and visualization. CPU-only PyTorch 2.7.1+cpu, two torch/OpenCV threads, AMD EPYC host; downloads overlapped early runs and timings are host-specific. See [runtime](../eval/benchmarks/detrac_multiscene_runtime.json).

## Primary completed planned slices — 200 frames, 668 retained GT boxes

| Tracker | Pooled HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN | Tracker-only FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OC-SORT | 71.65% | 67.18% | 76.72% | 77.69% | 87.45% | 0 | 0 | 149 | 351.41 |
| ByteTrack | 78.32% | 75.53% | 81.67% | 90.72% | 95.19% | 0 | 8 | 54 | 393.10 |
| DeepSORT | 69.91% | 66.40% | 74.03% | 78.89% | 87.87% | 1 | 4 | 136 | 11.61 |

On the sparse unstable-camera sequence MVI_39031, OC-SORT actually achieved higher HOTA than ByteTrack (84.87% versus 80.31%). On MVI_39211, ByteTrack led (77.61% versus OC-SORT 66.78%). Pooled across these two scenes, its low-score association reduced misses from 149 to 54 versus OC-SORT, adding eight false positives. Because the two scenes are both sunny, this does not establish performance in rain, heavy occlusion or night. [Full completed-slice evidence](../eval/benchmarks/detrac_completed_test_slices_results.json).


## Exploratory available-prefix comparison — 270 frames, 1,049 GT boxes

This pooled result includes the shortened 70-frame MVI_40701 prefix; it is not the originally frozen 500-frame evaluation.

| Tracker | Pooled HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN | Tracker-only FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OC-SORT | 80.72% | 76.27% | 86.07% | 85.32% | 92.12% | 0 | 5 | 149 | 374.88 |
| **ByteTrack** | **84.34%** | **81.09%** | **88.52%** | **93.61%** | **96.74%** | 0 | 13 | **54** | 416.67 |
| DeepSORT | 78.09% | 74.24% | 82.82% | 84.75% | 91.57% | 1 | 9 | 150 | 9.74 |

All reported accuracy metrics were identical across the three replays. Tracker-only timing was measured independently from the detector. Actual detector wall speed across the three sequences ranged from **2.37 to 4.69 FPS** on this cloud CPU, so there is no demonstrated real-time end-to-end inference claim.

| Sequence | Retained GT boxes | OC-SORT HOTA | ByteTrack HOTA | DeepSORT HOTA |
|---|---:|---:|---:|---:|
| MVI_39031 (100) | 163 | **84.87%** | 80.31% | 78.47% |
| MVI_39211 (100) | 505 | 66.78% | **77.61%** | 66.78% |
| MVI_40701 (70) | 381 | **94.05%** | 93.60% | 90.38% |

OC-SORT won on two sequences, but ByteTrack achieved the stronger pooled and equal-scene macro result. The largest difference occurred in MVI_39211, where ByteTrack's false negatives were 45 versus OC-SORT's 141. In the shorter cloudy prefix both had zero missed GT boxes and five false positives, so their HOTA difference is driven by localization/association quality rather than detection coverage. These results are consistent with low-score association being valuable when detection confidence is weak, not proof of its dominance in all settings. The one DeepSORT ID switch occurred in MVI_39211. Low IDSW alone still does not establish accuracy.

### Detection-only diagnostic (available 270 frames)

| Confidence floor | Precision @ IoU .5 | Recall @ IoU .5 | Missed GT boxes |
|---|---:|---:|---:|
| .05 | 68.56% | 100% | 0 |
| .10 | 77.25% | 100% | 0 |
| .30 | 92.93% | 99.05% | 10 |
| .60 | 99.16% | 90.18% | 103 |

These are framewise one-to-one matches, not mAP. Unlike the initial development slice, high-confidence recall was fairly high across the available test clips. Neither this observation nor the reported metrics were used to tune thresholds. The full results retain every per-sequence metric and repeat, pooled and macro estimates, data provenance, and per-sequence speed: [available-prefix machine-readable report](../eval/benchmarks/detrac_available_test_prefixes_results.json).

## Reproduce

Use the separate tracker and audit environments described in the development report. Preserve the frozen checkpoint and all package/config versions.

```bash
# If access becomes available, reproduce the originally intended all-five test.
python -m eval.fetch_detrac_test_slices --plan eval/benchmarks/detrac_multiscene_plan.json --output benchmark_runs/full --manifest benchmark_runs/full_manifest.json
python -m eval.run_multiscene --plan eval/benchmarks/detrac_multiscene_plan.json --manifest benchmark_runs/full_manifest.json --root benchmark_runs/full --weights benchmark_runs/weights/yolov8n.pt
.audit-venv/bin/python -m eval.aggregate_multiscene --plan eval/benchmarks/detrac_multiscene_plan.json --manifest benchmark_runs/full_manifest.json --root benchmark_runs/full --output benchmark_runs/full_results.json

# To reproduce exactly the data available for this report (separate scope).
python -m eval.fetch_detrac_test_slices --plan eval/benchmarks/detrac_available_test_prefixes_plan.json --output benchmark_runs/available --manifest benchmark_runs/available_manifest.json
python -m eval.run_multiscene --plan eval/benchmarks/detrac_available_test_prefixes_plan.json --manifest benchmark_runs/available_manifest.json --root benchmark_runs/available --weights benchmark_runs/weights/yolov8n.pt
.audit-venv/bin/python -m eval.aggregate_multiscene --plan eval/benchmarks/detrac_available_test_prefixes_plan.json --manifest benchmark_runs/available_manifest.json --root benchmark_runs/available --output benchmark_runs/available_results.json
.audit-venv/bin/python -m unittest discover -s tests -v
```

Use separate output roots when running both experiments so longer frame slices cannot overwrite the shorter experiment. The evaluator rejects incomplete manifests and changed frame, annotation, cache or tracker hashes/configurations. The 25 regression tests passed, including sequence-independent identity and combined-count fixtures. Next completion target is the remaining planned high-density/cloudy and rainy slices, then more difficult full scenes (long occlusions, night), a broader split, and independently labelled behavior/lane evaluation. No production or autonomous-driving claims.
