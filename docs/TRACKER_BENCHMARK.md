# Detector-fixed MOT comparison — development experiment

**Evidence dated 25 Dec 2026.** This is a real annotated 100-frame slice, not a full official UA-DETRAC test-set score or production/safety validation. The baseline results are a reproducible engineering experiment. See the [first technical audit](TECHNICAL_AUDIT.md) for architecture, initial failures, and interview questions.

## Data and protocol

- Original UA-DETRAC, sequence **MVI_20011**, frames **1–100**, 960×540, 25 FPS. Original **training** sequence, used here as a development slice without fitting or threshold tuning. Camera annotated unstable, sunny.
- Retrieved 100 matching JPEGs and the sequence XML at pinned revision `de18d2110ac93e94f9955029ee20341e4cd5ea61` from the [public SentinelEdge mirror](https://huggingface.co/datasets/kalyan1729/sentineledgedataset/tree/de18d2110ac93e94f9955029ee20341e4cd5ea61/DETRAC). The [UA-DETRAC authors' benchmark](https://sites.google.com/view/daweidu/projects/ua-detrac) is the original source. Cite Wen et al., *UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking*, CVIU 2020, DOI 10.1016/j.cviu.2020.102907. Raw images/labels are not redistributed here.
- One YOLOv8n model, official Ultralytics assets v8.3.0, SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. Ultralytics 8.3.200, image size 640, NMS IoU .70, low confidence floor .05, COCO car/bus/truck (2/5/7), CPU FP32. No retraining.
- Preprocessing: clip boxes to frame; ignore any box whose area overlaps any provided rectangular ignore region by more than 50%. Same rule for annotations, cached detections and final predictions. **This is our explicitly documented class-agnostic ROI protocol, not official UA-DETRAC PR-MOT.** It does not implement all official ignore/truncation or class-specific rules.
- **992** retained GT boxes, **4,615** raw YOLO detections, **1,627** after common ROI filtering. No tuning against these labels before tracker runs.
- Three tracker implementations, same original frame bytes and common detection cache, independent state per run. OC-SORT and ByteTrack from the vendored BoxMOT 16.0.9 source. DeepSORT from deep-sort-realtime 1.3.2 with packaged ImageNet MobileNetV2 embeddings (not the original MARS person-ReID weights). High-confidence initiation threshold .60 for all three; ByteTrack uses additional low-score matches (min_conf .10), OC-SORT's use_byte=false, DeepSORT gates its inputs at .60. This deliberately compares algorithmic low-score policy, not changing the detector or frame sampling.
- 3 measured runs per tracker after a discarded warm-up sequence; CPU only, PyTorch 2.7.1, torch/OpenCV set to 2 threads. Timings measure tracker update, including appearance embedding for DeepSORT; exclude decoding/detection/visualization. Speed is host-dependent. Detector timing is separately measured during cached prediction.

## Recorded results

| Tracker | HOTA | MOTA | IDF1 | ID switches | FP | FN | Tracker-only median FPS | Median p95 update |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OC-SORT | 46.64% | 38.91% | 56.02% | 0 | 0 | 606 | 284.75 | 6.16 ms |
| ByteTrack | **60.81%** | **58.87%** | **74.18%** | 0 | 2 | **406** | 266.83 | 6.36 ms |
| DeepSORT (MobileNetV2) | 49.30% | 43.75% | 60.87% | 0 | 0 | 558 | 3.57 | 623.88 ms |

Metrics were identical across all 3 repeats for each tracker. These numbers are derived from TrackEval 1.3.0 (HOTA averaged over its thresholds; CLEAR / Identity use IoU .50). Source identity, hashes, timings, each repeat's results and exact configs are in [the machine-readable evidence](../eval/benchmarks/detrac_development_results.json), [input hashes](../eval/benchmarks/detrac_sample_manifest.json), and [detector diagnostics](../eval/benchmarks/detrac_detection_diagnostics.json).

**Engineering interpretation:** ByteTrack recovered 200 more matched boxes than OC-SORT on this sample (606 vs 406 misses), though it added two false positives. Zero ID switches is not sufficient evidence of strong tracking when coverage is low. The detection stage on this cloud CPU produced 2.12 wall FPS; median model inference was 195.08 ms. The pipeline is therefore not demonstrated to be real-time on this host, despite fast association-only speeds.

### Why confidence threshold matters

| Fixed confidence cut | Framewise precision (IoU=.5) | Framewise recall | Missed GT boxes |
|---|---:|---:|---:|
| .05 | 58.27% | 95.56% | 44 |
| .10 | 73.32% | 92.24% | 77 |
| .30 | 93.88% | 77.32% | 225 |
| .60 | 100.00% | 46.67% | 529 |

These are detection-only matches, not mAP or tracking metrics. At the .60 cut, the detector has near-perfect precision but misses over half the annotations. A low-score rescue policy is useful on this sample; the results support a targeted development experiment with score gating, not a universal conclusion. Do not use this one clip to select a final tracker or threshold without disjoint held-out sequences and occlusion/density strata.

## Reproduction

Use the lightweight audit Python environment for TrackEval and a **separate** tracker Python environment for BoxMOT and model dependencies. On a cloud Linux Python 3.12 host:

```bash
python -m venv .audit-venv
.audit-venv/bin/python -m pip install -r requirements-audit.txt
python -m venv .tracker-venv
# Optional: use official CPU PyTorch wheels instead of GPU-enabled PyPI wheels.
.tracker-venv/bin/python -m pip install -r requirements-trackers.txt

# 1. Download only the fixed small slice, not the full dataset.
.audit-venv/bin/python -m eval.fetch_detrac_slice --output benchmark_runs/detrac

# 2. Obtain yolov8n.pt from the official Ultralytics v8.3.0 release asset.
#    Verify the SHA-256 listed above; never use an unrelated checkpoint.
.tracker-venv/bin/python -m eval.make_detection_cache --images benchmark_runs/detrac/images --weights benchmark_runs/weights/yolov8n.pt --fps 25 --source-kind development --classes 2 5 7 --output benchmark_runs/detrac/raw_cache.json

# 3. Shared ROI preprocessing, then three independent tracker replays.
.audit-venv/bin/python -m eval.detrac prepare --xml benchmark_runs/detrac/annotation.xml --cache benchmark_runs/detrac/raw_cache.json --output benchmark_runs/detrac/prepared
.tracker-venv/bin/python -m eval.replay_trackers --cache benchmark_runs/detrac/prepared/cache.json --images benchmark_runs/detrac/images --output benchmark_runs/detrac/replay --repeats 3

# 4. Hash-check output files, filter all final predictions by the same ROI,
#    evaluate every repeat, and report metrics and timing separately.
.audit-venv/bin/python -m eval.summarize_detrac --prepared benchmark_runs/detrac/prepared --replay benchmark_runs/detrac/replay --output eval/benchmarks/detrac_development_results.json
.audit-venv/bin/python -m eval.detection_diagnostics --cache benchmark_runs/detrac/prepared/cache.json --gt benchmark_runs/detrac/prepared/gt.txt --output eval/benchmarks/detrac_detection_diagnostics.json

.audit-venv/bin/python -m unittest discover -s tests -v
```

Official weights: [yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt). Use the exact checkpoint and full file per input hash. Supplemental synthetic sequences can be generated using `python -m eval.synthetic_traffic --output benchmark_runs/synthetic`; those are not real road accuracy and deliberately use perturbed simulation GT instead of a learned detector.

### Full pipeline integration smoke
On the same development frames, the original YOLO/OC-SORT engine (without benchmark ROI filtering) completed a real run: 100 decoded output frames, 17 occlusion records (9 starts, 5 returns, 3 expiries, 1 unresolved), zero invalid reappearances or duplicate-state rows, 557 lane records, 114 prediction records and 114 planning records. The dashboard test client returned HTTP 200. These are internal pipeline consistency checks, **not** validated behavior or identity accuracy. See [engine smoke results](../eval/benchmarks/engine_smoke_results.json). All 23 lightweight regression tests passed.

### Known limitations and next tests
At the time of this development experiment: one 4-second clip, custom ROI policy, no independent held-out scenes, no real-world behavior/risk ground truth. The [subsequent partial multi-scene test evaluation](MULTISCENE_BENCHMARK.md) adds 270 annotated test frames across three sequence IDs, without retuning. DeepSORT appearance features are generic ImageNet, not a vehicle-trained ReID model. Detector timing and tracker timing vary by hardware; no local-GPU benchmark because the installed Windows PyTorch DLL is blocked by Application Control. DeepSORT required a compatible setuptools version (pkg_resources is not present in 84.x); the verified requirements pin 80.9.0. No Windows security changes were made. Next high-value work is a scene-disjoint vehicle sample, objectively selected density and occlusion strata, and then calibrated lane-region/track lifecycle experiments.
