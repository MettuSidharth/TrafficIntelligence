# TrafficIntelligence — technical audit (25 December 2026)

**Status:** academic computer-vision and traffic-analysis prototype. This document records the initial audit; a subsequent [real 100-frame UA-DETRAC development experiment](TRACKER_BENCHMARK.md) is now available. A subsequent [partial sequence-disjoint test comparison](MULTISCENE_BENCHMARK.md) covers 270 available frames across three original test sequences; the planned 500-frame comparison remains incomplete. Audit baseline: `3ba3a5c75487cea5ec1bde06bd7c06f8905078b3`. The work below distinguishes code inspection, old local records, new synthetic regression tests, and future real experiments. The risk signals are not validated safety advice or vehicle control.

## Problem and motivation

Vehicles crossing, bunching together, or briefly disappearing can cause a tracker to lose identities. The project explores making detections auditable with vehicle IDs, trajectories, missing/reappearing events, lane-band consistency and explainable behavior scores, rather than presenting only detection boxes.

## Implemented architecture

```mermaid
flowchart TD
  V["Recorded traffic video"] --> D["YOLOv8 detector · image-space boxes"]
  D --> T["BoxMOT tracker · OC-SORT in original demo"]
  T --> O["Missing / reappearance / expiry state"]
  T --> L["Three vertical image bands · not calibrated lanes"]
  T --> B["Image displacement + lane changes → heuristic scores"]
  L --> B
  B --> A["Rule-based risk label / advisory · no vehicle control"]
  O --> R["Run-scoped event JSON + completion status"]
  L --> R2["Per-run CSV logs"]
  B --> R2
  A --> R2
  T --> U["Annotated video"]
  R --> F["Flask dashboard · guarded run selection"]
  R2 --> F
  U --> F
  X["Preprocessed annotated MOT GT + tracker exports"] --> E["TrackEval: HOTA, CLEAR, Identity"]
  E --> J["Reproducible evaluation JSON"]
```

The benchmark path is intentionally separate from the dashboard. The first real development comparison is documented in [TRACKER_BENCHMARK.md](TRACKER_BENCHMARK.md).

### Technologies and contributions

- Existing learned detector: Ultralytics YOLOv8n. OC-SORT via BoxMOT (vendored upstream, AGPL-3.0). A separate DeepSORT baseline tree is retained with its own upstream license; it is not the same as StrongSORT. ByteTrack is available through the BoxMOT factory, but its comparative performance is unmeasured.
- Project-specific integration: traffic-video ingestion, tracking callback, custom occlusion lifecycle, lane-band validation, heuristic behavior/risk modules, overlays, per-run logs and Flask dashboard. These are the integration/design contributions shown by this repository; the underlying detector, tracker and evaluation algorithms are established third-party models. Review the original project history and personal work log to distinguish individual author contributions from AI-assisted improvements.
- No evidence was found of training a new detector, calibrated probabilistic model, real-world lane detection, or vehicle-control policy.

## What the audit actually checked

Read the public source and the local project checkout, both at the same baseline revision. Three local videos were readable with OpenCV:

| Local video | Frames | FPS | Resolution |
|---|---:|---:|---|
| traffic.mp4 | 377 | 12.5 | 768 × 432 |
| highway_traffic-1.mp4 | 1,275 | 29.97 | 1920 × 1080 |
| highway_traffic-2.mp4 | 2,750 | 23.98 | 3840 × 2160 |

Videos, weights, and old logs are deliberately not added to GitHub. The old analytics dashboard responded to four baseline routes with HTTP 200; requesting an unrecognised analysis directory with no known source (`/?run=exp`) returned HTTP 500 because `source_video_for_run` can return None. The two highway pages rendered about 6.93 MB and 7.28 MB of HTML on the local machine.

Ran the original event-consistency tool on the two legacy local JSON files:

| Legacy log | Raw rows | Starts | Recovered | Unresolved | Duplicate-state rows | Invalid returns |
|---|---:|---:|---:|---:|---:|---:|
| Smaller | 608 | 4 | 0 | 4 | 569 | 35 |
| Original | 24,365 | 1,711 | 1,668 | 43 | 16,748 | 4,238 |

These are **old, internally suspect tracker-state logs**, not ground truth; never quote 0% or 97.5% as tracking accuracy. The original app selected a run for CSV/video but read one shared occlusion JSON for every run. The flush function was defined, but not called at the observed end-of-run lifecycle. A previously completed empty log could also leave stale data. The new code writes a per-run status and atomically finalizes events; the dashboard excludes missing, running, interrupted, failed, disabled and mismatched results rather than interpreting them as zeros.

The three videos had no matching identity-labelled truth files in the inspected project tree. The repository includes tiny **pedestrian** MOT17 fixture data in upstream BoxMOT, which is not a vehicle evaluation set. The local Python 3.11.9 environment reported BoxMOT 16.0.9, Ultralytics 8.4.144, torch 2.14.0, Flask 3.1.3. Windows blocked the existing torch DLL under Application Control (WinError 4551). Live inference on that machine was **not run** in this audit; no security change was attempted. At the initial audit the cloud detector was unavailable; the subsequent isolated cloud CPU environment ran the real benchmark and full engine smoke successfully.

## Highest-value engineering improvements

| Priority | Finding | Remedy / status |
|---|---|---|
| P0 | Mixed run evidence, no reliable flush, crash on missing source | Implemented run isolation, atomic completion marker, missing-source guard and allowlisted runs; regression tested. Full real engine smoke passed on the 100-frame development slice; 17 occlusion records, no duplicate-state rows or invalid reappearances. |
| P0 | No ground-truth metrics | Implemented TrackEval adapter with strict IDs, frames, boxes, input hashes and explicit data provenance; synthetic fixture verified. Real 100-frame development comparison and 270-frame partial test-sequence comparison complete; broader held-out coverage pending. |
| P1 | Huge HTML due to rendering every log row | Bounded table preview to 250 rows while keeping full totals and downloads. Measured in controlled synthetic request experiment. |
| P1 | DeepSORT vs OC-SORT vs ByteTrack not comparable as originally wired | Use common detector cache and independent tracker adapters on the same sequences. Implemented and executed detector-fixed independent tracker replays, including DeepSORT MobileNetV2. Partial multi-scene evaluation completed; high-density/cloudy and rainy scenes unavailable. |
| P1 | Image-space lane bands and speed heuristics | Add scene-specific lane ROI/polygon geometry, bottom-center anchor, timestamp-normalized motion and unknown-state handling. Evaluate with labelled transitions before claiming real-world behavior. Pending. |
| P2 | Deployment and source organization | Separate upstream code and custom modules; pin runtime; add source/dataset checksums, fresh-install CI and real demo. Initial lightweight CI supplied. |
| P2 | Need personal contribution verification | Reproduce one run yourself, explain association and limitations, and make an independently reasoned modification. |

### Fair detector-fixed tracker comparison

1. Select documented, licensed UA-DETRAC sequences for development and held-out evaluation (split by sequence, not neighboring frames); retain original annotations, frame numbers and ignore regions. For the first small experiment choose contrasting density, occlusion and camera viewpoints. Never treat the tiny pedestrian MOT fixtures as vehicle results.
2. Freeze a YOLOv8 weights hash, image size, NMS IoU, class filter (COCO car, motorcycle, bus, truck) and low detection confidence floor. Exactly the same decoded frames and detections go to each tracker. Preserve low-score candidates for ByteTrack; score thresholds may be algorithm-specific, tuned only on development data.
3. Replay OC-SORT, DeepSORT and ByteTrack with separate state per sequence, recorded versions/configurations, same hardware/precision and frame stride. DeepSORT requires appearance descriptors from the same frames; record ReID model and time separately. Retain a fair published/default-config run and a separate development-tuned run if useful.
4. Export actual post-tracker identity + box rows, not the detector's `--save-txt` output. Use one-based source frame indices and full frame counts. Account for ignored detections and labelled ROI according to the dataset rules. The supplied adapter computes a **preprocessed class-agnostic MOT comparison**; it does not implement the official UA-DETRAC PR-MOT protocol. Do not claim an official challenge score.
5. Run the same TrackEval version on all outputs and compare HOTA (detection + association), MOTA (misses, false positives, ID switches), IDF1, ID switches, FP, FN, DetA and AssA. Report per-sequence and aggregate with explicit aggregation. For speed, time decoding, detector, association (+ ReID), visualization/IO and end-to-end separately; warm up, synchronize GPU, repeat and report median FPS and p95 latency with hardware.
6. Retain raw manifests, config, GT/prediction SHA-256 and command; inspect representative failure frames. Never tune on final held-out GT. No trained behavior or safety claims without separate labels/calibration.

## Reproducible regression tests and measured results

Executed on Python 3.12 and TrackEval 1.3.0 in a fresh cloud audit environment. **23 regression tests passed**, covering dashboard routes and preview cap, run isolation/empty/partial/corrupt artifacts, state transitions and metric fixtures.

| Explicitly synthetic 2-frame / 2-ID input | HOTA | DetA | IDF1 | MOTA | ID switches |
|---|---:|---:|---:|---:|---:|
| Perfect fixture | 100% | 100% | 100% | 100% | 0 |
| Deliberate identity swap, identical boxes | 57.74% | 100% | 50% | 50% | 2 |

The synthetic result proves the evaluator detects identity failure even with flawless localization. It says nothing about actual OC-SORT, DeepSORT or ByteTrack accuracy.

On a synthetic 1,000-row prediction log, seven warmed Flask test-client requests per version produced 196,305 → 55,619 HTML bytes (**71.67% smaller**) and median request time 23.845 → 12.553 ms in the observed run. This is a single-machine render experiment, not browser network latency; runtime varies. Full logs remain downloadable. The exact measurement scripts and generated JSON are in `eval/` and `eval/fixtures/`.

| Real tracker | HOTA | MOTA | IDF1 | ID switches | FPS |
|---|---|---|---|---|---|
| OC-SORT | 46.64% | 38.91% | 56.02% | 0 | 284.75 tracker-only |
| DeepSORT | 49.30% | 43.75% | 60.87% | 0 | 3.57 tracker-only |
| ByteTrack | 60.81% | 58.87% | 74.18% | 0 | 266.83 tracker-only |

These subsequent results are for one 100-frame training-sequence development slice, not an official held-out benchmark; see the full method and limitations in [TRACKER_BENCHMARK.md](TRACKER_BENCHMARK.md).

### Run the lightweight audit

```bash
python -m venv .audit-venv
# Windows: .audit-venv\Scripts\activate
# Linux/macOS: source .audit-venv/bin/activate
python -m pip install -r requirements-audit.txt
python -m unittest discover -s tests -v
python -m eval.mot_eval --gt eval/fixtures/gt.txt --frames 2 --source-kind synthetic --tracker perfect_fixture eval/fixtures/perfect.txt --tracker id_swap_fixture eval/fixtures/id_swap.txt --output eval/fixtures/synthetic_results.json
python -m eval.dashboard_preview --output eval/fixtures/dashboard_preview_results.json
python dashboard.py
```

The last command starts the real dashboard with an empty state when no run exists; the image/CSV/video playback requires locally produced artifacts. The full detector uses `requirements.txt` in a separate compatible environment (do not conflate the audit OpenCV dependency with the tracker requirements). The subsequent runtime smoke ran the actual YOLO/OC-SORT pipeline on the cloud CPU, produced a readable 100-frame output and a dashboard HTTP 200. A source checkout with full history is needed for the render comparison baseline. Exact observed package versions are recorded in `requirements-audit.lock.txt`; use that file for the same Linux Python 3.12 wheel-compatible environment.

## Interview questions — explain with the actual code

1. How does YOLO differ from an identity tracker? What does each output?
2. Why can a perfect bounding box still produce an ID switch? Explain the two-frame swap fixture.
3. Compare OC-SORT's observation-centric motion handling, DeepSORT's appearance matching, and ByteTrack's low-confidence association.
4. Why must the detector inputs, frames and split be controlled? What counts as data leakage?
5. Explain HOTA versus MOTA and IDF1. Why can HOTA fall with DetA unchanged?
6. How does the occlusion state machine differ from true occlusion ground truth?
7. What caused the original dashboard to show the wrong event log? How do atomic artifact writes and the final status marker help?
8. Why do horizontal image positions not establish actual lane identity or vehicle speed?
9. How would you measure tracker latency without accidentally timing only rendering?
10. What exact improvements are yours to explain, what is upstream, and what still needs validation?

### Primary references

- [UA-DETRAC authors' benchmark page](https://sites.google.com/view/daweidu/projects/ua-detrac)
- [OC-SORT official implementation](https://github.com/noahcao/OC_SORT)
- [DeepSORT official implementation](https://github.com/nwojke/deep_sort)
- [ByteTrack official implementation](https://github.com/FoundationVision/ByteTrack)
- [TrackEval official implementation and supported metrics](https://github.com/JonathonLuiten/TrackEval)
- [BoxMOT upstream](https://github.com/mikel-brostrom/boxmot)
