# Repeat verification — 26 Dec 2026

This follow-up checks changed inputs, larger logs and run selection. It does not replace the earlier model benchmark.

## Dashboard defect and fix

A new test with two distinct analytics runs (`batch` and `batch/child`) reproduced a real mismatch: recursive video discovery returned a newer video from the child while displaying the parent's logs. It also considered a directory named `folder.mp4` and a symbolic link leading to another run as playable videos. Selection now accepts real video files within the selected run, rejects temporary artifacts and excludes distinct nested analytics runs. Nested media folders that are not separate analytics runs remain usable.

The eight new automated tests include parent/child and sibling isolation, missing video, nested media, byte-range delivery, traversal rejection, symlink isolation, 5,000 CSV rows versus the 250-row UI preview, 1,000 simulated identities with mixed occlusion transitions, and an exact 100-frame × 20-object metric fixture. Four regression tests failed before the fix; all 33 tests (25 existing + 8 new) passed afterward.

Run independently:

```sh
python -m unittest discover -s tests -v
```

## Retained benchmark verification

Recomputed the **existing** 270 annotated-frame, three-sequence partial benchmark from its retained GT, detector, tracker predictions and verified archived manifests, including the three prior repetitions. HOTA: OC-SORT 80.72%, ByteTrack 84.34%, DeepSORT 78.09%; same as the recorded results. This is a re-scoring of existing output, not a new detector run or a new dataset. The planned 500-frame test remains incomplete; no unavailable data was fetched.

All four existing portfolio demo clips (MP4 H.264 + WebM VP9, original and tracked) were decoded end-to-end without error: 100 frames each, 640×360, 10 fps. Browser interaction timed out; this is media integrity verification, not a new browser/device playback claim.
