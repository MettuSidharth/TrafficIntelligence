# Ground-truth evaluation guide

The event evaluator checks whether the application's occlusion state machine is
internally consistent. It does **not** measure real tracking accuracy. To make
accuracy claims, annotate a held-out video and evaluate it against ground truth.

## 1. Create labels

Use CVAT, Label Studio, or Roboflow to label every vehicle in at least 200
representative frames. Include clear traffic, crowding, partial occlusion, lane
changes, and vehicles entering or leaving the scene. Give the same physical
vehicle the same identity throughout the sequence.

Export annotations in MOTChallenge format:

```text
frame,id,left,top,width,height,confidence,class,visibility
1,1,120,80,64,38,1,3,1
```

Keep the annotated video separate from tuning videos. A useful split is 60%
development, 20% validation, and 20% final test.

## 2. Run comparable trackers

Run the same detector, confidence threshold, source video, and frame rate for
the DeepSORT baseline and the BoxMOT tracker. Save each result in MOTChallenge
format. Do not tune settings on the final test split.

## 3. Report results

Use a MOT evaluation package such as TrackEval or motmetrics to report HOTA,
MOTA, IDF1, ID switches, precision, and recall. Include the command used, the
dataset split, and hardware details in the report. Only publish measured values;
do not infer them from occlusion logs.
