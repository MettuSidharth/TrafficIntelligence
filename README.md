🚗 Multi-Object Tracking and Navigation in Dense Traffic
📌 Overview

This project is a computer-vision prototype for multi-object vehicle tracking and traffic behavior analysis in highway and dense-traffic scenarios. It combines vehicle detection, tracking, occlusion state logging, lane-region consistency checks, and rule-based safety advisories in one pipeline.

The framework uses YOLOv8 for vehicle detection and an OC-SORT-compatible BoxMOT tracker. The lane, behavior, and planning modules are transparent heuristics: they support exploration and visualization, but are not trained prediction models.

The system produces annotated tracking videos and structured CSV logs, enabling both visual interpretation and quantitative traffic analysis.

🧠 System Pipeline

The proposed system follows a three-stage pipeline:

1️⃣ Perception

The perception stage detects and tracks vehicles in traffic videos.

Key components:

YOLOv8 for real-time vehicle detection

OC-SORT tracker for maintaining vehicle identities

Occlusion-aware tracking module for recovering temporarily hidden vehicles

Lane-region consistency logging for diagnosing implausible jumps

This stage produces trajectories and diagnostic event logs. Accuracy must be verified against annotated ground truth.

2️⃣ Behavior Prediction

The prediction module analyzes vehicle motion and lane information to estimate future behavior probabilities.

Possible predicted behaviors include:

Continue in the same lane

Lane change

Slow down

The probabilities are explainable heuristic scores based on recent lane and speed changes; they are not calibrated probabilities.

3️⃣ Risk-Sensitive Planning

Predicted behaviors are converted into risk-aware safety advisories.

Risk levels include:

Low Risk

Medium Risk

High Risk

Example advisories:

Maintain speed

Prepare to slow down

Increase following distance

This module is a decision-support demonstration and must not be used for real-world vehicle control.

⚙️ Technologies Used

Python

YOLOv8 (Object Detection)

OC-SORT (Multi-Object Tracking)

OpenCV

NumPy

Pandas

Flask

## Run locally

Create a Python 3.9–3.12 environment, then install the project dependencies:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
python dashboard.py
```

Check the latest occlusion event log without making unsupported ID-switch claims:

```bash
python eval/evaluate_metrics.py
```

BoxMOT accepts sources such as `traffic.mp4`; see `boxmot --help` for the tracker command and options.

📊 Outputs
🎥 Annotated Output Videos

The system produces videos showing:

Vehicle bounding boxes

Unique vehicle IDs

Trajectories

Occlusion recovery status

📄 CSV Log Files

The system generates structured logs for analysis:

File	Description

tracking.csv	Frame-wise vehicle tracking data

prediction.csv	Predicted vehicle behaviors

planning.csv	Risk level and safety advisory

These logs allow detailed traffic behavior analysis and system evaluation.

📈 Evaluation

The included evaluator validates event ordering only: it counts an occlusion recovery only when an `occluded` event is followed by a `reappeared` event for the same ID. It does not calculate real tracking accuracy or ID switches.

To report HOTA, MOTA, IDF1, ID switches, precision, or recall, label a held-out video in MOTChallenge format and compare the saved tracker output with the labels. Follow [the annotation and evaluation guide](eval/ANNOTATION_GUIDE.md). Do not publish accuracy values until this ground-truth evaluation has been completed.

🚀 Future Work

Potential improvements include:

Real-time traffic monitoring using live video streams

Multi-camera traffic tracking systems

Integration with roadside sensors

Learning-based behavior prediction models

Automated lane detection for improved motion analysis

These enhancements can further improve traffic intelligence and safety analysis.
