# 🚗 TrafficIntelligence

### Multi-Object Tracking and Traffic Behavior Analysis in Dense Traffic

A computer-vision system for **vehicle detection, multi-object tracking, occlusion analysis, lane consistency monitoring, and risk-aware traffic behavior analysis** in highway and dense-traffic scenarios.

Built with **YOLOv8, OC-SORT, OpenCV, Python, and Flask**, the system processes traffic video, maintains vehicle identities, records tracking events, analyzes vehicle behavior using transparent heuristics, and presents the results through an interactive analytics dashboard.

> **Project Status:** Research / academic prototype
> **Behavior prediction and planning:** Explainable rule-based heuristics, not trained prediction models.

---

## 📸 Project Showcase

### 1. Detection & Multi-Object Tracking

The original traffic scene compared with the YOLOv8 + OC-SORT tracking output.

![Original vs YOLO + OC-SORT Tracking](docs/images/tracking-comparison.png)

---

### 2. Traffic Intelligence Dashboard

The Flask dashboard provides an overview of occlusions, recoveries, behavior evaluations, safety advisories, lane observations, and audit information.

![Traffic Intelligence Dashboard](docs/images/dashboard.png)

---

### 3. Generated Analysis Logs

The system produces structured analysis logs for prediction, planning, and occlusion events.

![Generated Analysis Logs](docs/images/analysis-logs.png)

---

## 🧠 System Pipeline

The system follows an integrated **Perception → Prediction → Planning** pipeline.

```text
                 Traffic Video
                      │
                      ▼
              ┌───────────────┐
              │    YOLOv8     │
              │    Detection  │
              └───────┬───────┘
                      │
                      ▼
              ┌───────────────┐
              │   OC-SORT     │
              │    Tracking   │
              └───────┬───────┘
                      │
                      ▼
          ┌─────────────────────────┐
          │ Occlusion & Lane Checks │
          └────────────┬────────────┘
                       │
                       ▼
              ┌────────────────┐
              │    Behavior    │
              │    Analysis    │
              └───────┬────────┘
                      │
                      ▼
              ┌────────────────┐
              │ Risk-Sensitive │
              │    Planning    │
              └───────┬────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Analytics Dashboard│
             └──────────────────┘
```

---

## 🔍 Key Features

### 🚘 Vehicle Detection

Uses **YOLOv8** to detect vehicles in traffic video frames.

The system identifies objects such as:

* Cars
* Trucks
* Buses
* Motorcycles

---

### 🎯 Multi-Object Tracking

Uses **OC-SORT through BoxMOT** to maintain vehicle identities across frames.

The tracking stage generates:

* Bounding boxes
* Track IDs
* Vehicle trajectories
* Frame-level tracking information

---

### 👁️ Occlusion-Aware Tracking

The system records vehicle tracking state transitions to identify temporary occlusions and subsequent reappearances.

This helps analyze situations where vehicles temporarily disappear from the detector or tracker.

---

### 🛣️ Lane Consistency Analysis

Vehicle trajectories are checked against lane regions to identify potentially inconsistent movements or implausible lane transitions.

The system records lane observations for later analysis through the dashboard.

---

### 🧠 Behavior Analysis

Vehicle motion and lane information are used to estimate possible behavior such as:

* Continue in the same lane
* Lane change
* Slow down

These are **explainable heuristic scores**, not calibrated probabilities from a trained behavior-prediction model.

---

### ⚠️ Risk-Sensitive Planning

Behavior signals are converted into rule-based safety advisories.

Example risk levels:

* Low
* Medium
* High

Example advisories include:

* Maintain speed
* Prepare to slow down
* Increase following distance

This module is intended for **traffic analysis and decision-support visualization**, not real-world autonomous vehicle control.

---

## ⚙️ Technologies Used

| Technology | Purpose               |
| ---------- | --------------------- |
| Python     | Core implementation   |
| YOLOv8     | Vehicle detection     |
| OC-SORT    | Multi-object tracking |
| BoxMOT     | Tracker integration   |
| OpenCV     | Video processing      |
| NumPy      | Numerical operations  |
| Pandas     | Data analysis         |
| Flask      | Analytics dashboard   |

---

## 📁 Project Structure

```text
TrafficIntelligence/
│
├── boxmot/
│   └── ...                    # Tracking framework
│
├── eval/
│   ├── evaluate_metrics.py    # Occlusion/event evaluation
│   └── ANNOTATION_GUIDE.md    # Ground-truth evaluation guide
│
├── external_videos/
│   └── ...                    # External traffic inputs
│
├── logs/
│   └── ...                    # Analysis logs
│
├── static/
│   └── ...                    # Dashboard styling/assets
│
├── templates/
│   └── dashboard.html         # Dashboard interface
│
├── docs/
│   └── images/
│       ├── tracking-comparison.png
│       ├── dashboard.png
│       └── analysis-logs.png
│
├── dashboard.py               # Flask analytics dashboard
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/MettuSidharth/TrafficIntelligence.git
cd TrafficIntelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the analytics dashboard

```bash
python dashboard.py
```

Then open:

```text
http://127.0.0.1:5000
```

---

The dashboard reads saved runs under `boxmot/runs/`. Run-specific CSVs
and `occlusion_log.json` belong in the same run directory. Older shared logs
under `logs/` are not associated automatically: regenerate the run, or copy a
legacy log only if you can verify which run produced it.

To run the dashboard regression tests without installing model dependencies:

```bash
python -m pip install "Flask>=3,<4"
python -m unittest discover -s tests -v
```

## 📊 Outputs

For a local video, annotated exports use its source frame rate automatically.
When processing every Nth frame with `--vid-stride N`, the export uses source
FPS divided by N to preserve playback speed. Use `--fps` to override the final
export rate. If the source rate cannot be read, the exporter falls back to 30 FPS.

### 🎥 Annotated Tracking Videos

The tracking pipeline produces annotated videos containing:

* Vehicle bounding boxes
* Unique vehicle IDs
* Tracking information
* Vehicle trajectories
* Occlusion-related information

---

### 📄 Analysis Logs

The system generates structured logs that can be used for traffic analysis.

Typical outputs include:

| Log                       | Purpose                           |
| ------------------------- | --------------------------------- |
| `prediction_log.csv`      | Vehicle behavior analysis         |
| `planning_log.csv`        | Risk levels and safety advisories |
| `lane_validation_log.csv` | Lane consistency observations     |
| `occlusion_log.json`      | Occlusion and reappearance events |

These logs provide an auditable record of the analysis pipeline.

---

## 📈 Evaluation

The current evaluator validates **event ordering** for occlusion recovery.
Pass the selected run's log explicitly: `python eval/evaluate_metrics.py --log boxmot/runs/<run>/occlusion_log.json`.

A recovery is counted only when an `occluded` event is followed by a `reappeared` event for the same tracking ID.

The current evaluation **does not claim true tracking accuracy or ID-switch accuracy**.

Metrics such as:

* HOTA
* MOTA
* IDF1
* ID switches
* Precision
* Recall

require a held-out dataset with annotated ground truth.

To report those metrics properly, the output tracker results should be compared against ground-truth annotations using an appropriate MOT evaluation protocol.

---

## 🔬 Research Direction

The project is designed as an integrated perception-to-analysis pipeline rather than only a vehicle detector.

The main research direction combines:

```text
Detection
    ↓
Multi-Object Tracking
    ↓
Occlusion Analysis
    ↓
Lane Consistency
    ↓
Behavior Analysis
    ↓
Risk-Aware Planning
```

This allows the project to move beyond simply drawing bounding boxes and instead generate structured information about traffic behavior.

---

## 🚧 Current Limitations

The current implementation has several limitations:

* Behavior prediction uses rule-based heuristics.
* Risk assessment uses transparent rules rather than a trained risk model.
* Ground-truth-based tracking metrics have not yet been established.
* Occlusion analysis currently focuses on tracker state transitions.
* Real-world vehicle control is outside the scope of this prototype.
* Performance depends on video quality, camera viewpoint, detection quality, and traffic density.

These limitations are intentionally documented to avoid overstating experimental results.

---

## 🚀 Future Work

Potential improvements include:

* Real-time traffic monitoring using live camera streams
* Multi-camera vehicle tracking
* Learning-based behavior prediction
* Automated lane detection
* Ground-truth-based MOT evaluation
* HOTA / MOTA / IDF1 benchmarking
* Improved occlusion re-identification
* Integration with roadside sensors
* Advanced trajectory prediction
* Real-time traffic risk visualization

---

## 👨‍💻 Author

**Siddharth Mettu**

CSE – Artificial Intelligence & Machine Learning
B. V. Raju Institute of Technology

---

## ⚠️ Disclaimer

This project is a **research / academic prototype** intended for traffic analysis, experimentation, and visualization.

The behavior prediction and planning modules are rule-based demonstrations and should **not be used for real-world vehicle control or safety-critical decisions**.
