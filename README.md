# 🚗 TrafficIntelligence

### Multi-Object Tracking and Traffic Behavior Analysis in Dense Traffic

A computer-vision system for **vehicle detection, multi-object tracking, occlusion analysis, lane consistency monitoring, and risk-aware traffic behavior analysis** in highway and dense-traffic scenarios.

Built with **YOLOv8, OC-SORT, OpenCV, Python, and Flask**, the system processes traffic video, maintains vehicle identities, records tracking events, analyzes vehicle behavior using transparent heuristics, and presents the results through an interactive analytics dashboard.

> **Project Status:** Research/academic prototype
> **Behavior prediction and planning:** Explainable rule-based heuristics, not trained prediction models.

---

## 🎥 Demo

> **Live Demo:** Coming soon
> **Demo Video:** Coming soon

A demonstration video and live dashboard will be added here once the deployment is finalized.

---

## 📸 Dashboard Preview

<!-- Add screenshots here after capturing them -->

| Tracking Dashboard       | Tracked Output               |
| ------------------------ | ---------------------------- |
| Add dashboard screenshot | Add tracked-video screenshot |

| Occlusion Analysis | Safety & Behavior Analysis |
| ------------------ | -------------------------- |
| Add screenshot     | Add screenshot             |

---

## 🎯 What Does This Project Do?

Traffic videos contain multiple vehicles that need to be detected and tracked consistently over time. Dense traffic creates additional challenges such as:

* Vehicle occlusion
* Identity switches
* Temporary disappearance of vehicles
* Implausible lane transitions
* Complex vehicle interactions

**TrafficIntelligence** combines several processing stages into one pipeline:

```text
Traffic Video
      │
      ▼
┌───────────────┐
│    YOLOv8     │
│   Detection   │
└───────┬───────┘
        ▼
┌───────────────┐
│    OC-SORT    │
│    Tracking   │
└───────┬───────┘
        │
        ├──────────────┐
        ▼              ▼
┌───────────────┐  ┌───────────────┐
│   Occlusion   │  │ Lane-Region   │
│    Analysis   │  │  Consistency  │
└───────┬───────┘  └───────┬───────┘
        │                  │
        └────────┬─────────┘
                 ▼
       ┌──────────────────┐
       │ Behavior Analysis│
       │   & Heuristics   │
       └────────┬─────────┘
                ▼
       ┌──────────────────┐
       │ Risk Assessment  │
       │ & Safety Signals │
       └────────┬─────────┘
                ▼
       ┌──────────────────┐
       │ Flask Analytics  │
       │    Dashboard     │
       └──────────────────┘
```

---

## ✨ Key Features

### 🎯 Vehicle Detection

Uses **YOLOv8** to detect vehicles in traffic footage.

### 🚘 Multi-Object Tracking

Uses an **OC-SORT-compatible tracker through BoxMOT** to maintain vehicle identities across frames.

### 👁️ Occlusion-Aware Tracking

Records vehicle occlusion states and tracks reappearance events to analyze whether temporarily hidden vehicles return under the same identity.

### 🛣️ Lane Consistency Analysis

Uses lane-region information to identify potentially implausible vehicle transitions and tracking behavior.

### 🧠 Behavior Analysis

Analyzes recent vehicle motion and lane information to estimate heuristic behavior scores such as:

* Continue in lane
* Lane change
* Slow down

These are **explainable heuristic scores and are not calibrated probabilities**.

### ⚠️ Risk-Sensitive Safety Advisories

Converts behavior signals into rule-based risk levels:

* Low Risk
* Medium Risk
* High Risk

Example advisories include:

* Maintain speed
* Prepare to slow down
* Increase following distance

These outputs are intended for **analysis and decision-support visualization**, not real-world vehicle control.

### 📊 Analytics Dashboard

The Flask dashboard provides views for:

* Overview
* Tracked video
* Occlusion analysis
* Safety signals
* Lane checks
* Behavior predictions
* Event logs

---

## 🧠 System Pipeline

### 1. Perception

The perception stage processes traffic video using:

* YOLOv8 vehicle detection
* OC-SORT multi-object tracking
* Occlusion-aware tracking
* Lane-region consistency logging

The output includes vehicle trajectories, identities, and diagnostic events.

### 2. Behavior Analysis

The system analyzes vehicle motion and lane information to estimate heuristic behavior scores.

Possible behaviors include:

* Keep lane
* Lane change
* Slow down

These scores are transparent rule-based signals rather than outputs from a trained behavior-prediction model.

### 3. Risk-Sensitive Planning

Behavior signals are converted into rule-based safety advisories.

Example:

```text
Vehicle behavior
       ↓
Risk assessment
       ↓
Low / Medium / High Risk
       ↓
Safety advisory
```

This module is a **decision-support demonstration** and should not be used for autonomous vehicle control.

---

## 🛠️ Tech Stack

| Technology | Purpose               |
| ---------- | --------------------- |
| Python     | Core implementation   |
| YOLOv8     | Vehicle detection     |
| OC-SORT    | Multi-object tracking |
| BoxMOT     | Tracking framework    |
| OpenCV     | Video processing      |
| NumPy      | Numerical processing  |
| Pandas     | Data analysis         |
| Flask      | Analytics dashboard   |

---

## 📁 Project Structure

```text
TrafficIntelligence/
│
├── boxmot/
│   └── runs/
│       └── ...
│
├── eval/
│   ├── evaluate_metrics.py
│   └── ANNOTATION_GUIDE.md
│
├── external_videos/
│   └── ...
│
├── logs/
│   └── ...
│
├── templates/
│   └── dashboard.html
│
├── static/
│   └── ...
│
├── dashboard.py
├── requirements.txt
├── README.md
├── .gitignore
└── ...
```

Generated videos, CSV outputs, and run artifacts are excluded from version control where appropriate.

---

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/MettuSidharth/TrafficIntelligence.git
cd TrafficIntelligence
```

### 2. Create a Python environment

Python **3.9–3.12** is recommended for this project.

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the dashboard

```bash
python dashboard.py
```

Open:

```text
http://127.0.0.1:5000
```

---

## 📊 Outputs

### 🎥 Annotated Tracking Videos

The tracking pipeline can produce annotated videos containing:

* Vehicle bounding boxes
* Vehicle IDs
* Tracking information
* Trajectory information
* Occlusion-related visualization

### 📄 Structured Logs

The system produces structured logs for downstream analysis, including:

* Prediction logs
* Planning/risk logs
* Lane validation logs
* Occlusion event logs

These logs support visualization, auditing, and further evaluation.

---

## 📈 Evaluation

The current evaluator focuses on **occlusion-event ordering**.

An occlusion recovery is counted when an:

```text
occluded
    ↓
reappeared
```

event occurs for the same vehicle ID.

The current evaluator **does not calculate true tracking accuracy or ID-switch accuracy**.

Therefore, this project does not currently claim benchmark values for:

* HOTA
* MOTA
* IDF1
* ID switches
* Precision
* Recall

To perform those evaluations, a held-out video should first be annotated in a compatible ground-truth format and the tracker output should then be compared against those annotations.

See:

[Annotation & Evaluation Guide](eval/ANNOTATION_GUIDE.md)

---

## ⚠️ Current Limitations

This project is an academic/research prototype and has several known limitations:

* Behavior prediction uses transparent heuristics rather than a trained model.
* Behavior scores are not calibrated probabilities.
* Risk assessment is rule-based.
* Current evaluation does not establish benchmark tracking accuracy.
* Lane analysis depends on the configured lane regions.
* The system has not been validated for real-world autonomous vehicle control.

These limitations are intentionally documented so that the current capabilities of the system are not overstated.

---

## 🔮 Future Work

Potential extensions include:

* Real-time traffic monitoring
* Learning-based vehicle behavior prediction
* Automated lane detection
* HOTA/MOTA/IDF1 benchmark evaluation
* Improved occlusion recovery
* Multi-camera vehicle tracking
* Integration with roadside sensors
* More robust trajectory and risk modeling
* Deployment for large-scale traffic monitoring

---

## 📚 Research & Documentation

The project is designed as an experimental platform for exploring:

* Multi-object tracking
* Vehicle perception
* Occlusion handling
* Traffic behavior analysis
* Lane consistency
* Risk-aware traffic intelligence

The system currently prioritizes **explainability and integrated visualization** over claiming production-level autonomous driving performance.

---

## 👨‍💻 Author

**Sidharth Mettu**

BVRIT — CSE (AI & ML)

GitHub: [@MettuSidharth](https://github.com/MettuSidharth)

---

## ⚠️ Disclaimer

This project is an academic/research prototype.

The behavior, risk, and planning modules are intended for experimentation, visualization, and decision-support analysis. They should **not** be used to control real vehicles or make safety-critical driving decisions.
