# 🚗 Driver Inattention Detection System

A real-time driver monitoring system built with **RT-DETR** (Real-Time Detection Transformer) and **Streamlit** that detects dangerous driving behaviors through computer vision, triggers intelligent voice alerts, and generates downloadable driver risk profile reports.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Model Scope and Limitations](#model-scope-and-limitations)
- [Detected Behaviors](#detected-behaviors)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [WebSocket Server (Production)](#websocket-server-production)
- [Training](#training)
- [Model Comparison](#model-comparison)

---

## Overview

This system processes live webcam feeds or uploaded video files to detect driver inattention in real time. It uses a **sliding window state machine** with asymmetric time gating — fast to trigger danger, slow to recover to safe — to produce smooth, production-grade state transitions without flickering.

Key features:
- Real-time inference via RT-DETR
- 7-class behavior detection with per-class risk levels
- Sliding window state machine (fast trigger / slow recovery)
- Risk-level-differentiated AI voice alerts (non-overlapping, abortable)
- On-frame HUD with state banner, risk indicator, safe driving %, detection ratio bar
- Downloadable Driver Risk Profile CSV after each session

---

## Dataset

The dataset used to train this model is publicly available on Roboflow:

> 🔗 [Driver Inattention Detection Dataset — Roboflow](https://app.roboflow.com/luthfi-zuqmq/driver-inattention-detection/3)

**Dataset summary:**
- ~8,000 training images
- 7 classes: `cigarette`, `closed_eyes`, `drink_or_food`, `hand_near_head`, `inattentive_gaze`, `open_mouth`, `phone`
- Format: YOLOv11 (normalized `class cx cy w h` per label file)
- Split: train / valid / test

To download and use it directly:
```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("luthfi-zuqmq").project("driver-inattention-detection")
version = project.version(3)
dataset = version.download("yolov11")
```

> 💡 Get your free API key at [roboflow.com](https://roboflow.com). The dataset is free to access.

---

## Model Scope and Limitations

The current model was trained exclusively on **front-facing driver view** images — where the camera is positioned in front of the driver facing toward them (e.g. mounted on the dashboard or rearview mirror area).

> ⚠️ This model is **not suitable for side-view camera angles**. Detection accuracy will degrade significantly if the camera is positioned to the side of the driver, as the training data does not represent that perspective.

For production deployment, camera placement matters — a front-facing setup is required to get reliable results with this model.

**Coming soon:** A separate model trained on side-view driver datasets is planned, which would enable more flexible camera placement and multi-angle monitoring for broader real-world deployment scenarios.

---

## Detected Behaviors

| Class | State Label | Risk Level | Alert Interval |
|---|---|---|---|
| `closed_eyes` | Drowsy / Eyes Closed | 🔴 CRITICAL | 1.5s |
| `phone` | Distracted (Phone Use) | 🔴 CRITICAL | 1.5s |
| `inattentive_gaze` | Inattentive Gaze | 🟠 HIGH | 3s |
| `hand_near_head` | Distracted (Hand Near Head) | 🟡 MEDIUM | 5s |
| `cigarette` | Distracted (Smoking) | 🟡 MEDIUM | 5s |
| `drink_or_food` | Distracted (Eating/Drinking) | 🟢 LOW | 8s |
| `open_mouth` | Distracted (Yawning) | 🟢 LOW | 8s |

---

## System Architecture

```
Raw Frame (webcam / video)
         ↓
  DetectionEngine          ← RT-DETR inference
         ↓
  SlidingWindow            ← 1s rolling window, evicts old frames
         ↓
  StateMachine             ← ratio threshold + time gate → DriverState
         ↓
  ┌──────┼──────────┐
  ↓      ↓          ↓
Overlay  Alert    RiskProfiler
Renderer Engine   (CSV logging)
  ↓      ↓          
Streamlit Display
```

**State Machine Design:**
- `WINDOW_SECONDS = 1.0` — smoothing window duration
- `DANGER_TRIGGER_RATIO = 0.60` — 60% of window frames must have detection
- `DANGER_TIME_GATE = 1.0s` — sustained detection needed before state → DANGER
- `SAFE_TIME_GATE = 2.0s` — sustained clear needed before state → SAFE

---

## Project Structure

```
driver-inattention-detection/
│
├── app.py                        ← Streamlit entry point
│
├── core/
│   ├── __init__.py
│   ├── state_machine.py          ← Sliding window + state machine
│   ├── detection_engine.py       ← RT-DETR inference wrapper
│   ├── overlay_renderer.py       ← OpenCV HUD drawing
│   ├── alert_engine.py           ← Voice alert playback (pygame)
│   └── risk_profiler.py          ← Session logging + CSV export
│
├── models/
│   ├── best_rtdetr.pt            ← RT-DETR PyTorch weights (portable)
│   ├── best_yolo11n.pt           ← YOLO11n PyTorch weights (portable)
│   └── best_yolo11n.engine       ← YOLO11n TensorRT export (GPU-specific)
│
├── alerts/                       ← AI-generated voice clips (ElevenLabs)
│   ├── phone.mp3
│   ├── closed_eyes.mp3
│   ├── inattentive_gaze.mp3
│   ├── cigarette.mp3
│   ├── drink_or_food.mp3
│   ├── hand_near_head.mp3
│   └── open_mouth.mp3
│
├── utils/
│   ├── model_comparison.py       ← Benchmark YOLO11n vs RT-DETR
│   ├── visualize_distribution.py ← Dataset class distribution plots
│   └── visualize_bbox.py         ← Bbox size & center heatmap plots
│
├── notebook/                     ← Training notebook
│   └── model_training.ipynb
│
├── dataset/                      ← YOLO-format dataset
│   ├── data.yaml
│   ├── train/
│   ├── valid/
│   └── test/
│
├── outputs/                      ← Generated plots and results
├── videos/                       ← Test videos
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

**Prerequisites:** Python 3.13+, NVIDIA GPU (tested on RTX 4050 Laptop), CUDA 12.6.

```bash
# 1. Clone the repository
git clone https://github.com/luthfajr/driver-inattention-detection.git
cd driver-inattention-detection

# 2. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac/Linux

# 3. Install PyTorch with CUDA support (RTX 4050 — CUDA 12.6)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# 4. Install remaining dependencies
pip install -r requirements.txt

# 5. Verify GPU is detected
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

You can generate your customized **voice alerts** using [ElevenLabs](https://elevenlabs.io) free tier and place `.mp3` files in `alerts/`. Scripts used:
- `phone.mp3` → *"Warning — phone use detected"*
- `closed_eyes.mp3` → *"Alert — driver appears drowsy"*
- `inattentive_gaze.mp3` → *"Warning — driver not looking at road"*
- `cigarette.mp3` → *"Caution — smoking detected"*
- `drink_or_food.mp3` → *"Caution — eating or drinking while driving"*
- `hand_near_head.mp3` → *"Caution — hand near head detected"*
- `open_mouth.mp3` → *"Caution — driver appears fatigued"*

---

## Usage

```bash
# Always run through venv Python to avoid module issues
.venv\Scripts\python.exe -m streamlit run app.py    # Windows
.venv/bin/python -m streamlit run app.py            # Mac/Linux
```

**Video Upload mode:**
1. Go to "Upload Video" tab
2. Upload any `.mp4`, `.avi`, `.mov`, `.mkv` file
3. Set confidence and IoU thresholds in sidebar
4. Click **Start Analysis**
5. Download Driver Risk Profile CSV when complete

**Webcam mode:**
1. Go to "Live Webcam" tab
2. Click **Start Webcam**
3. Click **Stop Webcam** when done
4. Download Driver Risk Profile CSV when session ends

**Sidebar controls:**
| Control | Description |
|---|---|
| Model path | Path to `.pt` (or `.engine`) file |
| Confidence Threshold | Min detection confidence (recommended: 0.40) |
| IoU Threshold | NMS overlap threshold (recommended: 0.40) |
| Enable Audio Alerts | Toggle voice alerts on/off |
| Webcam FPS Limit | Cap webcam processing rate (recommended: 15) |
| Frame Skip | Skip frames during video processing to reduce GPU load |

---

## ⚡ WebSocket Server (Production)

A production-grade alternative to the Streamlit app, built with **FastAPI + WebSocket** for lower-latency real-time streaming — closer to how real fleet monitoring systems are architected.

```bash
# Run the WebSocket server
.venv\Scripts\python.exe -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` in your browser.

**How it differs from the Streamlit app:**

| | Streamlit App | WebSocket Server |
|---|---|---|
| Protocol | HTTP polling | WebSocket (persistent connection) |
| Latency | Higher | Lower |
| UI | Full-featured | Minimal (webcam only) |
| Purpose | Demo / portfolio | Production architecture |

> 💡 The Streamlit app and WebSocket server are completely independent. Run one or the other depending on your use case — both use the same `core/` inference pipeline underneath.

---

## Training

```python
from ultralytics import RTDETR

model = RTDETR("rtdetr-l.pt")

model.train(
    data="dataset/data.yaml",
    epochs=100,
    imgsz=640,
    batch=6,
    workers=8,
    device=0,
    amp=True,
    cache=False,
    patience=20,
    project="runs/detect",
    name="rtdetr_run",
)
```

Dataset format (YOLO):
```
dataset/
├── data.yaml
├── train/
│   ├── images/   ← .jpg/.png files
│   └── labels/   ← .txt files (class cx cy w h per line, normalized)
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

```yaml
# data.yaml
path: dataset
train: train/images
val: valid/images
test: test/images
nc: 7
names: [cigarette, closed_eyes, drink_or_food, hand_near_head, inattentive_gaze, open_mouth, phone]
```

---

## Model Comparison

Benchmark RT-DETR vs YOLO11n on speed, accuracy, and VRAM:

```bash
python utils/model_comparison.py
```

Generates:
- Console table with mAP50, mAP50-95, Precision, Recall, FPS, VRAM per model
- `outputs/comparison_results.json`
- `outputs/comparison_output.mp4` — side-by-side video with bounding boxes from both models

To run the real-video benchmark, uncomment and set `VIDEO_PATH` in `model_comparison.py`.
