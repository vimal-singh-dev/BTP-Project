<div align="center">

# Embryology AI & Predictive Incubator Monitoring Platform

**A Dual-Stream Hybrid CNN–Bi-LSTM & Unsupervised Telemetry Anomaly Detection System for Automated Blastocyst Assessment and Incubator Safety**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Serving-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20WebSocket-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Pytest-6%2F6%20Passing-2EA44F?logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Research Paper](https://img.shields.io/badge/Research%20Paper-PDF%20(42%20Pages)-B31B1B?logo=adobeacrobatreader&logoColor=white)](Embryology_AI_Research_Paper.pdf)

</div>

---

## Overview

In-Vitro Fertilization (IVF) laboratories face two coupled bottlenecks: (1) subjective, static morphological embryo grading that misses dynamic developmental kinetics, and (2) reactive incubator monitoring that detects subtle thermal or gas-manifold drift too late.

This project implements an end-to-end **Dual-Stream Clinical Decision Support System (CDSS)** based on our research paper ([Embryology_AI_Research_Paper.pdf](Embryology_AI_Research_Paper.pdf)):

- **Stream A — Visual Morphokinetic Engine**: A two-stage **EfficientNet-B3 + 2-Layer Bidirectional LSTM + Additive Temporal Attention** network (`EmbryoHybridCNNLSTM`) trained with class-balanced **Focal Loss** ($\gamma = 2.0$), **Implantation BCE**, and **Morphokinetic MSE**. It predicts Day-5 **Gardner Grades** (Expansion 1–6, ICM A/B/C, TE A/B/C), calibrated implantation probability ($p_{\text{imp}}$), morphokinetic milestones ($t_2, t_4, t_8, t_M, t_B$), temporal attention weights ($\alpha_t$), and **Grad-CAM** spatial saliency overlays.
- **Stream B — Unsupervised Incubator Telemetry Engine**: A **LSTM Autoencoder** ($W = 30$ steps, bottleneck $\mathbb{R}^{32}$, reverse-order reconstruction) trained on 30 days of simulated 10-second nominal PID incubator telemetry. It detects thermal drift, door-open excursions, $\text{CO}_2$ regulator drops, and sensor flatlines using a calibrated $\tau_{\text{alert}} = \mu_{\text{val}} + 3\sigma_{\text{val}}$ dual-gate threshold paired with hard clinical guardrails.
- **Clinical Workstation & Serving Stack**: Served via **FastAPI + Uvicorn + ONNX Runtime** with **WebSocket** live alerts (`/ws/v1/incubators/alerts`), **SQLite** persistence (`telemetry`, `embryo_assessments`, immutable `audit_log`), **Docker** packaging, and an interactive **HTML5 Canvas** dashboard.

> **Research & Clinical Disclaimer:** This software is a research prototype developed for academic evaluation. It is not a cleared medical device and must not be used for clinical patient care without prospective multi-center validation and regulatory approval.

---

## System Architecture

### Dual-Stream Inference & Clinical Serving Pipeline

```mermaid
flowchart LR
    subgraph Input["1. Laboratory Inputs"]
        IMG["Embryo Image / TLI Frame<br/>(PNG, JPEG, WebP)"]
        SENS["5-Channel PID Telemetry<br/>(Temp, CO2, O2, RH, Door)"]
    end

    subgraph StreamA["2A. Stream A — Visual Morphokinetics"]
        PREP["ROI Crop (Hough/Otsu)<br/>CLAHE (8x8) + Blur Check"]
        CNN["EfficientNet-B3 Backbone<br/>+ LayerNorm Projection (512)"]
        LSTM["2-Layer Bi-LSTM (h=256)<br/>+ Additive Temporal Attention"]
        HEADS["Multi-Task Heads:<br/>EXP, ICM, TE, p_imp, MK<br/>+ Grad-CAM Saliency"]
        PREP --> CNN --> LSTM --> HEADS
    end

    subgraph StreamB["2B. Stream B — Telemetry Anomaly"]
        WIN["Sliding Window (30 x 5)<br/>Standardized via Train Scaler"]
        AE["LSTM Autoencoder (c in R^32)<br/>Reverse-Order Reconstruction"]
        GATE["Dual-Gate Alerting:<br/>e_k > tau_alert (2 windows)<br/>OR Hard Clinical Guardrails"]
        WIN --> AE --> GATE
    end

    subgraph Serving["3. FastAPI + ONNX Runtime + SQLite"]
        API["REST & WebSocket API<br/>/api/v1/embryos/* & /ws/v1/*"]
        DB[("SQLite Persistence<br/>telemetry | embryo_assessments | audit_log")]
        API <--> DB
    end

    subgraph UI["4. Clinical Dashboard"]
        DASH["Ranked Transfer Queue<br/>Grad-CAM Opacity Slider<br/>Embryologist Sign-Off<br/>Live e_k & Sensor Charts"]
    end

    IMG --> PREP
    SENS --> WIN
    HEADS -->|"ONNX + PyTorch XAI"| API
    GATE -->|"ONNX CPU (1.01 ms)"| API
    API <-->|"JSON + Live WS"| DASH
```

### Multi-Stage Training & Zero-Leakage Data Protocol

```mermaid
flowchart TD
    FIG["Figshare Blastocyst Dataset<br/>(Kromp et al., 2023)<br/>2,344 PNGs · 851 Patients"] --> SPLIT["StratifiedGroupKFold (5-Fold)<br/>Grouped Strictly by patient_id<br/>(Zero Patient Leakage)"]
    ZEN["Zenodo TLI Annotations<br/>(Gomez et al., 2022/2023)<br/>704 Embryos · 389 Complete MK"] --> MK["Empirical Morphokinetic Bank<br/>t2=27.42h, t4=40.05h, t8=59.58h,<br/>tM=94.25h, tB=110.64h"]

    SPLIT --> S1["Stage 1: Static 2D CNN<br/>EmbryoStaticClassifier (EfficientNet-B3)<br/>Focal Loss (gamma=2.0) + BCE"]
    S1 -->|"Transfer Encoder + Proj Weights"| S2["Stage 2: Hybrid Temporal Model<br/>EmbryoHybridCNNLSTM + Attention<br/>Joint Focal + BCE + MK MSE Loss"]
    MK --> S2

    S1 --> ONNX1["stage1_efficientnet_b3.onnx<br/>(34.26 ms/frame CPU)"]
    S2 --> ONNX2["stream_a_hybrid.onnx<br/>(132.39 ms/frame CPU)"]

    SIM["30-Day Nominal PID Telemetry<br/>(259,200 timesteps @ 10s)"] --> AE_TR["Unsupervised LSTM Autoencoder<br/>mu_val=0.6218, sigma_val=0.0884<br/>tau_alert = mu + 3*sigma = 0.8870"]
    AE_TR --> ONNXB["stream_b_autoencoder.onnx<br/>(1.011 ms/window CPU)"]
```

---

## Verified Experimental Benchmarks

All models were trained on an **NVIDIA GeForce RTX 3050 Laptop GPU** (PyTorch 2.14 + CUDA 12.6), exported to **ONNX Runtime**, and evaluated on held-out splits.

### Stream A — Visual Morphokinetics & Gardner Grading

| Model Variant | Evaluation Split | Mean Macro-F1 | EXP QWK ($\kappa_w$) | TE QWK ($\kappa_w$) | Implantation AUC-ROC | ECE | ONNX CPU Latency |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: Static EfficientNet-B3** | Patient-Grouped Val (Fold 0) | `0.4841` | `0.8123` | `0.2993` | `0.5006` | `0.1173` | `34.26 ms/frame` |
| **Stage 1: Static EfficientNet-B3** | Consortium Gold-300 | `0.6176` | `0.8618` | `0.5379` | `0.7031` | `0.0531` | `34.26 ms/frame` |
| **Stage 2: Hybrid CNN–Bi-LSTM + Attention** | Patient-Grouped Val (Fold 0) | `0.4927` | `0.8475` | `0.4401` | `0.4619` | `0.2626` | `132.39 ms/frame` |
| **Stage 2: Hybrid CNN–Bi-LSTM + Attention** | Consortium Gold-300 | **`0.6445`** | **`0.8857`** | **`0.7000`** | **`0.8948`** | `0.1073` | `132.39 ms/frame` |

### Stream B — Unsupervised Incubator Telemetry Anomaly Detection

| Evaluation Stream | PR-AUC | ROC-AUC | False Alarm Rate (FAR) | Steps to Detect | P99 ONNX CPU Latency |
| --- | :---: | :---: | :---: | :---: | :---: |
| **30-Day Nominal Held-Out + All 4 Faults** | **`0.9762`** | **`0.9576`** | **`0.0%`** (target $< 2\%$) | — | **`1.011 ms`** |
| `thermal_drift` ($+0.008^\circ\text{C/min}$) | `0.8882` | `0.8029` | — | `68` steps | — |
| `door_open` ($-0.15^\circ\text{C}$, $-0.6\%\ \text{CO}_2$) | `1.0000` | `1.0000` | — | `1` step | — |
| `co2_drop` (Regulator depletion) | `1.0000` | `1.0000` | — | `1` step | — |
| `sensor_flatline` (Zero variance) | `1.0000` | `1.0000` | — | `1` step | — |

---

## Dashboard Features

1. **Embryo XAI Inspector & Upload**: Upload any PNG, JPEG, or WebP embryo frame; view automated ROI crop + CLAHE normalization, **Gardner Grade**, **Implantation Probability**, **Morphokinetic Milestones** ($t_2$–$t_B$), **Laplacian Blur Score**, interactive **Grad-CAM Heatmap** with opacity slider, and **Temporal Attention** bar plot.
2. **Ranked Cycle Transfer Queue**: Automatically sorts all assessed embryos in a cycle by descending $p_{\text{imp}}$ for clinical comparison.
3. **Human-in-the-Loop Sign-Off**: Certified embryologists can **Approve** or **Override** AI grades with clinical notes, persisted to an immutable `audit_log` table.
4. **Live Incubator Safety Monitor**: Real-time WebSocket stream plotting Temperature, $\text{CO}_2$, $\text{O}_2$, and Stream B reconstruction error $e_k$ against the $\tau_{\text{alert}} = 0.8870$ threshold with interactive fault-injection controls.

---

## Quick Start

### 1. Run Locally (Windows PowerShell)

```powershell
cd "C:\Users\hp\OneDrive\Desktop\BTP Project"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open **<http://127.0.0.1:8000>** for the clinical dashboard, or **<http://127.0.0.1:8000/docs>** for interactive Swagger API documentation.

### 2. Run via Docker Compose

```powershell
cd infra
docker compose up --build
```

### 3. Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

All 6 unit & FastAPI integration tests in [tests/test_ml_and_telemetry.py](tests/test_ml_and_telemetry.py) and [tests/test_api_integration.py](tests/test_api_integration.py) validate the simulator, ONNX models, Grad-CAM bounds, zero patient leakage, and REST/XAI/sign-off endpoints.

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service status and Stream A / Stream B ONNX model readiness |
| `GET` | `/api/telemetry` | Recent 60 telemetry readings, 20 alerts, active fault, and $\tau_{\text{alert}}$ |
| `POST` | `/api/fault/{scenario}` | Inject fault (`thermal_drift`, `door_open`, `co2_drop`, `sensor_flatline`, `clear`) |
| `WS` | `/ws/v1/incubators/alerts` | Real-time WebSocket pushing 2-second telemetry and Stream B anomaly alerts |
| `POST` | `/api/v1/embryos/analyze` | Run Stream A ROI preprocessing, ONNX inference, and Grad-CAM generation |
| `GET` | `/api/v1/cycles/{hash}/rank` | Return cycle embryos ranked by descending implantation probability |
| `GET` | `/api/v1/embryos/{id}/xai` | Retrieve cropped ROI, Grad-CAM overlay, and temporal attention weights |
| `POST` | `/api/v1/embryos/{id}/signoff` | Record embryologist approval or grade override into `audit_log` |
| `GET` | `/api/v1/models/metrics` | Return verified Stream A and Stream B JSON evaluation benchmarks |

---

## Repository Structure

```text
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI REST/WebSocket server & SQLite persistence
│   │   └── inference.py             # DualStreamInferenceEngine (ONNX Runtime + Grad-CAM)
│   └── requirements.txt             # Backend & runtime dependencies
├── frontend/
│   ├── index.html                   # Clinical CDSS workstation markup
│   ├── style.css                    # Responsive medical UI stylesheet
│   └── app.js                       # WebSocket client, Canvas charts, XAI & sign-off logic
├── ml/
│   ├── preprocessing.py             # Circular Hough/Otsu ROI crop, CLAHE, blur pre-filter
│   ├── stream_a_model.py            # EfficientNet-B3, EmbryoHybridCNNLSTM, FocalLoss, Grad-CAM
│   ├── stream_b_autoencoder.py      # TelemetryLSTMAutoencoder & dual-gate anomaly scorer
│   ├── metrics.py                   # Macro-F1, QWK, AUC-ROC, ECE, MK-MAE
│   ├── prepare_figshare.py          # Patient-grouped 5-fold split & 224x224 cache builder
│   ├── train_stream_b.py            # Stream B training, calibration & ONNX export
│   ├── train_stage1.py              # Stage 1 static EfficientNet-B3 training & ONNX export
│   ├── train_stage2.py              # Stage 2 Hybrid CNN-Bi-LSTM training & ONNX export
│   └── artifacts/                   # Exported ONNX models, scalers & evaluation JSONs
├── telemetry_sim/
│   └── simulator.py                 # 5-channel PID incubator simulator & 4 fault modes
├── tests/
│   ├── test_ml_and_telemetry.py     # Unit tests for models, ONNX, Grad-CAM & zero leakage
│   └── test_api_integration.py      # End-to-end FastAPI integration tests
├── infra/
│   ├── Dockerfile                   # Production container image
│   └── docker-compose.yml           # Single-command compose deployment
└── Embryology_AI_Research_Paper.pdf # Complete 42-page research paper & technical report
```

---

## Project Team

**Department of Information Technology (B.Tech)**  
**University Institute of Engineering and Technology (UIET), CSJM University, Kanpur**  
*4th Year | Batch 2023–2027 | 7th Semester*

| Name | Roll Number |
| --- | --- |
| **Abhay Pratap Singh** | `CSJMA23001390068` |
| **Amban Singh** | `CSJMA23001390080` |
| **Vimal Singh** | `CSJMA23001390108` |

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
