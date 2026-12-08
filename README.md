# Dual-Stream Embryology AI & Predictive Incubator Monitoring Platform

An end-to-end research implementation of the dual-stream architecture described in [Embryology_AI_Research_Paper.pdf](Embryology_AI_Research_Paper.pdf):

- **Stream A (Visual Morphokinetic Engine)**: EfficientNet-B3 + 2-layer Bidirectional LSTM + Additive Temporal Attention (`EmbryoHybridCNNLSTM`), trained with class-balanced Focal Loss ($\gamma = 2.0$), Implantation BCE, and Morphokinetic MSE on the **Figshare Annotated Human Blastocyst Dataset** (Kromp et al., 2023; 2,344 blastocysts across 851 patients under zero-leakage patient-grouped 5-fold splits) and **Zenodo TLI Morphokinetic Annotations** (Gomez et al., 2022/2023; 704 embryos). Includes real-time **Grad-CAM** spatial saliency overlays and temporal attention weights.
- **Stream B (Incubator Telemetry Anomaly Engine)**: Unsupervised LSTM Autoencoder ($W = 30$, bottleneck $\mathbb{R}^{32}$, reverse-order reconstruction) trained on 30 days of simulated 10-second nominal PID incubator telemetry with calibrated $\tau_{\text{alert}} = \mu_{\text{val}} + 3\sigma_{\text{val}}$ dual-gate alerting and deterministic hard clinical guardrails.
- **Clinical Serving & Dashboard**: FastAPI + ONNX Runtime + WebSocket live alerts + SQLite persistence (`embryo_assessments`, `telemetry`, `audit_log`) + interactive clinical dashboard with Grad-CAM opacity slider, ranked cycle transfer queue, and human-in-the-loop embryologist sign-off.

> **Research & Clinical Disclaimer**: This software is a research prototype for academic evaluation. It is not a cleared medical device and must not be used for clinical patient care without prospective multi-center validation and regulatory clearance.

## Verified Benchmarks

- **Stream B (LSTM Autoencoder — `ml/artifacts/stream_b_eval.json`)**:
  - Overall PR-AUC: **0.9762** | Overall ROC-AUC: **0.9576**
  - Nominal False Alarm Rate (FAR): **0.0%** (target $< 2\%$)
  - P99 ONNX CPU Latency: **1.011 ms**
- **Stream A Stage 1 (Static EfficientNet-B3 — `ml/artifacts/stage1_eval.json`)**:
  - Consortium Gold-300: Mean Macro-F1 **0.6176**, EXP QWK **0.8618**, Implantation AUC-ROC **0.7031**, ECE **0.0531**
  - ONNX CPU Latency: **34.26 ms/frame**
- **Stream A Stage 2 (Hybrid CNN–Bi-LSTM + Attention — `ml/artifacts/stage2_eval.json`)**:
  - Consortium Gold-300: Mean Macro-F1 **0.6445** (TE **0.6888**, ICM **0.6585**), EXP QWK **0.8857**, TE QWK **0.7000**, Implantation AUC-ROC **0.8948**
  - Patient-Grouped Val (Fold 0): Mean Macro-F1 **0.4927**, EXP QWK **0.8475**
  - ONNX CPU Per-Frame Latency: **132.39 ms/frame** (target $< 150\text{ ms}$)

## Quick Start (Windows PowerShell)

```powershell
cd "C:\Users\hp\OneDrive\Desktop\BTP Project"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> in your browser (API docs at <http://127.0.0.1:8000/docs>).

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## API Endpoints

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Service & Stream A/B ONNX readiness |
| GET | `/api/telemetry` | Recent telemetry readings, alerts, active fault, $\tau_{\text{alert}}$ |
| POST | `/api/fault/{thermal_drift\|door_open\|co2_drop\|sensor_flatline\|clear}` | Inject or clear simulator fault |
| WS | `/ws/v1/incubators/alerts` | Real-time telemetry & Stream B anomaly stream |
| POST | `/api/v1/embryos/analyze` | Stream A preprocessing, ONNX inference, & Grad-CAM XAI |
| GET | `/api/v1/cycles/{hash}/rank` | Ranked embryo transfer queue by $p_{\text{imp}}$ |
| GET | `/api/v1/embryos/{id}/xai` | Grad-CAM overlay & temporal attention weights |
| POST | `/api/v1/embryos/{id}/signoff` | Embryologist approval/override logged to `audit_log` |
| GET | `/api/v1/models/metrics` | Verified Stream A & Stream B evaluation metrics |

## Project Layout

```text
backend/app/          FastAPI server & DualStreamInferenceEngine (ONNX + Grad-CAM)
frontend/             Clinical dashboard (XAI inspector, ranked queue, live telemetry)
ml/                   Preprocessing, Stream A/B models, training scripts, ONNX artifacts
telemetry_sim/        Physically grounded PID incubator simulator & 4 fault modes
tests/                Unit & FastAPI integration test suite
infra/                Dockerfile & docker-compose.yml
```
