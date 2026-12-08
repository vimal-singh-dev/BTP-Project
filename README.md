# Embryology AI Prototype

A local research demonstration based on the supplied project report. It currently includes a simulated incubator telemetry stream, threshold-based anomaly alerts, a browser dashboard, SQLite persistence, and a safe embryo-image intake endpoint.

> This is a software prototype only. Sensor values are simulated. The image endpoint validates and records image dimensions; it does not contain a trained model and never produces embryo grades, implantation scores, or clinical recommendations. Do not use it for patient care.

## Requirements

- Windows 10/11
- Python 3.11 or newer (the project virtual environment used for this build is Python 3.13)
- PowerShell
- Google Antigravity is optional; it is an editor and is not needed to run the app.

## Start on Windows

Open PowerShell in this project folder, then run:

```powershell
cd "C:\Users\hp\OneDrive\Desktop\BTP Project"
if (-not (Test-Path .venv\Scripts\python.exe)) { py -3 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> in your browser. Interactive API documentation is at <http://127.0.0.1:8000/docs>. Stop the server with **Ctrl+C** in PowerShell.

## Use the dashboard

- The four cards show the latest simulated temperature, CO₂, O₂, and humidity readings.
- The chart refreshes every two seconds.
- Select a fault scenario to inject thermal drift, a door-open excursion, CO₂ drop, or a stuck temperature sensor. Select **Normal operation** to clear it.
- Under **Embryo image intake**, upload a PNG, JPEG, or WebP (up to 12 MB). The API checks that it is a decodable image and records its filename and dimensions. It does not inspect embryo quality.
- Telemetry and image-intake metadata are saved in `backend/db/prototype.sqlite3` and excluded from Git.

## API routes

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Service status |
| GET | `/api/telemetry` | Recent readings, alerts, active fault |
| POST | `/api/fault/{thermal_drift\|door_open\|co2_drop\|sensor_flatline\|clear}` | Change simulator scenario |
| POST | `/api/embryos/analyze` | Validate image upload (no ML inference) |

## Project layout

```text
backend/app/main.py       FastAPI API, simulator, alert logic, SQLite persistence
backend/db/               SQLite database is created here at runtime
backend/requirements.txt  Python dependencies
frontend/index.html       Dashboard markup
frontend/style.css        Dashboard styling
frontend/app.js           Dashboard polling, chart, controls, upload
telemetry_sim/            Reserved for simulator expansion
ml/                       Reserved for preprocessing and trained model code
infra/                    Reserved for deployment configuration
```

## Current prototype boundary

The report describes a CNN–Bi-LSTM model, an LSTM autoencoder, clinical datasets, and a larger deployment stack. Those are not trained or connected here. The current anomaly engine uses transparent demonstration guardrails against simulated readings. Real patient imagery, clinical decisions, model accuracy, and hardware integration require separate validated data, trained weights, and appropriate clinical review.
