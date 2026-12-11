"""FastAPI Dual-Stream Embryology AI & Predictive Incubator Monitoring Server."""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from backend.app.inference import DualStreamInferenceEngine
from telemetry_sim.simulator import IncubatorTelemetrySimulator

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "backend" / "db" / "prototype.sqlite3"
WEB_PATH = ROOT / "frontend"
ART_DIR = ROOT / "ml" / "artifacts"

SIMULATOR = IncubatorTelemetrySimulator(dt_seconds=10.0, seed=42)
ENGINE = DualStreamInferenceEngine()
WINDOW_BUF: deque[list[float]] = deque(maxlen=30)
READINGS: list[dict[str, Any]] = []
ALERTS: list[dict[str, Any]] = []
WS_CLIENTS: set[WebSocket] = set()


class SignoffRequest(BaseModel):
    reviewer: str
    decision: str  # "approved" | "overridden"
    override_grade: str | None = None
    note: str = ""


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at TEXT NOT NULL,
                incubator_id TEXT NOT NULL DEFAULT 'INC-01',
                temperature_c REAL NOT NULL,
                co2_percent REAL NOT NULL,
                o2_percent REAL NOT NULL,
                humidity_percent REAL NOT NULL,
                door_open INTEGER NOT NULL,
                anomaly_score REAL NOT NULL,
                alert_triggered INTEGER NOT NULL DEFAULT 0,
                alert TEXT
            )"""
        )
        # Migrate legacy v0.1.0 telemetry table if present
        existing_cols = {r[1] for r in con.execute("PRAGMA table_info(telemetry)").fetchall()}
        if "incubator_id" not in existing_cols:
            con.execute("ALTER TABLE telemetry ADD COLUMN incubator_id TEXT NOT NULL DEFAULT 'INC-01'")
        if "alert_triggered" not in existing_cols:
            con.execute("ALTER TABLE telemetry ADD COLUMN alert_triggered INTEGER NOT NULL DEFAULT 0")
        con.execute(
            """CREATE TABLE IF NOT EXISTS embryo_assessments (
                assessment_id TEXT PRIMARY KEY,
                cycle_hash TEXT NOT NULL,
                embryo_well_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                blur_score REAL NOT NULL,
                is_blurry INTEGER NOT NULL,
                pred_exp_grade INTEGER NOT NULL,
                pred_icm_grade TEXT NOT NULL,
                pred_te_grade TEXT NOT NULL,
                gardner_score TEXT NOT NULL,
                exp_probs_json TEXT NOT NULL,
                icm_probs_json TEXT NOT NULL,
                te_probs_json TEXT NOT NULL,
                implantation_p REAL NOT NULL,
                milestones_json TEXT NOT NULL,
                attn_weights_json TEXT NOT NULL,
                gradcam_png_b64 TEXT,
                original_png_b64 TEXT,
                model_mode TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                reviewed_by TEXT,
                review_decision TEXT,
                review_override_grade TEXT,
                review_note TEXT,
                reviewed_at TEXT,
                created_at TEXT NOT NULL
            )"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                assessment_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        rows = con.execute(
            """SELECT recorded_at, incubator_id, temperature_c, co2_percent, o2_percent,
                      humidity_percent, door_open, anomaly_score, alert_triggered, alert
               FROM telemetry ORDER BY id DESC LIMIT 120"""
        ).fetchall()

    cols = (
        "recorded_at",
        "incubator_id",
        "temperature_c",
        "co2_percent",
        "o2_percent",
        "humidity_percent",
        "door_open",
        "anomaly_score",
        "alert_triggered",
        "alert",
    )
    READINGS.clear()
    READINGS.extend(dict(zip(cols, r)) for r in reversed(rows))
    ALERTS.clear()
    ALERTS.extend(item for item in reversed(READINGS) if item.get("alert"))
    del ALERTS[50:]

    # Warm-start the 30-step telemetry sliding window so Stream B scores immediately
    WINDOW_BUF.clear()
    for _ in range(30):
        s = SIMULATOR.step()
        WINDOW_BUF.append(s.as_vector())


def step_telemetry() -> dict[str, Any]:
    sample = SIMULATOR.step()
    WINDOW_BUF.append(sample.as_vector())

    if ENGINE.stream_b_scorer is not None and len(WINDOW_BUF) == 30:
        win = np.asarray(WINDOW_BUF, dtype=np.float32)
        sb_res = ENGINE.stream_b_scorer.score_window(win)
    else:
        sb_res = {
            "anomaly_score": 0.0,
            "tau_alert": None,
            "ml_alert": False,
            "guardrail_alert": False,
            "alert_triggered": False,
            "alert": None,
        }

    item = {
        "recorded_at": sample.recorded_at,
        "incubator_id": "INC-01",
        "temperature_c": sample.temperature_c,
        "co2_percent": sample.co2_percent,
        "o2_percent": sample.o2_percent,
        "humidity_percent": sample.humidity_percent,
        "door_open": bool(sample.door_open),
        "anomaly_score": sb_res["anomaly_score"],
        "tau_alert": sb_res["tau_alert"],
        "alert_triggered": bool(sb_res["alert_triggered"]),
        "alert": sb_res["alert"],
    }
    READINGS.append(item)
    del READINGS[:-120]
    if item["alert_triggered"]:
        ALERTS.insert(0, item)
        del ALERTS[50:]

    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """INSERT INTO telemetry(
                recorded_at, incubator_id, temperature_c, co2_percent, o2_percent,
                humidity_percent, door_open, anomaly_score, alert_triggered, alert
            ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                item["recorded_at"],
                item["incubator_id"],
                item["temperature_c"],
                item["co2_percent"],
                item["o2_percent"],
                item["humidity_percent"],
                int(item["door_open"]),
                item["anomaly_score"],
                int(item["alert_triggered"]),
                item["alert"],
            ),
        )
    return item


async def simulator_loop() -> None:
    while True:
        item = step_telemetry()
        if WS_CLIENTS:
            payload = json.dumps({"type": "telemetry", "latest": item, "active_fault": SIMULATOR.fault})
            stale = []
            for ws in list(WS_CLIENTS):
                try:
                    await ws.send_text(payload)
                except Exception:
                    stale.append(ws)
            for ws in stale:
                WS_CLIENTS.discard(ws)
        await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    ENGINE.reload()
    task = asyncio.create_task(simulator_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Embryology AI Platform", version="0.3.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_PATH), name="static")


ALLOWED_DOCS = {
    "Embryology_AI_Research_Paper.pdf",
    "BTech_Project_Report_Edited.pdf",
    "BTP_Presentation_12Slides.pdf",
    "BTP_Presentation_Script.pdf",
}

ALLOWED_CHARTS = {
    "fig_dataset_pie.png",
    "fig_stream_a_heatmap.png",
    "fig_stream_a_roc_comparison.png",
    "fig_stream_b_detection.png",
    "fig_efficiency_heatmap.png",
}


@app.get("/")
def home():
    landing = WEB_PATH / "landing.html"
    if landing.exists():
        return FileResponse(landing)
    return FileResponse(WEB_PATH / "index.html")


@app.get("/workstation")
@app.get("/dashboard")
def workstation():
    return FileResponse(WEB_PATH / "index.html")


@app.get("/api/v1/docs/{doc_name}")
def get_project_doc(doc_name: str):
    if doc_name not in ALLOWED_DOCS:
        raise HTTPException(404, "Document not found")
    path = ROOT / doc_name
    if not path.exists():
        raise HTTPException(404, "Document file missing")
    return FileResponse(path, media_type="application/pdf")


@app.get("/api/v1/charts/{chart_name}")
def get_evaluation_chart(chart_name: str):
    if chart_name not in ALLOWED_CHARTS:
        raise HTTPException(404, "Chart not found")
    path = ART_DIR / "charts" / chart_name
    if not path.exists():
        raise HTTPException(404, "Chart file missing")
    return FileResponse(path, media_type="image/png")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "embryology-ai-platform",
        "version": "0.3.0",
        "models": ENGINE.status(),
    }


@app.get("/api/telemetry")
def telemetry():
    tau = ENGINE.stream_b_scorer.config.tau_alert if ENGINE.stream_b_scorer else None
    return {
        "items": READINGS[-60:],
        "alerts": ALERTS[:20],
        "active_fault": SIMULATOR.fault,
        "tau_alert": round(tau, 5) if tau is not None else None,
    }


@app.post("/api/fault/{fault_name}")
def set_fault(fault_name: str):
    if fault_name not in {"thermal_drift", "door_open", "co2_drop", "sensor_flatline", "clear"}:
        raise HTTPException(400, "Unknown fault scenario")
    SIMULATOR.set_fault(None if fault_name == "clear" else fault_name)
    if ENGINE.stream_b_scorer is not None:
        ENGINE.stream_b_scorer.consecutive_above = 0
    return {"active_fault": SIMULATOR.fault or "none"}


@app.websocket("/ws/v1/incubators/alerts")
async def ws_alerts(websocket: WebSocket):
    await websocket.accept()
    WS_CLIENTS.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        WS_CLIENTS.discard(websocket)
    except Exception:
        WS_CLIENTS.discard(websocket)


async def _handle_embryo_analysis(
    image: UploadFile,
    cycle_hash: str,
    embryo_well_id: str,
) -> dict[str, Any]:
    raw = await image.read(12 * 1024 * 1024 + 1)
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(413, "Image must be smaller than 12 MB")

    filename = Path(image.filename or "image.png").name[:180]
    expected_formats = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
    expected_format = expected_formats.get(Path(filename).suffix.lower())
    if not expected_format:
        raise HTTPException(400, "Upload a valid PNG, JPEG, or WebP image")

    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != expected_format:
                raise HTTPException(400, "Upload a valid PNG, JPEG, or WebP image")
            img.verify()
        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(400, "Upload a valid PNG, JPEG, or WebP image")

    try:
        res = ENGINE.analyze_image_bytes(raw)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    assessment_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """INSERT INTO embryo_assessments(
                assessment_id, cycle_hash, embryo_well_id, filename, width, height,
                blur_score, is_blurry, pred_exp_grade, pred_icm_grade, pred_te_grade,
                gardner_score, exp_probs_json, icm_probs_json, te_probs_json,
                implantation_p, milestones_json, attn_weights_json,
                gradcam_png_b64, original_png_b64, model_mode, latency_ms, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                assessment_id,
                cycle_hash,
                embryo_well_id,
                filename,
                width,
                height,
                res["blur_score"],
                int(res["is_blurry"]),
                res["pred_exp_grade"],
                res["pred_icm_grade"],
                res["pred_te_grade"],
                res["gardner_score"],
                json.dumps(res["exp_probs"]),
                json.dumps(res["icm_probs"]),
                json.dumps(res["te_probs"]),
                res["implantation_p"],
                json.dumps(res["milestones"]),
                json.dumps(res["attn_weights"]),
                res["gradcam_png_b64"],
                res["original_png_b64"],
                res["model_mode"],
                res["latency_ms"],
                now_iso,
            ),
        )
        con.execute(
            "INSERT INTO audit_log(assessment_id, actor, action, details, created_at) VALUES (?,?,?,?,?)",
            (
                assessment_id,
                "system:stream_a",
                "AI_INFERENCE",
                json.dumps({"gardner_score": res["gardner_score"], "implantation_p": res["implantation_p"], "mode": res["model_mode"]}),
                now_iso,
            ),
        )

    return {
        "assessment_id": assessment_id,
        "cycle_hash": cycle_hash,
        "embryo_well_id": embryo_well_id,
        "filename": filename,
        "width": width,
        "height": height,
        **res,
        "created_at": now_iso,
    }


@app.post("/api/v1/embryos/analyze")
async def analyze_embryo_v1(
    image: UploadFile = File(...),
    cycle_hash: str = Form("cycle-demo-01"),
    embryo_well_id: str = Form("W01"),
):
    return await _handle_embryo_analysis(image, cycle_hash, embryo_well_id)


@app.post("/api/embryos/analyze")
async def analyze_embryo_compat(
    image: UploadFile = File(...),
    cycle_hash: str = Form("cycle-demo-01"),
    embryo_well_id: str = Form("W01"),
):
    return await _handle_embryo_analysis(image, cycle_hash, embryo_well_id)


def _row_to_summary(row: tuple) -> dict[str, Any]:
    (
        assessment_id,
        cycle_hash,
        embryo_well_id,
        filename,
        gardner_score,
        pred_exp,
        pred_icm,
        pred_te,
        implantation_p,
        milestones_json,
        blur_score,
        is_blurry,
        model_mode,
        latency_ms,
        reviewed_by,
        review_decision,
        review_override_grade,
        created_at,
    ) = row
    return {
        "assessment_id": assessment_id,
        "cycle_hash": cycle_hash,
        "embryo_well_id": embryo_well_id,
        "filename": filename,
        "gardner_score": gardner_score,
        "pred_exp_grade": pred_exp,
        "pred_icm_grade": pred_icm,
        "pred_te_grade": pred_te,
        "implantation_p": implantation_p,
        "milestones": json.loads(milestones_json),
        "blur_score": blur_score,
        "is_blurry": bool(is_blurry),
        "model_mode": model_mode,
        "latency_ms": latency_ms,
        "reviewed_by": reviewed_by,
        "review_decision": review_decision,
        "review_override_grade": review_override_grade,
        "created_at": created_at,
    }


@app.get("/api/v1/cycles/{cycle_hash}/rank")
def rank_cycle_embryos(cycle_hash: str):
    with sqlite3.connect(DB_PATH) as con:
        rows = con.execute(
            """SELECT assessment_id, cycle_hash, embryo_well_id, filename, gardner_score,
                      pred_exp_grade, pred_icm_grade, pred_te_grade, implantation_p,
                      milestones_json, blur_score, is_blurry, model_mode, latency_ms,
                      reviewed_by, review_decision, review_override_grade, created_at
               FROM embryo_assessments
               WHERE cycle_hash = ?
               ORDER BY implantation_p DESC, created_at DESC""",
            (cycle_hash,),
        ).fetchall()
    return {"cycle_hash": cycle_hash, "embryos": [_row_to_summary(r) for r in rows]}


@app.get("/api/v1/embryos")
def list_recent_embryos():
    with sqlite3.connect(DB_PATH) as con:
        rows = con.execute(
            """SELECT assessment_id, cycle_hash, embryo_well_id, filename, gardner_score,
                      pred_exp_grade, pred_icm_grade, pred_te_grade, implantation_p,
                      milestones_json, blur_score, is_blurry, model_mode, latency_ms,
                      reviewed_by, review_decision, review_override_grade, created_at
               FROM embryo_assessments
               ORDER BY created_at DESC LIMIT 50"""
        ).fetchall()
    return {"embryos": [_row_to_summary(r) for r in rows]}


@app.get("/api/v1/embryos/{assessment_id}/xai")
def get_embryo_xai(assessment_id: str):
    with sqlite3.connect(DB_PATH) as con:
        row = con.execute(
            """SELECT assessment_id, gardner_score, implantation_p, exp_probs_json,
                      icm_probs_json, te_probs_json, milestones_json, attn_weights_json,
                      gradcam_png_b64, original_png_b64, blur_score, is_blurry,
                      reviewed_by, review_decision, review_override_grade, review_note, reviewed_at
               FROM embryo_assessments WHERE assessment_id = ?""",
            (assessment_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(404, "Assessment not found")
    return {
        "assessment_id": row[0],
        "gardner_score": row[1],
        "implantation_p": row[2],
        "exp_probs": json.loads(row[3]),
        "icm_probs": json.loads(row[4]),
        "te_probs": json.loads(row[5]),
        "milestones": json.loads(row[6]),
        "attn_weights": json.loads(row[7]),
        "gradcam_png_b64": row[8],
        "original_png_b64": row[9],
        "blur_score": row[10],
        "is_blurry": bool(row[11]),
        "reviewed_by": row[12],
        "review_decision": row[13],
        "review_override_grade": row[14],
        "review_note": row[15],
        "reviewed_at": row[16],
    }


@app.post("/api/v1/embryos/{assessment_id}/signoff")
def signoff_embryo(assessment_id: str, payload: SignoffRequest):
    if payload.decision not in {"approved", "overridden"}:
        raise HTTPException(400, "decision must be 'approved' or 'overridden'")
    now_iso = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as con:
        cur = con.execute(
            """UPDATE embryo_assessments
               SET reviewed_by = ?, review_decision = ?, review_override_grade = ?,
                   review_note = ?, reviewed_at = ?
               WHERE assessment_id = ?""",
            (
                payload.reviewer.strip() or "Embryologist",
                payload.decision,
                payload.override_grade,
                payload.note,
                now_iso,
                assessment_id,
            ),
        )
        if cur.rowcount == 0:
            raise HTTPException(404, "Assessment not found")
        con.execute(
            "INSERT INTO audit_log(assessment_id, actor, action, details, created_at) VALUES (?,?,?,?,?)",
            (
                assessment_id,
                payload.reviewer.strip() or "Embryologist",
                f"SIGNOFF_{payload.decision.upper()}",
                json.dumps({"override_grade": payload.override_grade, "note": payload.note}),
                now_iso,
            ),
        )
    return {
        "assessment_id": assessment_id,
        "reviewed_by": payload.reviewer.strip() or "Embryologist",
        "review_decision": payload.decision,
        "review_override_grade": payload.override_grade,
        "reviewed_at": now_iso,
    }


@app.get("/api/v1/models/metrics")
def get_model_metrics():
    out: dict[str, Any] = {}
    for key, fname in (
        ("stream_b", "stream_b_eval.json"),
        ("stream_a_stage1", "stage1_eval.json"),
        ("stream_a_stage2", "stage2_eval.json"),
    ):
        p = ART_DIR / fname
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out
