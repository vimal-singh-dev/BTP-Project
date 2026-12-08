from __future__ import annotations

import asyncio
import io
import random
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "backend" / "db" / "prototype.sqlite3"
WEB_PATH = ROOT / "frontend"
READINGS: list[dict] = []
ALERTS: list[dict] = []
FAULT: str | None = None
TICK = 0
LIMITS = {"temperature_c": (36.9, 37.1), "co2_percent": (5.5, 6.5), "o2_percent": (4.5, 5.5), "humidity_percent": (80, 100)}


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS telemetry (
          id INTEGER PRIMARY KEY, recorded_at TEXT, temperature_c REAL, co2_percent REAL,
          o2_percent REAL, humidity_percent REAL, door_open INTEGER, anomaly_score REAL,
          alert TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS embryo_demo (
          id INTEGER PRIMARY KEY, filename TEXT, width INTEGER, height INTEGER,
          note TEXT, created_at TEXT)""")
        rows = con.execute("SELECT recorded_at,temperature_c,co2_percent,o2_percent,humidity_percent,door_open,anomaly_score,alert FROM telemetry ORDER BY id DESC LIMIT 120").fetchall()
    READINGS.clear()
    READINGS.extend(dict(zip(("recorded_at", "temperature_c", "co2_percent", "o2_percent", "humidity_percent", "door_open", "anomaly_score", "alert"), row)) for row in reversed(rows))
    ALERTS.clear()
    ALERTS.extend(item for item in reversed(READINGS) if item["alert"])
    del ALERTS[:-50]


def reading() -> dict:
    global TICK
    TICK += 1
    temp, co2, o2, humidity = (37 + random.gauss(0, .025), 6 + random.gauss(0, .04),
                               5 + random.gauss(0, .05), 95 + random.gauss(0, .7))
    door = False
    if FAULT == "thermal_drift":
        temp += min(TICK * .004, .34)
    elif FAULT == "door_open":
        temp -= .20
        co2 -= .65
        door = True
    elif FAULT == "co2_drop":
        co2 -= 1.0
    elif FAULT == "sensor_flatline":
        temp = 36.6
    vals = {"temperature_c": round(temp, 3), "co2_percent": round(co2, 3),
            "o2_percent": round(o2, 3), "humidity_percent": round(humidity, 2)}
    deviations = [max(lo - v, 0, v - hi) / max(hi - lo, .01) for k, (lo, hi) in LIMITS.items() for v in [vals[k]]]
    score = round(max(deviations), 3)
    problems = [k.replace("_", " ") for k, (lo, hi) in LIMITS.items() if not lo <= vals[k] <= hi]
    if door:
        problems.append("door open")
    alert = ", ".join(problems) if problems else None
    return {"recorded_at": datetime.now(timezone.utc).isoformat(), **vals, "door_open": door,
            "anomaly_score": score, "alert": alert}


async def simulator() -> None:
    while True:
        item = reading()
        READINGS.append(item)
        del READINGS[:-120]
        if item["alert"]:
            ALERTS.insert(0, item)
            del ALERTS[50:]
        with sqlite3.connect(DB_PATH) as con:
            con.execute("INSERT INTO telemetry(recorded_at,temperature_c,co2_percent,o2_percent,humidity_percent,door_open,anomaly_score,alert) VALUES(?,?,?,?,?,?,?,?)",
                        (item["recorded_at"], item["temperature_c"], item["co2_percent"], item["o2_percent"], item["humidity_percent"], item["door_open"], item["anomaly_score"], item["alert"]))
        await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    task = asyncio.create_task(simulator())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Embryology AI Prototype", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_PATH), name="static")


@app.get("/")
def home():
    return FileResponse(WEB_PATH / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "embryology-ai-prototype", "mode": "simulation"}


@app.get("/api/telemetry")
def telemetry():
    return {"items": READINGS[-60:], "alerts": ALERTS[:20], "active_fault": FAULT}


@app.post("/api/fault/{fault_name}")
def set_fault(fault_name: str):
    global FAULT, TICK
    if fault_name not in {"thermal_drift", "door_open", "co2_drop", "sensor_flatline", "clear"}:
        raise HTTPException(400, "Unknown fault scenario")
    FAULT = None if fault_name == "clear" else fault_name
    TICK = 0
    return {"active_fault": FAULT or "none"}


@app.post("/api/embryos/analyze")
async def analyze_embryo(image: UploadFile = File(...)):
    raw = await image.read(12 * 1024 * 1024 + 1)
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(413, "Image must be smaller than 12 MB")
    filename = Path(image.filename or "image").name[:180]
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
    with sqlite3.connect(DB_PATH) as con:
        cur = con.execute("INSERT INTO embryo_demo(filename,width,height,note,created_at) VALUES(?,?,?,?,?)",
                          (filename, width, height,
                           "Image validated. No trained embryo model is installed; no clinical grade is produced.",
                           datetime.now(timezone.utc).isoformat()))
        record_id = cur.lastrowid
    return {"id": record_id, "filename": filename,
            "width": width, "height": height, "mode": "image_ingestion_demo",
            "message": "Image received and validated. This prototype has no trained embryo model and does not generate a clinical grade."}
