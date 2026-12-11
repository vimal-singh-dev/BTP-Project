"""FastAPI REST & WebSocket integration tests."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.main import app

ROOT = Path(__file__).resolve().parents[1]


def _sample_png_bytes() -> bytes:
    sample_img = ROOT / "data" / "figshare" / "Images" / "0001_01.png"
    if sample_img.exists():
        return sample_img.read_bytes()
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=(140, 150, 155)).save(buf, format="PNG")
    return buf.getvalue()


def test_full_api_workflow():
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "three-canvas" in r.text

        rw = client.get("/workstation")
        assert rw.status_code == 200
        assert "Blastocyst Assessment" in rw.text

        rc = client.get("/api/v1/charts/fig_stream_a_heatmap.png")
        assert rc.status_code == 200
        assert client.get("/api/v1/charts/not_allowed.png").status_code == 404

        rd = client.get("/api/v1/docs/Embryology_AI_Research_Paper.pdf")
        assert rd.status_code == 200
        assert client.get("/api/v1/docs/secret.pdf").status_code == 404

        h = client.get("/api/health").json()
        assert h["status"] == "ok"
        assert h["models"]["stream_b_ready"] is True
        assert h["models"]["stream_a_ready"] is True

        # Fault injection & clear
        assert client.post("/api/fault/door_open").json()["active_fault"] == "door_open"
        assert client.post("/api/fault/clear").json()["active_fault"] == "none"
        assert client.post("/api/fault/unknown_fault").status_code == 400

        # Telemetry
        tel = client.get("/api/telemetry").json()
        assert "items" in tel and len(tel["items"]) > 0

        # Invalid image extension
        bad = client.post(
            "/api/v1/embryos/analyze",
            files={"image": ("bad.txt", b"not-an-image", "text/plain")},
        )
        assert bad.status_code == 400

        # Valid embryo analysis
        png_bytes = _sample_png_bytes()
        resp = client.post(
            "/api/v1/embryos/analyze",
            files={"image": ("0001_01.png", png_bytes, "image/png")},
            data={"cycle_hash": "cycle-test-99", "embryo_well_id": "W03"},
        )
        assert resp.status_code == 200
        body = resp.json()
        aid = body["assessment_id"]
        assert body["gardner_score"]
        assert 0.0 <= body["implantation_p"] <= 1.0
        assert body["gradcam_png_b64"].startswith("data:image/png;base64,")
        assert len(body["attn_weights"]) > 0

        # Ranked cycle queue
        q = client.get("/api/v1/cycles/cycle-test-99/rank").json()
        assert any(e["assessment_id"] == aid for e in q["embryos"])

        # XAI endpoint
        xai = client.get(f"/api/v1/embryos/{aid}/xai").json()
        assert xai["assessment_id"] == aid
        assert xai["gradcam_png_b64"].startswith("data:image/png;base64,")

        # Clinical sign-off
        so = client.post(
            f"/api/v1/embryos/{aid}/signoff",
            json={
                "reviewer": "Dr. Test",
                "decision": "approved",
                "note": "Verified ICM & TE morphology",
            },
        )
        assert so.status_code == 200
        assert so.json()["review_decision"] == "approved"

        # Model benchmarks
        bm = client.get("/api/v1/models/metrics").json()
        assert "stream_b" in bm
