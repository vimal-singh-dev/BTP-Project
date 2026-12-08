"""Unit tests for Stream A, Stream B, preprocessing, and anti-leakage splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ml.preprocessing import normalize_tensor_hwc, preprocess_embryo_frame
from ml.stream_a_model import (
    EmbryoHybridCNNLSTM,
    EmbryoStaticClassifier,
    FocalLoss,
    generate_gradcam_heatmap,
)
from ml.stream_b_autoencoder import StreamBConfig, TelemetryAnomalyScorer
from telemetry_sim.simulator import IncubatorTelemetrySimulator

ROOT = Path(__file__).resolve().parents[1]


def test_telemetry_simulator_nominal_and_faults():
    sim = IncubatorTelemetrySimulator(dt_seconds=10.0, seed=42)
    nom = [sim.step() for _ in range(10)]
    temps = [s.temperature_c for s in nom]
    assert all(36.7 <= t <= 37.3 for t in temps)
    assert all(s.door_open == 0 for s in nom)

    sim.set_fault("door_open")
    door_sample = sim.step()
    assert door_sample.door_open == 1
    assert door_sample.co2_percent < 5.6

    sim.set_fault("sensor_flatline")
    flat = [sim.step().temperature_c for _ in range(6)]
    assert np.std(flat) < 1e-6


def test_stream_b_onnx_scorer():
    cfg_path = ROOT / "ml" / "artifacts" / "stream_b_config.json"
    onnx_path = ROOT / "ml" / "artifacts" / "stream_b_autoencoder.onnx"
    assert cfg_path.exists() and onnx_path.exists()

    scorer = TelemetryAnomalyScorer(StreamBConfig.load(cfg_path), onnx_path=onnx_path)
    sim = IncubatorTelemetrySimulator(dt_seconds=10.0, seed=7)
    nom_win = np.asarray([sim.step().as_vector() for _ in range(30)], dtype=np.float32)
    res_nom = scorer.score_window(nom_win)
    assert res_nom["alert_triggered"] is False

    sim.set_fault("co2_drop")
    fault_win = np.vstack([nom_win[10:], np.asarray([sim.step().as_vector() for _ in range(10)], dtype=np.float32)])
    res_fault = scorer.score_window(fault_win)
    assert res_fault["alert_triggered"] is True


def test_preprocessing_and_gradcam():
    img = np.full((320, 320, 3), 128, dtype=np.uint8)
    # Draw synthetic circular zona pellucida
    import cv2
    cv2.circle(img, (160, 160), 90, (200, 200, 200), 4)
    cv2.circle(img, (145, 150), 25, (80, 80, 80), -1)

    rgb_224, meta = preprocess_embryo_frame(img, size=224)
    assert rgb_224.shape == (224, 224, 3)
    assert "blur_score" in meta and "roi_box" in meta

    chw = normalize_tensor_hwc(rgb_224)
    assert chw.shape == (3, 224, 224)

    static_m = EmbryoStaticClassifier(backbone="efficientnet_b3", pretrained=False)
    cam = generate_gradcam_heatmap(static_m, torch.from_numpy(chw[None]), target_head="icm")
    assert cam.shape == (224, 224)
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0


def test_hybrid_cnn_bilstm_forward_and_focal_loss():
    model = EmbryoHybridCNNLSTM(backbone="efficientnet_b3", pretrained=False, hidden_dim=64)
    x = torch.randn(2, 4, 3, 224, 224)
    out = model(x)
    assert out["exp"].shape == (2, 6)
    assert out["icm"].shape == (2, 3)
    assert out["te"].shape == (2, 3)
    assert out["imp"].shape == (2,)
    assert out["mk"].shape == (2, 5)
    assert out["attn_weights"].shape == (2, 4)

    loss_fn = FocalLoss(gamma=2.0)
    loss = loss_fn(out["icm"], torch.tensor([0, -1]))
    assert torch.isfinite(loss) and float(loss.item()) >= 0.0


def test_zero_patient_leakage_manifest():
    manifest = ROOT / "data" / "figshare" / "manifest_5fold.csv"
    if not manifest.exists():
        return
    df = pd.read_csv(manifest)
    for f in range(5):
        val_p = set(df.loc[df["fold"] == f, "patient_id"])
        tr_p = set(df.loc[df["fold"] != f, "patient_id"])
        assert len(val_p & tr_p) == 0
