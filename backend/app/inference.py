"""Dual-Stream ONNX Runtime & Grad-CAM Inference Engine for FastAPI (Algorithm 1)."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from ml.preprocessing import normalize_tensor_hwc, preprocess_embryo_frame
from ml.stream_a_model import (
    EmbryoHybridCNNLSTM,
    EmbryoStaticClassifier,
    generate_gradcam_heatmap,
    overlay_gradcam_base64,
)
from ml.stream_b_autoencoder import StreamBConfig, TelemetryAnomalyScorer

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "ml" / "artifacts"
CKPT_DIR = ROOT / "ml" / "checkpoints"

ICM_LABELS = ["A", "B", "C"]
TE_LABELS = ["A", "B", "C"]
# Kromp et al. EXP 0..4 maps to Gardner Expansion 1..5 (and 6 if extended)
EXP_LABELS = [1, 2, 3, 4, 5, 6]


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / np.sum(e)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def _rgb_to_base64_png(rgb_224: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_224).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class DualStreamInferenceEngine:
    """Manages Stream A (Visual Morphokinetic + Grad-CAM) and Stream B (Telemetry AE)."""

    def __init__(self) -> None:
        self.stream_b_scorer: TelemetryAnomalyScorer | None = None
        self.stream_a_onnx: ort.InferenceSession | None = None
        self.stream_a_mode: str = "uninitialized"
        self.stream_a_pt: torch.nn.Module | None = None
        self.seq_len: int = 16
        self._load_models()

    def _load_models(self) -> None:
        # Load Stream B
        sb_cfg_path = ART_DIR / "stream_b_config.json"
        sb_onnx_path = ART_DIR / "stream_b_autoencoder.onnx"
        sb_pt_path = CKPT_DIR / "stream_b_autoencoder.pt"
        if sb_cfg_path.exists() and (sb_onnx_path.exists() or sb_pt_path.exists()):
            cfg = StreamBConfig.load(sb_cfg_path)
            self.stream_b_scorer = TelemetryAnomalyScorer(
                config=cfg,
                onnx_path=sb_onnx_path if sb_onnx_path.exists() else None,
                pt_path=sb_pt_path if sb_pt_path.exists() else None,
            )

        # Load Stream A (prefer Stage 2 Hybrid ONNX, fallback to Stage 1 Static ONNX)
        s2_onnx = ART_DIR / "stream_a_hybrid.onnx"
        s2_pt = CKPT_DIR / "stream_a_hybrid.pt"
        s1_onnx = ART_DIR / "stage1_efficientnet_b3.onnx"
        s1_pt = CKPT_DIR / "stage1_efficientnet_b3.pt"

        if s2_onnx.exists():
            self.stream_a_onnx = ort.InferenceSession(str(s2_onnx), providers=["CPUExecutionProvider"])
            self.stream_a_mode = "hybrid_cnn_bilstm"
            if s2_pt.exists():
                m = EmbryoHybridCNNLSTM(backbone="efficientnet_b3", pretrained=False, hidden_dim=256, drop=0.2)
                m.load_state_dict(torch.load(s2_pt, map_location="cpu", weights_only=True))
                m.eval()
                self.stream_a_pt = m
        elif s1_onnx.exists():
            self.stream_a_onnx = ort.InferenceSession(str(s1_onnx), providers=["CPUExecutionProvider"])
            self.stream_a_mode = "static_efficientnet_b3"
            if s1_pt.exists():
                m = EmbryoStaticClassifier(backbone="efficientnet_b3", pretrained=False, drop=0.2)
                m.load_state_dict(torch.load(s1_pt, map_location="cpu", weights_only=True))
                m.eval()
                self.stream_a_pt = m

    def reload(self) -> None:
        self._load_models()

    def status(self) -> dict[str, Any]:
        return {
            "stream_a_ready": self.stream_a_onnx is not None,
            "stream_a_mode": self.stream_a_mode,
            "gradcam_ready": self.stream_a_pt is not None,
            "stream_b_ready": self.stream_b_scorer is not None,
            "tau_alert": round(self.stream_b_scorer.config.tau_alert, 5) if self.stream_b_scorer else None,
        }

    def analyze_image_bytes(self, raw_bytes: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode image bytes.")

        rgb_224, meta = preprocess_embryo_frame(bgr, size=224)
        chw = normalize_tensor_hwc(rgb_224)

        if self.stream_a_onnx is None:
            raise RuntimeError("Stream A model is not loaded yet.")

        if self.stream_a_mode == "hybrid_cnn_bilstm":
            # Build T-frame progressive sequence for single-image upload
            frames = np.empty((1, self.seq_len, 3, 224, 224), dtype=np.float32)
            for t in range(self.seq_len):
                prog = (t + 1) / self.seq_len
                scale = 0.85 + 0.15 * prog
                ch, cw = int(224 * scale), int(224 * scale)
                y0, x0 = (224 - ch) // 2, (224 - cw) // 2
                crop = cv2.resize(rgb_224[y0 : y0 + ch, x0 : x0 + cw], (224, 224), interpolation=cv2.INTER_LINEAR)
                frames[0, t] = normalize_tensor_hwc(crop)

            exp_l, icm_l, te_l, imp_l, mk_v, attn_w = self.stream_a_onnx.run(None, {"frames": frames})
            exp_probs = _softmax(exp_l[0])
            icm_probs = _softmax(icm_l[0])
            te_probs = _softmax(te_l[0])
            imp_p = _sigmoid(float(imp_l[0]))
            milestones = {
                "t2": round(float(mk_v[0, 0]), 1),
                "t4": round(float(mk_v[0, 1]), 1),
                "t8": round(float(mk_v[0, 2]), 1),
                "tM": round(float(mk_v[0, 3]), 1),
                "tB": round(float(mk_v[0, 4]), 1),
            }
            attn_weights = [round(float(x), 4) for x in attn_w[0].tolist()]
            pt_input = torch.from_numpy(frames)
        else:
            batch = chw[None, :, :, :]
            exp_l, icm_l, te_l, imp_l, _ = self.stream_a_onnx.run(None, {"image": batch})
            exp_probs = _softmax(exp_l[0])
            icm_probs = _softmax(icm_l[0])
            te_probs = _softmax(te_l[0])
            imp_p = _sigmoid(float(imp_l[0]))
            # Stage-1 static fallback estimates nominal morphokinetic milestones
            exp_idx_tmp = int(np.argmax(exp_probs))
            milestones = {
                "t2": 26.5,
                "t4": 38.2,
                "t8": 56.4,
                "tM": 85.0,
                "tB": round(106.0 - exp_idx_tmp * 1.5, 1),
            }
            attn_weights = [round(1.0 / self.seq_len, 4)] * self.seq_len
            pt_input = torch.from_numpy(batch)

        exp_idx = int(np.argmax(exp_probs))
        icm_idx = int(np.argmax(icm_probs))
        te_idx = int(np.argmax(te_probs))

        pred_exp = EXP_LABELS[exp_idx]
        pred_icm = ICM_LABELS[icm_idx]
        pred_te = TE_LABELS[te_idx]

        # On-demand Grad-CAM XAI overlay
        gradcam_b64 = None
        if self.stream_a_pt is not None:
            cam = generate_gradcam_heatmap(self.stream_a_pt, pt_input, target_head="icm", class_idx=icm_idx)
            gradcam_b64 = overlay_gradcam_base64(rgb_224, cam, alpha=0.45)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "pred_exp_grade": pred_exp,
            "pred_icm_grade": pred_icm,
            "pred_te_grade": pred_te,
            "gardner_score": f"{pred_exp}{pred_icm}{pred_te}",
            "exp_probs": [round(float(x), 4) for x in exp_probs.tolist()],
            "icm_probs": [round(float(x), 4) for x in icm_probs.tolist()],
            "te_probs": [round(float(x), 4) for x in te_probs.tolist()],
            "implantation_p": round(imp_p, 4),
            "milestones": milestones,
            "attn_weights": attn_weights,
            "blur_score": meta["blur_score"],
            "is_blurry": meta["is_blurry"],
            "roi_box": meta["roi_box"],
            "original_png_b64": _rgb_to_base64_png(rgb_224),
            "gradcam_png_b64": gradcam_b64,
            "model_mode": self.stream_a_mode,
            "latency_ms": latency_ms,
        }
