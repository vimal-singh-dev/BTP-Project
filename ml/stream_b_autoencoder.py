"""Stream B: Unsupervised LSTM Autoencoder for Incubator Telemetry Anomaly Detection.

Implements Section 4.7 of the research monograph:
- Sliding window X_k in R^(W x M) with W=30 (5 min @ 10s cadence), M=5 channels.
- Encoder LSTM -> bottleneck c_k in R^32 -> Decoder LSTM reconstructing in reverse order.
- Normalized squared Frobenius norm e_k = ||X_k - X_hat_k||_F^2 / (W * M).
- Dynamic threshold tau_alert = mu_val + 3 * sigma_val, paired with dual-gate alerting
  (2 consecutive windows above tau_alert) and deterministic hard clinical guardrails.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from telemetry_sim.simulator import CHANNELS, HARD_LIMITS


class TelemetryLSTMAutoencoder(nn.Module):
    """Unsupervised LSTM Autoencoder with 32-dim bottleneck and reverse-order reconstruction."""

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 64,
        bottleneck_dim: int = 32,
        seq_len: int = 30,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.seq_len = seq_len

        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.to_bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.Tanh(),
        )
        self.from_bottleneck = nn.Linear(bottleneck_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, M)
        _, (h_n, _) = self.encoder_lstm(x)
        c_k = self.to_bottleneck(h_n[-1])  # (B, 32)
        dec_init = torch.tanh(self.from_bottleneck(c_k))  # (B, hidden_dim)
        dec_in = dec_init.unsqueeze(1).repeat(1, x.size(1), 1)  # (B, W, hidden_dim)
        dec_out, _ = self.decoder_lstm(dec_in)
        # Reconstruct in reverse temporal order, then flip back to match x
        x_hat_rev = self.output_proj(dec_out)
        x_hat = torch.flip(x_hat_rev, dims=[1])
        return x_hat


def reconstruction_error_np(x_norm: np.ndarray, x_hat_norm: np.ndarray) -> np.ndarray:
    """Compute normalized squared Frobenius norm e_k per window: shape (B,)."""
    diff = x_norm - x_hat_norm
    return np.mean(diff * diff, axis=(1, 2))


@dataclass
class StreamBConfig:
    seq_len: int
    mean: list[float]
    std: list[float]
    mu_val: float
    sigma_val: float
    tau_alert: float

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "StreamBConfig":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


class TelemetryAnomalyScorer:
    """Runtime Stream B scorer supporting ONNX Runtime or PyTorch + hard guardrails."""

    def __init__(self, config: StreamBConfig, onnx_path: Path | None = None, pt_path: Path | None = None) -> None:
        self.config = config
        self.mean = np.asarray(config.mean, dtype=np.float32)
        self.std = np.asarray(config.std, dtype=np.float32)
        self.std = np.where(self.std < 1e-6, 1.0, self.std)
        self.consecutive_above = 0
        self._ort_session = None
        self._pt_model = None

        if onnx_path is not None and onnx_path.exists():
            import onnxruntime as ort
            self._ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        elif pt_path is not None and pt_path.exists():
            model = TelemetryLSTMAutoencoder(input_dim=len(CHANNELS), seq_len=config.seq_len)
            model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
            model.eval()
            self._pt_model = model
        else:
            raise FileNotFoundError("Neither ONNX nor PyTorch weights found for Stream B.")

    def score_window(self, window: np.ndarray) -> dict:
        """Score a (W, 5) raw telemetry window. Returns e_k, ml_alert, guardrail_alert, reasons."""
        if window.shape != (self.config.seq_len, len(CHANNELS)):
            raise ValueError(f"Expected window shape ({self.config.seq_len}, {len(CHANNELS)}), got {window.shape}")

        x_norm = ((window.astype(np.float32) - self.mean) / self.std)[None, :, :]
        if self._ort_session is not None:
            x_hat = self._ort_session.run(None, {"telemetry_window": x_norm})[0]
        else:
            with torch.no_grad():
                x_hat = self._pt_model(torch.from_numpy(x_norm)).numpy()

        e_k = float(reconstruction_error_np(x_norm, x_hat)[0])
        above_tau = e_k > self.config.tau_alert
        if above_tau:
            self.consecutive_above += 1
        else:
            self.consecutive_above = 0

        # Dual-gate alerting: sustained >= 2 consecutive windows OR deterministic hard guardrails
        ml_alert = self.consecutive_above >= 2

        latest = window[-1]
        reasons: list[str] = []
        for idx, ch in enumerate(CHANNELS[:4]):
            lo, hi = HARD_LIMITS[ch]
            if not (lo <= float(latest[idx]) <= hi):
                reasons.append(f"{ch.replace('_', ' ')} out of hard limits")
        if int(round(float(latest[4]))) == 1:
            reasons.append("door open")

        # Check flatline (zero variance over last 6 samples = 60s @ 10s)
        if float(np.std(window[-6:, 0])) < 1e-4:
            reasons.append("temperature sensor flatline")

        guardrail_alert = len(reasons) > 0
        if ml_alert and not reasons:
            reasons.append(f"LSTM AE anomaly (e_k={e_k:.4f} > tau={self.config.tau_alert:.4f})")
        elif ml_alert:
            reasons.append(f"LSTM AE anomaly (e_k={e_k:.4f})")

        return {
            "anomaly_score": round(e_k, 5),
            "tau_alert": round(self.config.tau_alert, 5),
            "ml_alert": ml_alert,
            "guardrail_alert": guardrail_alert,
            "alert_triggered": ml_alert or guardrail_alert,
            "alert": ", ".join(reasons) if (ml_alert or guardrail_alert) else None,
        }
