"""Train, calibrate, export (ONNX), and evaluate Stream B LSTM Autoencoder."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from ml.stream_b_autoencoder import (
    StreamBConfig,
    TelemetryAnomalyScorer,
    TelemetryLSTMAutoencoder,
    reconstruction_error_np,
)
from telemetry_sim.simulator import (
    CHANNELS,
    generate_fault_test_streams,
    generate_nominal_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "ml" / "checkpoints"
ART_DIR = ROOT / "ml" / "artifacts"


def make_windows(data: np.ndarray, window_size: int = 30, stride: int = 1) -> np.ndarray:
    """Create sliding windows of shape (N_win, W, M)."""
    n = len(data)
    if n < window_size:
        return np.empty((0, window_size, data.shape[1]), dtype=np.float32)
    indices = range(0, n - window_size + 1, stride)
    return np.stack([data[i : i + window_size] for i in indices]).astype(np.float32)


def train_stream_b(
    days: float = 30.0,
    window_size: int = 30,
    batch_size: int = 64,
    max_epochs: int = 30,
    patience: int = 8,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stream B] Training on device: {device}")

    raw_nominal = generate_nominal_dataset(days=days, dt_seconds=10.0, seed=42)
    n_total = len(raw_nominal)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    train_raw = raw_nominal[:n_train]
    val_raw = raw_nominal[n_train : n_train + n_val]
    test_nom_raw = raw_nominal[n_train + n_val :]

    # Fit scaler strictly on training split
    mean = train_raw.mean(axis=0)
    std = train_raw.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    train_norm = (train_raw - mean) / std
    val_norm = (val_raw - mean) / std

    # Stride 3 on 30-day train gives ~60k clean windows for fast, thorough training
    X_train = make_windows(train_norm, window_size=window_size, stride=3)
    X_val = make_windows(val_norm, window_size=window_size, stride=3)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val)), batch_size=batch_size * 2, shuffle=False)

    model = TelemetryLSTMAutoencoder(input_dim=len(CHANNELS), hidden_dim=64, bottleneck_dim=32, seq_len=window_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                recon = model(batch)
                val_losses.append(criterion(recon, batch).item())

        tr_loss = float(np.mean(train_losses))
        va_loss = float(np.mean(val_losses))
        scheduler.step(va_loss)
        print(f"[Stream B] Epoch {epoch:02d}/{max_epochs} | train_mse={tr_loss:.6f} | val_mse={va_loss:.6f}")

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[Stream B] Early stopping at epoch {epoch}")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to("cpu").eval()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    pt_path = CKPT_DIR / "stream_b_autoencoder.pt"
    torch.save(model.state_dict(), pt_path)

    # Calibrate mu_val, sigma_val, tau_alert = mu_val + 3 * sigma_val
    val_errs = []
    with torch.no_grad():
        for (batch,) in val_loader:
            recon = model(batch).numpy()
            val_errs.append(reconstruction_error_np(batch.numpy(), recon))
    val_errs_arr = np.concatenate(val_errs)
    mu_val = float(np.mean(val_errs_arr))
    sigma_val = float(np.std(val_errs_arr))
    tau_alert = mu_val + 3.0 * sigma_val

    config = StreamBConfig(
        seq_len=window_size,
        mean=mean.tolist(),
        std=std.tolist(),
        mu_val=mu_val,
        sigma_val=sigma_val,
        tau_alert=tau_alert,
    )
    config_path = ART_DIR / "stream_b_config.json"
    config.save(config_path)

    # Export to ONNX
    onnx_path = ART_DIR / "stream_b_autoencoder.onnx"
    dummy_input = torch.randn(1, window_size, len(CHANNELS), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["telemetry_window"],
        output_names=["reconstructed_window"],
        dynamic_axes={"telemetry_window": {0: "batch"}, "reconstructed_window": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"[Stream B] Exported ONNX model to {onnx_path}")

    # Evaluate on held-out nominal test set + 4 synthetic fault streams via ONNX Runtime
    scorer = TelemetryAnomalyScorer(config=config, onnx_path=onnx_path)
    test_nom_windows = make_windows(test_nom_raw, window_size=window_size, stride=5)

    nom_alerts = 0
    latencies_ms = []
    for win in test_nom_windows[:2000]:
        t_start = time.perf_counter()
        res = scorer.score_window(win)
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
        if res["alert_triggered"]:
            nom_alerts += 1
    far_pct = (nom_alerts / min(len(test_nom_windows), 2000)) * 100.0

    # Fault streams evaluation
    fault_streams = generate_fault_test_streams(dt_seconds=10.0, seed=123)
    all_scores = []
    all_labels = []
    fault_reports = {}

    for fault_name, (series, labels) in fault_streams.items():
        scorer.consecutive_above = 0
        f_scores = []
        f_labels = []
        detected_step = None
        for i in range(window_size, len(series) + 1):
            win = series[i - window_size : i]
            lbl = int(labels[i - 1])
            res = scorer.score_window(win)
            f_scores.append(res["anomaly_score"])
            f_labels.append(lbl)
            if lbl == 1 and res["alert_triggered"] and detected_step is None:
                detected_step = i - int(np.argmax(labels == 1))

        ap = float(average_precision_score(f_labels, f_scores))
        auc = float(roc_auc_score(f_labels, f_scores))
        fault_reports[fault_name] = {
            "pr_auc": round(ap, 4),
            "roc_auc": round(auc, 4),
            "steps_to_detect": detected_step,
        }
        all_scores.extend(f_scores)
        all_labels.extend(f_labels)

    overall_pr_auc = float(average_precision_score(all_labels, all_scores))
    overall_roc_auc = float(roc_auc_score(all_labels, all_scores))
    p99_latency_ms = float(np.percentile(latencies_ms, 99))

    eval_summary = {
        "mu_val": round(mu_val, 6),
        "sigma_val": round(sigma_val, 6),
        "tau_alert": round(tau_alert, 6),
        "nominal_false_alarm_rate_pct": round(far_pct, 3),
        "overall_pr_auc": round(overall_pr_auc, 4),
        "overall_roc_auc": round(overall_roc_auc, 4),
        "p99_inference_latency_ms": round(p99_latency_ms, 3),
        "fault_breakdown": fault_reports,
    }
    eval_path = ART_DIR / "stream_b_eval.json"
    eval_path.write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print("[Stream B] Evaluation summary:")
    print(json.dumps(eval_summary, indent=2))
    return eval_summary


if __name__ == "__main__":
    train_stream_b()
