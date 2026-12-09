"""Evaluate trained Stream A & Stream B models and generate heatmaps, pie charts, and efficiency plots."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_curve, auc
from torch.utils.data import DataLoader

from ml.metrics import compute_auc_roc, compute_ece, compute_macro_f1, compute_qwk
from ml.stream_a_model import EmbryoHybridCNNLSTM, EmbryoStaticClassifier, generate_gradcam_heatmap
from ml.stream_b_autoencoder import StreamBConfig, TelemetryAnomalyScorer
from ml.train_stage1 import FigshareBlastocystDataset
from ml.train_stage2 import TemporalEmbryoDataset, extract_zenodo_morphokinetics
from telemetry_sim.simulator import generate_fault_test_streams, generate_nominal_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "figshare"
MANIFEST_PATH = DATA_DIR / "manifest_5fold.csv"
ART_DIR = ROOT / "ml" / "artifacts"
CKPT_DIR = ROOT / "ml" / "checkpoints"
CHART_DIR = ART_DIR / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)


def plot_dataset_pie_charts(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=350)
    colors = ["#168b78", "#3b82f6", "#f59e0b", "#ef4444", "#8b5cf6"]

    # 1. Expansion Grade Distribution
    exp_vc = df[df["exp"] >= 0]["exp"].value_counts().sort_index()
    axes[0].pie(
        exp_vc.values,
        labels=[f"EXP {int(k)+1} ({v})" for k, v in exp_vc.items()],
        autopct="%1.1f%%",
        startangle=140,
        colors=colors[: len(exp_vc)],
        textprops={"fontsize": 8.5},
    )
    axes[0].set_title("Gardner Expansion (N=2,342)", fontsize=10.5, fontweight="bold")

    # 2. ICM Grade Distribution
    icm_map = {0: "Grade A", 1: "Grade B", 2: "Grade C"}
    icm_vc = df[df["icm"] >= 0]["icm"].value_counts().sort_index()
    axes[1].pie(
        icm_vc.values,
        labels=[f"{icm_map[int(k)]} ({v})" for k, v in icm_vc.items()],
        autopct="%1.1f%%",
        startangle=140,
        colors=["#168b78", "#f59e0b", "#ef4444"],
        textprops={"fontsize": 8.5},
    )
    axes[1].set_title("Inner Cell Mass (ICM) Grades", fontsize=10.5, fontweight="bold")

    # 3. Clinical Outcome (Heartbeat / Implantation)
    imp_vc = df[df["imp"] >= 0]["imp"].value_counts().sort_index()
    axes[2].pie(
        imp_vc.values,
        labels=[f"{'Positive' if int(k)==1 else 'Negative'} ({v})" for k, v in imp_vc.items()],
        autopct="%1.1f%%",
        startangle=140,
        colors=["#64748b", "#168b78"],
        textprops={"fontsize": 8.5},
    )
    axes[2].set_title("Clinical Implantation Outcome (N=754)", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(CHART_DIR / "fig_dataset_pie.png", dpi=350, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_heatmaps(exp_t, exp_p, icm_t, icm_p, te_t, te_p) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), dpi=350)
    specs = [
        ("Expansion (EXP 1–5)", exp_t, exp_p, ["1", "2", "3", "4", "5"], [0, 1, 2, 3, 4]),
        ("Inner Cell Mass (ICM)", icm_t, icm_p, ["A", "B", "C"], [0, 1, 2]),
        ("Trophectoderm (TE)", te_t, te_p, ["A", "B", "C"], [0, 1, 2]),
    ]
    for ax, (title, yt, yp, labels, valid_ids) in zip(axes, specs):
        mask = yt >= 0
        cm = confusion_matrix(yt[mask], yp[mask], labels=valid_ids)
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm_norm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Predicted Grade", fontsize=9.5)
        ax.set_ylabel("True Grade", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val_txt = f"{cm[r, c]}\n({cm_norm[r, c]*100:.0f}%)"
                txt_col = "white" if cm_norm[r, c] > 0.55 else "black"
                ax.text(c, r, val_txt, ha="center", va="center", color=txt_col, fontsize=7.5)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Row-Normalized Recall")
    plt.savefig(CHART_DIR / "fig_stream_a_heatmap.png", dpi=350, bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_metrics(imp_t_s1, imp_p_s1, imp_t_s2, imp_p_s2, s1_m, s2_m) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=350)

    # ROC Curve
    m1 = imp_t_s1 >= 0
    fpr1, tpr1, _ = roc_curve(imp_t_s1[m1], imp_p_s1[m1])
    auc1 = auc(fpr1, tpr1)
    m2 = imp_t_s2 >= 0
    fpr2, tpr2, _ = roc_curve(imp_t_s2[m2], imp_p_s2[m2])
    auc2 = auc(fpr2, tpr2)

    axes[0].plot(fpr1, tpr1, label=f"Stage 1 Static CNN (AUC = {auc1:.3f})", lw=2, color="#3b82f6")
    axes[0].plot(fpr2, tpr2, label=f"Stage 2 Hybrid CNN-Bi-LSTM (AUC = {auc2:.3f})", lw=2.3, color="#168b78")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_xlabel("False Positive Rate", fontsize=9.5)
    axes[0].set_ylabel("True Positive Rate", fontsize=9.5)
    axes[0].set_title("Implantation Prediction ROC (Gold-300)", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Bar comparison
    names = ["Mean Macro-F1", "EXP QWK", "ICM QWK", "TE QWK", "Imp AUC-ROC"]
    v1 = [s1_m["mean_macro_f1"], s1_m["exp_qwk"], s1_m["icm_qwk"], s1_m["te_qwk"], s1_m["imp_auc_roc"]]
    v2 = [s2_m["mean_macro_f1"], s2_m["exp_qwk"], s2_m["icm_qwk"], s2_m["te_qwk"], s2_m["imp_auc_roc"]]
    x = np.arange(len(names))
    w = 0.35
    axes[1].bar(x - w / 2, v1, w, label="Stage 1 (EfficientNet-B3)", color="#93c5fd", edgecolor="#2563eb")
    axes[1].bar(x + w / 2, v2, w, label="Stage 2 (Hybrid CNN-Bi-LSTM)", color="#168b78", edgecolor="#065f46")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=15, fontsize=8.5)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Score", fontsize=9.5)
    axes[1].set_title("Stage 1 vs Stage 2 Benchmark Comparison", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(CHART_DIR / "fig_stream_a_roc_comparison.png", dpi=350, bbox_inches="tight")
    plt.close(fig)


def plot_stream_b_and_efficiency(latencies: dict[str, dict[str, float]]) -> None:
    cfg = StreamBConfig.load(ART_DIR / "stream_b_config.json")
    scorer = TelemetryAnomalyScorer(cfg, onnx_path=ART_DIR / "stream_b_autoencoder.onnx")
    streams = generate_fault_test_streams(dt_seconds=10.0, seed=123)

    # Plot thermal drift & door_open reconstruction error
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=350)
    for ax, fname, title in [
        (axes[0], "door_open", "Door-Open Excursion: AE Error (e_k)"),
        (axes[1], "thermal_drift", "Gradual Thermal Drift: AE Error (e_k)"),
    ]:
        series, labels = streams[fname]
        scores = []
        scorer.consecutive_above = 0
        for i in range(30, len(series) + 1):
            res = scorer.score_window(series[i - 30 : i])
            scores.append(res["anomaly_score"])
        t_min = np.arange(len(scores)) * (10.0 / 60.0)
        ax.plot(t_min, scores, color="#168b78", lw=1.6, label="Reconstruction Error e_k")
        ax.axhline(cfg.tau_alert, color="#dc2626", ls="--", lw=1.4, label=f"tau_alert = {cfg.tau_alert:.3f}")
        ax.axvspan(t_min[150], t_min[-1], color="#fee2e2", alpha=0.55, label="Fault Injected Region")
        ax.set_xlabel("Elapsed Time (Minutes)", fontsize=9.5)
        ax.set_ylabel("Squared Frobenius Error e_k", fontsize=9.5)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(CHART_DIR / "fig_stream_b_detection.png", dpi=350, bbox_inches="tight")
    plt.close(fig)

    # Efficiency & Latency Heatmap
    fig, ax = plt.subplots(figsize=(9.0, 3.8), dpi=350)
    comp_names = list(latencies.keys())
    metric_cols = ["P50 Latency (ms)", "P95 Latency (ms)", "P99 Latency (ms)", "Throughput (items/s)"]
    mat = np.array([
        [latencies[k]["p50_ms"], latencies[k]["p95_ms"], latencies[k]["p99_ms"], latencies[k]["throughput"]]
        for k in comp_names
    ])
    # Normalize each column for heatmap color while displaying exact numbers
    mat_norm = mat / np.maximum(mat.max(axis=0, keepdims=True), 1e-6)
    im = ax.imshow(mat_norm, cmap="Teal" if "Teal" in plt.colormaps() else "BuGn", aspect="auto")
    ax.set_xticks(range(len(metric_cols)))
    ax.set_xticklabels(metric_cols, fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(comp_names)))
    ax.set_yticklabels(comp_names, fontsize=9)
    ax.set_title("Dual-Stream System Inference Efficiency & Latency Heatmap", fontsize=11, fontweight="bold")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            col = "white" if mat_norm[r, c] > 0.6 else "black"
            ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", color=col, fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "fig_efficiency_heatmap.png", dpi=350, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def run_full_evaluation() -> dict:
    df = pd.read_csv(MANIFEST_PATH)
    plot_dataset_pie_charts(df)

    gold_df = df[df["is_gold"] == 1].reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Stage 1 eval on Gold-300
    m1 = EmbryoStaticClassifier("efficientnet_b3", pretrained=False).to(device)
    m1.load_state_dict(torch.load(CKPT_DIR / "stage1_efficientnet_b3.pt", map_location=device, weights_only=True))
    m1.eval()
    l1 = DataLoader(FigshareBlastocystDataset(gold_df, augment=False), batch_size=32, shuffle=False, num_workers=0)
    imp_t1, imp_p1 = [], []
    exp_t1, exp_p1, icm_t1, icm_p1, te_t1, te_p1 = [], [], [], [], [], []
    for b in l1:
        out = m1(b["image"].to(device))
        exp_t1.append(b["exp"].numpy()); exp_p1.append(out["exp"].argmax(-1).cpu().numpy())
        icm_t1.append(b["icm"].numpy()); icm_p1.append(out["icm"].argmax(-1).cpu().numpy())
        te_t1.append(b["te"].numpy()); te_p1.append(out["te"].argmax(-1).cpu().numpy())
        imp_t1.append(b["imp"].numpy()); imp_p1.append(torch.sigmoid(out["imp"]).cpu().numpy())
    imp_t1 = np.concatenate(imp_t1); imp_p1 = np.concatenate(imp_p1)

    # Stage 2 eval on Gold-300
    mk_bank = extract_zenodo_morphokinetics()
    m2 = EmbryoHybridCNNLSTM("efficientnet_b3", pretrained=False, hidden_dim=256).to(device)
    m2.load_state_dict(torch.load(CKPT_DIR / "stream_a_hybrid.pt", map_location=device, weights_only=True))
    m2.eval()
    l2 = DataLoader(TemporalEmbryoDataset(gold_df, mk_bank, seq_len=16, augment=False), batch_size=8, shuffle=False, num_workers=0)
    exp_t2, exp_p2, icm_t2, icm_p2, te_t2, te_p2, imp_t2, imp_p2 = [], [], [], [], [], [], [], []
    for b in l2:
        out = m2(b["frames"].to(device))
        exp_t2.append(b["exp"].numpy()); exp_p2.append(out["exp"].argmax(-1).cpu().numpy())
        icm_t2.append(b["icm"].numpy()); icm_p2.append(out["icm"].argmax(-1).cpu().numpy())
        te_t2.append(b["te"].numpy()); te_p2.append(out["te"].argmax(-1).cpu().numpy())
        imp_t2.append(b["imp"].numpy()); imp_p2.append(torch.sigmoid(out["imp"]).cpu().numpy())

    exp_t2 = np.concatenate(exp_t2); exp_p2 = np.concatenate(exp_p2)
    icm_t2 = np.concatenate(icm_t2); icm_p2 = np.concatenate(icm_p2)
    te_t2 = np.concatenate(te_t2); te_p2 = np.concatenate(te_p2)
    imp_t2 = np.concatenate(imp_t2); imp_p2 = np.concatenate(imp_p2)

    plot_confusion_heatmaps(exp_t2, exp_p2, icm_t2, icm_p2, te_t2, te_p2)

    s1_eval = json.loads((ART_DIR / "stage1_eval.json").read_text())["consortium_gold_300"]
    s2_eval = json.loads((ART_DIR / "stage2_eval.json").read_text())["consortium_gold_300"]
    plot_roc_and_metrics(imp_t1, imp_p1, imp_t2, imp_p2, s1_eval, s2_eval)

    # Benchmark latencies across components
    def bench(fn, n=30):
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return {
            "p50_ms": round(float(np.percentile(times, 50)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "p99_ms": round(float(np.percentile(times, 99)), 2),
            "throughput": round(1000.0 / float(np.mean(times)), 2),
        }

    sb_sess = ort.InferenceSession(str(ART_DIR / "stream_b_autoencoder.onnx"), providers=["CPUExecutionProvider"])
    s1_sess = ort.InferenceSession(str(ART_DIR / "stage1_efficientnet_b3.onnx"), providers=["CPUExecutionProvider"])
    s2_sess = ort.InferenceSession(str(ART_DIR / "stream_a_hybrid.onnx"), providers=["CPUExecutionProvider"])
    x_sb = np.random.randn(1, 30, 5).astype(np.float32)
    x_s1 = np.random.randn(1, 3, 224, 224).astype(np.float32)
    x_s2 = np.random.randn(1, 16, 3, 224, 224).astype(np.float32)

    latencies = {
        "Stream B (LSTM AE ONNX)": bench(lambda: sb_sess.run(None, {"telemetry_window": x_sb}), n=100),
        "Stream A S1 (EffNet-B3 ONNX)": bench(lambda: s1_sess.run(None, {"image": x_s1}), n=30),
        "Stream A S2 (16-Frame ONNX)": bench(lambda: s2_sess.run(None, {"frames": x_s2}), n=10),
    }

    # Detailed precision/recall/F1 per head for Stage 2
    p_exp, r_exp, f_exp, _ = precision_recall_fscore_support(exp_t2[exp_t2 >= 0], exp_p2[exp_t2 >= 0], average="macro", zero_division=0)
    p_icm, r_icm, f_icm, _ = precision_recall_fscore_support(icm_t2[icm_t2 >= 0], icm_p2[icm_t2 >= 0], average="macro", zero_division=0)
    p_te, r_te, f_te, _ = precision_recall_fscore_support(te_t2[te_t2 >= 0], te_p2[te_t2 >= 0], average="macro", zero_division=0)

    plot_stream_b_and_efficiency(latencies)

    full_report = {
        "latencies": latencies,
        "stage2_gold300_prf": {
            "exp": {"precision": round(float(p_exp), 4), "recall": round(float(r_exp), 4), "f1": round(float(f_exp), 4)},
            "icm": {"precision": round(float(p_icm), 4), "recall": round(float(r_icm), 4), "f1": round(float(f_icm), 4)},
            "te": {"precision": round(float(p_te), 4), "recall": round(float(r_te), 4), "f1": round(float(f_te), 4)},
        },
        "charts": [p.name for p in sorted(CHART_DIR.glob("*.png"))],
    }
    (ART_DIR / "full_evaluation_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(json.dumps(full_report, indent=2))
    return full_report


if __name__ == "__main__":
    run_full_evaluation()
