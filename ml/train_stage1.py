"""Stage 1: Static Morphological Pre-Training on Figshare Kromp et al. (2023).

Trains EfficientNet-B3 with class-balanced Focal Loss (gamma=2.0) + Implantation BCE
under strict patient-grouped cross-validation (Fold 0 validation, zero patient leakage).
Exports best checkpoint to ONNX and logs Macro-F1, QWK, AUC-ROC, and ECE.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ml.metrics import compute_auc_roc, compute_ece, compute_macro_f1, compute_qwk
from ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD
from ml.stream_a_model import (
    EmbryoStaticClassifier,
    FocalLoss,
    compute_inverse_sqrt_weights,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "figshare"
IMG_DIR = DATA_DIR / "processed_224"
MANIFEST_PATH = DATA_DIR / "manifest_5fold.csv"
CKPT_DIR = ROOT / "ml" / "checkpoints"
ART_DIR = ROOT / "ml" / "artifacts"


class FigshareBlastocystDataset(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool = False) -> None:
        self.df = df.reset_index(drop=True)
        self.augment = augment
        self.tf = (
            A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=180, border_mode=cv2.BORDER_REFLECT_101, p=0.7),
                A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.5),
                A.GaussianBlur(blur_limit=(3, 5), sigma_limit=(0.1, 0.8), p=0.3),
            ])
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        bgr = cv2.imread(str(IMG_DIR / row["image"]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.tf is not None:
            rgb = self.tf(image=rgb)["image"]
        arr = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)).astype(np.float32))
        return {
            "image": tensor,
            "exp": torch.tensor(int(row["exp"]), dtype=torch.long),
            "icm": torch.tensor(int(row["icm"]), dtype=torch.long),
            "te": torch.tensor(int(row["te"]), dtype=torch.long),
            "imp": torch.tensor(float(row["imp"]), dtype=torch.float32),
        }


def _class_counts(series: pd.Series, num_classes: int) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.float32)
    vc = series[series >= 0].value_counts()
    for c in range(num_classes):
        counts[c] = float(vc.get(c, 1))
    return counts


@torch.no_grad()
def evaluate_stage1(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    exp_t, exp_p = [], []
    icm_t, icm_p = [], []
    te_t, te_p = [], []
    imp_t, imp_prob = [], []

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out = model(imgs)
        exp_t.append(batch["exp"].numpy())
        exp_p.append(out["exp"].argmax(dim=-1).cpu().numpy())
        icm_t.append(batch["icm"].numpy())
        icm_p.append(out["icm"].argmax(dim=-1).cpu().numpy())
        te_t.append(batch["te"].numpy())
        te_p.append(out["te"].argmax(dim=-1).cpu().numpy())
        imp_t.append(batch["imp"].numpy())
        imp_prob.append(torch.sigmoid(out["imp"]).cpu().numpy())

    exp_t = np.concatenate(exp_t)
    exp_p = np.concatenate(exp_p)
    icm_t = np.concatenate(icm_t)
    icm_p = np.concatenate(icm_p)
    te_t = np.concatenate(te_t)
    te_p = np.concatenate(te_p)
    imp_t = np.concatenate(imp_t)
    imp_prob = np.concatenate(imp_prob)

    f1_exp = compute_macro_f1(exp_t, exp_p)
    f1_icm = compute_macro_f1(icm_t, icm_p)
    f1_te = compute_macro_f1(te_t, te_p)
    mean_f1 = (f1_exp + f1_icm + f1_te) / 3.0

    qwk_exp = compute_qwk(exp_t, exp_p)
    qwk_icm = compute_qwk(icm_t, icm_p)
    qwk_te = compute_qwk(te_t, te_p)

    auc_imp = compute_auc_roc(imp_t, imp_prob)
    ece_imp = compute_ece(imp_t, imp_prob, n_bins=10)

    return {
        "mean_macro_f1": round(mean_f1, 4),
        "exp_macro_f1": round(f1_exp, 4),
        "icm_macro_f1": round(f1_icm, 4),
        "te_macro_f1": round(f1_te, 4),
        "exp_qwk": round(qwk_exp, 4),
        "icm_qwk": round(qwk_icm, 4),
        "te_qwk": round(qwk_te, 4),
        "imp_auc_roc": round(auc_imp, 4),
        "imp_ece": round(ece_imp, 4),
    }


def train_stage1(
    val_fold: int = 0,
    epochs: int = 18,
    batch_size: int = 16,
    lr: float = 3e-4,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 1] Training EfficientNet-B3 on device: {device}")

    df = pd.read_csv(MANIFEST_PATH)
    train_df = df[df["fold"] != val_fold].reset_index(drop=True)
    val_df = df[df["fold"] == val_fold].reset_index(drop=True)
    gold_df = df[df["is_gold"] == 1].reset_index(drop=True)

    train_loader = DataLoader(
        FigshareBlastocystDataset(train_df, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        FigshareBlastocystDataset(val_df, augment=False),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    gold_loader = DataLoader(
        FigshareBlastocystDataset(gold_df, augment=False),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = EmbryoStaticClassifier(backbone="efficientnet_b3", pretrained=True, drop=0.2).to(device)

    # Class-balanced Focal Loss weights computed strictly inside training fold
    loss_exp_fn = FocalLoss(gamma=2.0, class_weights=compute_inverse_sqrt_weights(_class_counts(train_df["exp"], 6)).to(device))
    loss_icm_fn = FocalLoss(gamma=2.0, class_weights=compute_inverse_sqrt_weights(_class_counts(train_df["icm"], 3)).to(device))
    loss_te_fn = FocalLoss(gamma=2.0, class_weights=compute_inverse_sqrt_weights(_class_counts(train_df["te"], 3)).to(device))
    bce_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": lr * 0.2},
            {"params": model.proj.parameters(), "lr": lr},
            {"params": model.head_exp.parameters(), "lr": lr},
            {"params": model.head_icm.parameters(), "lr": lr},
            {"params": model.head_te.parameters(), "lr": lr},
            {"params": model.head_imp.parameters(), "lr": lr},
        ],
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = -1.0
    best_state = None
    best_val_metrics = {}

    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            y_exp = batch["exp"].to(device, non_blocking=True)
            y_icm = batch["icm"].to(device, non_blocking=True)
            y_te = batch["te"].to(device, non_blocking=True)
            y_imp = batch["imp"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(imgs)
                l_gardner = loss_exp_fn(out["exp"], y_exp) + loss_icm_fn(out["icm"], y_icm) + loss_te_fn(out["te"], y_te)
                imp_mask = y_imp >= 0
                l_imp = bce_fn(out["imp"][imp_mask], y_imp[imp_mask]) if imp_mask.sum() > 0 else imgs.sum() * 0.0
                loss = l_gardner + l_imp

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_losses.append(float(loss.item()))

        scheduler.step()
        val_metrics = evaluate_stage1(model, val_loader, device)
        score = val_metrics["mean_macro_f1"]
        print(
            f"[Stage 1] Epoch {epoch:02d}/{epochs} | loss={np.mean(tr_losses):.4f} "
            f"| val_MacroF1={score:.4f} (EXP={val_metrics['exp_macro_f1']:.3f}, ICM={val_metrics['icm_macro_f1']:.3f}, TE={val_metrics['te_macro_f1']:.3f}) "
            f"| imp_AUC={val_metrics['imp_auc_roc']:.3f}"
        )

        if score > best_score:
            best_score = score
            best_val_metrics = val_metrics
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "stage1_efficientnet_b3.pt"
    torch.save(best_state, ckpt_path)

    # Evaluate on 300 gold-standard consortium images as well
    gold_metrics = evaluate_stage1(model, gold_loader, device)

    # Export to ONNX on CPU
    model_cpu = EmbryoStaticClassifier(backbone="efficientnet_b3", pretrained=False, drop=0.2)
    model_cpu.load_state_dict(best_state)
    model_cpu.eval()
    onnx_path = ART_DIR / "stage1_efficientnet_b3.onnx"
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["exp", "icm", "te", "imp", "embed"],
        dynamic_axes={
            "image": {0: "batch"},
            "exp": {0: "batch"},
            "icm": {0: "batch"},
            "te": {0: "batch"},
            "imp": {0: "batch"},
            "embed": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Benchmark ONNX Runtime latency
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample_np = np.random.randn(1, 3, 224, 224).astype(np.float32)
    lat_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, {"image": sample_np})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    summary = {
        "val_fold": val_fold,
        "patient_grouped_val": best_val_metrics,
        "consortium_gold_300": gold_metrics,
        "onnx_p99_cpu_latency_ms": round(float(np.percentile(lat_ms, 99)), 2),
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)),
        "onnx_path": str(onnx_path.relative_to(ROOT)),
    }
    (ART_DIR / "stage1_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Stage 1] Evaluation summary:")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    train_stage1()
