"""Stream A: EfficientNet-B3 Static Classifier, Hybrid CNN-Bi-LSTM + Attention, Focal Loss, and Grad-CAM.

Implements Sections 4.2-4.6 and Appendix A (Listing 1) of the research monograph.
"""

from __future__ import annotations

import base64
import io
from typing import Literal

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class FocalLoss(nn.Module):
    """Class-balanced Focal Loss: L_Focal(p_t) = -omega_c * (1 - p_t)^gamma * log(p_t)."""

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: torch.Tensor | None = None,
        ignore_index: int = -1,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0

        logits_v = logits[valid]
        targets_v = targets[valid]
        log_probs = F.log_softmax(logits_v, dim=-1)
        probs = log_probs.exp()
        pt = probs.gather(1, targets_v.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets_v.unsqueeze(1)).squeeze(1)

        focal_factor = (1.0 - pt).clamp(min=0.0) ** self.gamma
        loss = -focal_factor * log_pt

        if self.class_weights is not None:
            w = self.class_weights[targets_v]
            loss = loss * w

        return loss.mean()


def compute_inverse_sqrt_weights(counts: np.ndarray) -> torch.Tensor:
    """Compute omega_c proportional to N_c^(-0.5), normalized to mean=1."""
    counts = np.maximum(counts.astype(np.float32), 1.0)
    w = counts ** -0.5
    w = w / w.mean()
    return torch.from_numpy(w)


class EmbryoStaticClassifier(nn.Module):
    """Stage-1 Static 2D CNN (EfficientNet-B3) for Day-5 Gardner Grading & Outcome."""

    def __init__(self, backbone: str = "efficientnet_b3", pretrained: bool = True, drop: float = 0.2) -> None:
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        feat_dim = self.encoder.num_features
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.head_exp = nn.Linear(512, 6)
        self.head_icm = nn.Linear(512, 3)
        self.head_te = nn.Linear(512, 3)
        self.head_imp = nn.Linear(512, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, C, H, W)
        u = self.encoder(x)
        z = self.proj(u)
        return {
            "exp": self.head_exp(z),
            "icm": self.head_icm(z),
            "te": self.head_te(z),
            "imp": self.head_imp(z).squeeze(-1),
            "embed": z,
        }


class EmbryoHybridCNNLSTM(nn.Module):
    """Stream A: Hybrid CNN-Bi-LSTM with Additive Temporal Attention (Appendix A, Listing 1)."""

    def __init__(
        self,
        backbone: str = "efficientnet_b3",
        pretrained: bool = True,
        hidden_dim: int = 256,
        drop: float = 0.2,
        bidirectional: bool = True,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        feat_dim = self.encoder.num_features
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.bilstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=drop,
        )
        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.attn = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        # Multi-task clinical heads
        self.head_exp = nn.Linear(lstm_out_dim, 6)  # Expansion 1..6
        self.head_icm = nn.Linear(lstm_out_dim, 3)  # ICM A/B/C
        self.head_te = nn.Linear(lstm_out_dim, 3)   # TE A/B/C
        self.head_imp = nn.Linear(lstm_out_dim, 1)  # Implantation logit
        self.head_mk = nn.Linear(lstm_out_dim, 5)   # t2, t4, t8, tM, tB

    def load_stage1_weights(self, static_state_dict: dict[str, torch.Tensor]) -> None:
        """Initialize spatial encoder and projection from Stage-1 static CNN."""
        enc_dict = {k.replace("encoder.", ""): v for k, v in static_state_dict.items() if k.startswith("encoder.")}
        proj_dict = {k.replace("proj.", ""): v for k, v in static_state_dict.items() if k.startswith("proj.")}
        self.encoder.load_state_dict(enc_dict, strict=False)
        self.proj.load_state_dict(proj_dict, strict=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        feats = self.proj(self.encoder(x.view(B * T, C, H, W))).view(B, T, -1)
        h, _ = self.bilstm(feats)  # (B, T, lstm_out_dim)
        if self.use_attention:
            weights = torch.softmax(self.attn(h), dim=1)  # (B, T, 1)
            z = torch.sum(weights * h, dim=1)
        else:
            weights = torch.full((B, T, 1), 1.0 / max(T, 1), device=h.device, dtype=h.dtype)
            z = h.mean(dim=1)
        return {
            "exp": self.head_exp(z),
            "icm": self.head_icm(z),
            "te": self.head_te(z),
            "imp": self.head_imp(z).squeeze(-1),
            "mk": F.softplus(self.head_mk(z)),
            "attn_weights": weights.squeeze(-1),
        }


def _find_target_conv_layer(encoder: nn.Module) -> nn.Module:
    """Locate the final convolutional feature layer (e.g., conv_head in EfficientNet)."""
    if hasattr(encoder, "conv_head"):
        return encoder.conv_head
    last_conv = None
    for module in encoder.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found in encoder for Grad-CAM.")
    return last_conv


def generate_gradcam_heatmap(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_head: Literal["exp", "icm", "te", "imp"] = "icm",
    class_idx: int | None = None,
) -> np.ndarray:
    """Compute Grad-CAM (Eq. 13) on the final convolutional block of model.encoder.

    Args:
        model: EmbryoStaticClassifier or EmbryoHybridCNNLSTM.
        input_tensor: (1, 3, 224, 224) for static or (1, T, 3, 224, 224) for temporal.
        target_head: Which clinical head logit to explain.
        class_idx: Target class index (defaults to argmax).

    Returns:
        cam_224: (224, 224) float32 heatmap normalized to [0, 1].
    """
    model.eval()
    target_layer = _find_target_conv_layer(model.encoder)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_mod, _inp, out):
        activations.append(out)

    def bwd_hook(_mod, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        inp = input_tensor.clone().detach().requires_grad_(True)
        out = model(inp)
        logits = out[target_head]
        if target_head == "imp":
            score = logits.squeeze()
        else:
            idx = int(logits.argmax(dim=-1).item()) if class_idx is None else class_idx
            score = logits[0, idx]
        score.backward()

        act = activations[0]  # (B*T, K, U, V) or (1, K, U, V)
        grad = gradients[0]
        # Take the last frame if temporal
        act_last = act[-1].detach()
        grad_last = grad[-1].detach()

        weights = grad_last.mean(dim=(1, 2), keepdim=True)  # gamma_k^c
        cam = torch.relu((weights * act_last).sum(dim=0))
        cam_np = cam.cpu().numpy()
        if cam_np.max() > 1e-8:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        cam_224 = cv2.resize(cam_np, (224, 224), interpolation=cv2.INTER_LINEAR)
        return cam_224.astype(np.float32)
    finally:
        h_fwd.remove()
        h_bwd.remove()


def overlay_gradcam_base64(rgb_224: np.ndarray, cam_224: np.ndarray, alpha: float = 0.45) -> str:
    """Blend 224x224 Grad-CAM heatmap onto RGB image and encode as base64 PNG data URI."""
    heat_u8 = np.uint8(np.clip(cam_224, 0.0, 1.0) * 255)
    heatmap_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = np.uint8(np.clip((1.0 - alpha) * rgb_224 + alpha * heatmap_rgb, 0, 255))
    buf = io.BytesIO()
    Image.fromarray(blended).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"
