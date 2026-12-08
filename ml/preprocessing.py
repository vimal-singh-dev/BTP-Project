"""Stream A: Deterministic Embryo ROI Preprocessing, CLAHE, and Quality Checks.

Implements Section 5.3 and Table 9 (FMEA) of the research monograph:
- Circular Embryo ROI Cropping (Gaussian 5x5 + Hough Circle / Otsu fallback + 12% margin)
- CLAHE Contrast Normalization (clipLimit=2.0, tileGridSize=(8, 8))
- Multi-focal depth stacking [F-15, F0, F+15] or 3-channel RGB standardization
- Resize to 224x224 and ImageNet z-score normalization
- Laplacian variance blur pre-filter for out-of-focus artifact detection
"""

from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def compute_laplacian_blur_score(gray: np.ndarray) -> float:
    """Return Laplacian variance; lower values indicate out-of-focus blur."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def detect_embryo_roi(gray: np.ndarray, margin_ratio: float = 0.12) -> tuple[int, int, int, int]:
    """Localize circular embryo/well ROI using Gaussian 5x5 + Hough Circle / Otsu fallback.

    Returns (x1, y1, x2, y2) square bounding box with `margin_ratio` padding.
    """
    h, w = gray.shape[:2]
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    min_dim = min(h, w)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min_dim // 2),
        param1=60,
        param2=30,
        minRadius=max(16, int(min_dim * 0.18)),
        maxRadius=int(min_dim * 0.48),
    )

    if circles is not None and len(circles[0]) > 0:
        # Pick circle closest to image center
        img_cx, img_cy = w / 2.0, h / 2.0
        best = min(
            circles[0],
            key=lambda c: (c[0] - img_cx) ** 2 + (c[1] - img_cy) ** 2,
        )
        cx, cy, r = float(best[0]), float(best[1]), float(best[2])
    else:
        # Otsu adaptive thresholding on gradient magnitude fallback
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        grad_u8 = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(grad_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ys, xs = np.where(mask > 0)
        if len(xs) > 50:
            x_min, x_max = float(xs.min()), float(xs.max())
            y_min, y_max = float(ys.min()), float(ys.max())
            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            r = max(x_max - x_min, y_max - y_min) / 2.0
            r = max(r, min_dim * 0.25)
        else:
            cx, cy, r = w / 2.0, h / 2.0, min_dim * 0.44

    half = r * (1.0 + margin_ratio)
    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(w, int(round(cx + half)))
    y2 = min(h, int(round(cy + half)))

    # Ensure non-degenerate square crop
    if x2 - x1 < 32 or y2 - y1 < 32:
        return 0, 0, w, h
    return x1, y1, x2, y2


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE contrast normalization on a uint8 grayscale image."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def preprocess_embryo_frame(
    image_bgr: np.ndarray,
    size: int = 224,
    focal_minus15: np.ndarray | None = None,
    focal_plus15: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Preprocess a single embryo frame (or 3-plane focal stack) to 224x224 RGB uint8 + metadata.

    Returns:
        rgb_224: (size, size, 3) uint8 array ready for normalization or augmentation.
        meta: dict with blur_score, is_blurry, roi_box.
    """
    if image_bgr.ndim == 2:
        gray0 = image_bgr
        rgb0 = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
    else:
        gray0 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        rgb0 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    blur_score = compute_laplacian_blur_score(gray0)
    x1, y1, x2, y2 = detect_embryo_roi(gray0, margin_ratio=0.12)

    if focal_minus15 is not None and focal_plus15 is not None:
        g_m = cv2.cvtColor(focal_minus15, cv2.COLOR_BGR2GRAY) if focal_minus15.ndim == 3 else focal_minus15
        g_p = cv2.cvtColor(focal_plus15, cv2.COLOR_BGR2GRAY) if focal_plus15.ndim == 3 else focal_plus15
        c0 = apply_clahe(g_m[y1:y2, x1:x2])
        c1 = apply_clahe(gray0[y1:y2, x1:x2])
        c2 = apply_clahe(g_p[y1:y2, x1:x2])
        stacked = np.stack([c0, c1, c2], axis=-1)
    else:
        crop = rgb0[y1:y2, x1:x2]
        # Apply CLAHE on L channel in LAB space to preserve subtle color/channel cues
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_clahe = apply_clahe(l_ch)
        stacked = cv2.cvtColor(cv2.merge([l_clahe, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    resized = cv2.resize(stacked, (size, size), interpolation=cv2.INTER_AREA)
    meta = {
        "blur_score": round(blur_score, 2),
        "is_blurry": blur_score < 25.0,
        "roi_box": [x1, y1, x2, y2],
    }
    return resized, meta


def normalize_tensor_hwc(rgb_224: np.ndarray) -> np.ndarray:
    """Convert (H, W, 3) uint8 [0, 255] -> (3, H, W) float32 ImageNet-normalized."""
    arr = rgb_224.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)
