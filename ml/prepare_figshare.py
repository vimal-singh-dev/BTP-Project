"""Prepare Figshare Kromp et al. (2023) Blastocyst Dataset with zero-leakage 5-fold splits.

- Merges Gardner_train_silver.csv, Gardner_test_gold_onlyGardnerScores.csv, and Clincial_annotations.csv.
- Maps ND / 3 / NaN Gardner ICM & TE labels to -1 (ignore_index).
- Assigns patient-grouped StratifiedGroupKFold (5 folds, grouped strictly by patient_id).
- Pre-caches ROI-cropped + CLAHE-normalized 224x224 PNGs to data/figshare/processed_224/.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ml.preprocessing import preprocess_embryo_frame

ROOT = Path(__file__).resolve().parents[1]
FIGSHARE_DIR = ROOT / "data" / "figshare"
IMG_DIR = FIGSHARE_DIR / "Images"
OUT_IMG_DIR = FIGSHARE_DIR / "processed_224"
MANIFEST_PATH = FIGSHARE_DIR / "manifest_5fold.csv"


def _parse_int_or_neg1(val, valid_set: set[int]) -> int:
    if pd.isna(val):
        return -1
    s = str(val).strip()
    if s in ("", "ND", "nan", "NaN"):
        return -1
    try:
        iv = int(float(s))
        return iv if iv in valid_set else -1
    except ValueError:
        return -1


def build_manifest_and_cache(force_reprocess: bool = False) -> pd.DataFrame:
    df_train = pd.read_csv(FIGSHARE_DIR / "Gardner_train_silver.csv", sep=None, engine="python")
    df_gold = pd.read_csv(FIGSHARE_DIR / "Gardner_test_gold_onlyGardnerScores.csv", sep=None, engine="python")
    df_clin = pd.read_csv(FIGSHARE_DIR / "Clincial_annotations.csv", sep=None, engine="python", encoding="latin1")

    # Normalize column BOM if present
    df_gold.columns = [c.lstrip("\ufeff") for c in df_gold.columns]

    clin_map = {}
    for _, row in df_clin.iterrows():
        img = str(row["Image"]).strip()
        clin_map[img] = {
            "imp": _parse_int_or_neg1(row.get("HA"), {0, 1}),
            "lb": _parse_int_or_neg1(row.get("LB"), {0, 1}),
            "age": float(row["Age"]) if pd.notna(row.get("Age")) else -1.0,
        }

    records = []
    for _, row in df_train.iterrows():
        img = str(row["Image"]).strip()
        c = clin_map.get(img, {"imp": -1, "lb": -1, "age": -1.0})
        records.append({
            "image": img,
            "patient_id": int(img.split("_")[0]),
            "exp": _parse_int_or_neg1(row["EXP_silver"], {0, 1, 2, 3, 4}),
            "icm": _parse_int_or_neg1(row["ICM_silver"], {0, 1, 2}),
            "te": _parse_int_or_neg1(row["TE_silver"], {0, 1, 2}),
            "imp": c["imp"],
            "lb": c["lb"],
            "age": c["age"],
            "is_gold": 0,
        })

    for _, row in df_gold.iterrows():
        img = str(row["Image"]).strip()
        c = clin_map.get(img, {"imp": -1, "lb": -1, "age": -1.0})
        records.append({
            "image": img,
            "patient_id": int(img.split("_")[0]),
            "exp": _parse_int_or_neg1(row["EXP_gold"], {0, 1, 2, 3, 4}),
            "icm": _parse_int_or_neg1(row["ICM_gold"], {0, 1, 2}),
            "te": _parse_int_or_neg1(row["TE_gold"], {0, 1, 2}),
            "imp": c["imp"],
            "lb": c["lb"],
            "age": c["age"],
            "is_gold": 1,
        })

    df = pd.DataFrame(records)
    # Keep only rows whose image file exists
    df = df[df["image"].apply(lambda x: (IMG_DIR / x).exists())].reset_index(drop=True)

    # Patient-level StratifiedGroupKFold (zero patient leakage across folds)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    strat_target = df["exp"].clip(lower=0)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, strat_target, groups=df["patient_id"])):
        df.loc[val_idx, "fold"] = fold_idx

    # Verify zero patient overlap across folds
    for f in range(5):
        p_val = set(df.loc[df["fold"] == f, "patient_id"])
        p_tr = set(df.loc[df["fold"] != f, "patient_id"])
        assert len(p_val & p_tr) == 0, f"Patient leakage detected in fold {f}!"

    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    blur_scores = []
    for idx, img_name in enumerate(df["image"]):
        out_path = OUT_IMG_DIR / img_name
        if force_reprocess or not out_path.exists():
            bgr = cv2.imread(str(IMG_DIR / img_name), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read {IMG_DIR / img_name}")
            rgb_224, meta = preprocess_embryo_frame(bgr, size=224)
            cv2.imwrite(str(out_path), cv2.cvtColor(rgb_224, cv2.COLOR_RGB2BGR))
            blur_scores.append(meta["blur_score"])
        else:
            blur_scores.append(-1.0)
        if (idx + 1) % 500 == 0:
            print(f"[Figshare Prep] Preprocessed {idx + 1}/{len(df)} images...")

    df["blur_score"] = blur_scores
    df.to_csv(MANIFEST_PATH, index=False)
    print(f"[Figshare Prep] Saved manifest ({len(df)} rows, {df['patient_id'].nunique()} patients) to {MANIFEST_PATH}")
    return df


if __name__ == "__main__":
    build_manifest_and_cache()
