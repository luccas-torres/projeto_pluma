from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml


def upscale_image(img: np.ndarray, scale: int, method: str, model_weights: str = "") -> tuple[np.ndarray, str]:
    if method == "esrgan" and model_weights and Path(model_weights).exists():
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(model_weights)
        sr.setModel("espcn" if "espcn" in model_weights.lower() else "edsr", scale)
        return sr.upsample(img), f"dnn_superres_x{scale}"

    h, w = img.shape[:2]
    upscaled = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    return upscaled, f"bicubic_x{scale}"


def edge_energy_ratio(original: np.ndarray, upscaled: np.ndarray) -> float:
    down = cv2.resize(upscaled, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_AREA)
    orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    down_gray = cv2.cvtColor(down, cv2.COLOR_BGR2GRAY)
    orig_lap = float(np.var(cv2.Laplacian(orig_gray, cv2.CV_64F)))
    down_lap = float(np.var(cv2.Laplacian(down_gray, cv2.CV_64F)))
    if orig_lap <= 1e-9:
        return 0.0
    return down_lap / orig_lap


def generate_sr_pairs(config_path: str, split_filter: str = "test") -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed_dir = Path(cfg["data"]["processed_dir"])
    df = pd.read_csv(processed_dir / "frames_index.csv")
    subset = df[df["split"] == split_filter].copy() if split_filter else df.copy()

    sr_cfg = cfg["super_resolution"]
    scale = int(sr_cfg["scale"])
    method = str(sr_cfg["method"])
    weights = str(sr_cfg.get("model_weights", ""))

    sr_dir = processed_dir / f"sr_x{scale}"
    sr_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for _, row in subset.iterrows():
        orig_path = Path(row["processed_path"])
        img = cv2.imread(str(orig_path))
        if img is None:
            continue
        sr_img, used_method = upscale_image(img, scale=scale, method=method, model_weights=weights)
        sr_path = sr_dir / f"{row['frame_id']}_srx{scale}.png"
        cv2.imwrite(str(sr_path), sr_img)
        rows.append(
            {
                "frame_id": row["frame_id"],
                "split": row["split"],
                "original_path": str(orig_path),
                "sr_path": str(sr_path),
                "scale": scale,
                "sr_method": used_method,
                "orig_width": img.shape[1],
                "orig_height": img.shape[0],
                "sr_width": sr_img.shape[1],
                "sr_height": sr_img.shape[0],
                "laplacian_var_ratio": round(edge_energy_ratio(img, sr_img), 4),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(processed_dir / "sr_pairs_manifest.csv", index=False)
    return out_df


if __name__ == "__main__":
    generate_sr_pairs("config/experiment.yaml", split_filter="test")
