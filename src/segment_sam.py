from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import SAM


def extract_mask_attributes(mask: np.ndarray) -> dict[str, Any] | None:
    binary = (mask > 0).astype(np.uint8)
    area_px = int(binary.sum())
    if area_px == 0:
        return None

    h, w = binary.shape[:2]
    ys, xs = np.nonzero(binary)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())

    width_px = float(x_max - x_min + 1)
    height_px = float(y_max - y_min + 1)
    aspect_ratio = width_px / height_px if height_px > 0 else 0.0

    centroid_u = float(xs.mean())
    centroid_v = float(ys.mean())

    coords = np.column_stack((xs - centroid_u, ys - centroid_v)).astype(np.float64)
    if coords.shape[0] >= 2:
        cov = np.cov(coords, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        orientation_deg = float(np.degrees(np.arctan2(principal[1], principal[0])))
    else:
        orientation_deg = 0.0

    return {
        "area_px": area_px,
        "width_px": round(width_px, 2),
        "height_px": round(height_px, 2),
        "aspect_ratio": round(aspect_ratio, 4),
        "centroid_u": round(centroid_u, 2),
        "centroid_v": round(centroid_v, 2),
        "orientation_deg": round(orientation_deg, 2),
        "image_area_ratio": round(area_px / float(h * w), 6),
        "bbox_x1": x_min,
        "bbox_y1": y_min,
        "bbox_x2": x_max,
        "bbox_y2": y_max,
    }


def save_review_overlay(img: np.ndarray, mask: np.ndarray, attrs: dict[str, Any], out_path: Path) -> None:
    overlay = img.copy()
    color_mask = np.zeros_like(img)
    color_mask[:, :, 1] = 255
    binary = mask > 0
    overlay[binary] = cv2.addWeighted(img[binary], 0.6, color_mask[binary], 0.4, 0)

    cu, cv_y = int(round(attrs["centroid_u"])), int(round(attrs["centroid_v"]))
    cv2.circle(overlay, (cu, cv_y), 5, (0, 0, 255), -1)

    rad = np.radians(attrs["orientation_deg"])
    length = max(20.0, 0.35 * max(attrs["width_px"], attrs["height_px"]))
    dx, dy = int(round(np.cos(rad) * length)), int(round(np.sin(rad) * length))
    cv2.arrowedLine(overlay, (cu, cv_y), (cu + dx, cv_y + dy), (255, 0, 0), 2)
    cv2.imwrite(str(out_path), overlay)


def segment_detections(
    config_path: str,
    detections_csv: str,
    out_csv: str,
    masks_dir: str,
    review_dir: str,
) -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sam_model = SAM(cfg["sam"]["model_variant"])
    min_area = int(cfg["sam"]["min_mask_area_px"])

    det_df = pd.read_csv(detections_csv)
    masks_path = Path(masks_dir)
    review_path = Path(review_dir)
    masks_path.mkdir(parents=True, exist_ok=True)
    review_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for _, row in det_df.iterrows():
        base_record = {
            "frame_id": row["frame_id"],
            "sequence_id": row["sequence_id"],
            "timestamp_utc": row["timestamp_utc"],
            "det_index": int(row["det_index"]),
            "detected": bool(row["detected"]),
            "conf": float(row["conf"]),
            "mask_validated": False,
        }

        if not bool(row["detected"]):
            rows.append(base_record)
            continue

        img_path = str(row["image_path"])
        img = cv2.imread(img_path)
        if img is None:
            rows.append(base_record)
            continue

        bbox = [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
        sam_res = sam_model.predict(source=img_path, bboxes=[bbox], verbose=False)[0]

        if sam_res.masks is None or len(sam_res.masks.data) == 0:
            rows.append(base_record)
            continue

        mask_np = sam_res.masks.data[0].cpu().numpy().astype(np.uint8)
        if mask_np.shape[:2] != img.shape[:2]:
            mask_np = cv2.resize(mask_np, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        attrs = extract_mask_attributes(mask_np)
        if attrs is None or attrs["area_px"] < min_area:
            rows.append(base_record)
            continue

        mask_file = masks_path / f"{row['frame_id']}_d{int(row['det_index'])}.png"
        cv2.imwrite(str(mask_file), mask_np * 255)
        save_review_overlay(img, mask_np, attrs, review_path / f"{row['frame_id']}_d{int(row['det_index'])}_review.png")

        record = {**base_record, **attrs, "mask_path": str(mask_file)}
        rows.append(record)

    out_df = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df
