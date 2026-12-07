# -*- coding: utf-8 -*-
"""Analise temporal das deteccoes da pluma a partir do CSV do YOLO."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Analise temporal da pluma")
    parser.add_argument(
        "--detections",
        type=Path,
        default=Path("outputs/cpu_pluma_v1/yolo_cpu_detections.csv"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/metadata.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/cpu_pluma_v1/temporal"),
    )
    args = parser.parse_args()

    df = pd.read_csv(args.detections)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fps = 1.0
    if args.metadata.exists():
        meta = json.loads(args.metadata.read_text(encoding="utf-8"))
        fps = float(meta.get("fps", meta.get("sample_fps", 1.0)) or 1.0)

    df = df.copy()
    df["frame_idx"] = np.arange(len(df))
    df["t_sec"] = df["frame_idx"] / fps

    has_box = df["detected"].fillna(False) & df[["x1", "y1", "x2", "y2"]].notna().all(axis=1)
    df["bbox_area_px"] = np.where(
        has_box,
        (df["x2"] - df["x1"]).clip(lower=0) * (df["y2"] - df["y1"]).clip(lower=0),
        0.0,
    )
    df["cx"] = np.where(has_box, 0.5 * (df["x1"] + df["x2"]), np.nan)
    df["cy"] = np.where(has_box, 0.5 * (df["y1"] + df["y2"]), np.nan)

    area_col = "area_px" if "area_px" in df.columns and df["area_px"].fillna(0).gt(0).any() else "bbox_area_px"
    df["area_active_px"] = df[area_col].fillna(0.0)
    df["d_area_dt"] = df["area_active_px"].diff() / df["t_sec"].diff().replace(0, np.nan)
    df["dx_dt"] = df["cx"].diff() / df["t_sec"].diff().replace(0, np.nan)
    df["dy_dt"] = df["cy"].diff() / df["t_sec"].diff().replace(0, np.nan)

    series_path = args.out_dir / "plume_timeseries.csv"
    df.to_csv(series_path, index=False)

    detected_df = df[df["detected"].fillna(False)]
    summary = {
        "total_rows": int(len(df)),
        "detected_rows": int(len(detected_df)),
        "detection_rate": round(float(len(detected_df) / max(1, len(df))), 4),
        "area_metric_used": area_col,
        "mean_conf": round(float(detected_df["conf"].mean()), 4) if len(detected_df) else 0.0,
        "mean_area_px": round(float(detected_df["area_active_px"].mean()), 2) if len(detected_df) else 0.0,
        "max_area_px": round(float(detected_df["area_active_px"].max()), 2) if len(detected_df) else 0.0,
        "mean_cx": round(float(detected_df["cx"].mean()), 2) if detected_df["cx"].notna().any() else None,
        "mean_cy": round(float(detected_df["cy"].mean()), 2) if detected_df["cy"].notna().any() else None,
        "mean_d_area_dt": round(float(df["d_area_dt"].dropna().mean()), 2) if df["d_area_dt"].notna().any() else None,
    }
    summary_path = args.out_dir / "temporal_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
