import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.era5_integration import associate_era5_to_tracks
from src.gaussian_plume import simulate_and_plot_plume
from src.preprocess import run_preprocessing
from src.segment_sam import segment_detections
from src.super_resolution import generate_sr_pairs
from src.temporal_analysis import run_temporal_analysis
from src.train_yolo import run_inference_on_index, train_and_evaluate


def collect_environment_manifest(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        git_rev = "untracked"

    return {
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": git_rev,
        "config": cfg,
    }


def main(
    config_path: str = "config/experiment.yaml",
    skip_training: bool = False,
    weights_override: str | None = None,
    era5_nc_path: str | None = None,
) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_root = Path(cfg["experiment"]["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = collect_environment_manifest(config_path)
    with (out_root / "experiment_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    frames_df = run_preprocessing(config_path)
    processed_dir = Path(cfg["data"]["processed_dir"])
    frames_csv = str(processed_dir / "frames_index.csv")

    if cfg["super_resolution"]["enabled"]:
        sr_df = generate_sr_pairs(config_path, split_filter="test")
    else:
        sr_df = None

    if not skip_training:
        yolo_summary = train_and_evaluate(config_path)
        weights = yolo_summary["best_weights"]
    else:
        weights = weights_override or cfg["yolo"]["model_variant"]

    ycfg = cfg["yolo"]
    det_csv = str(out_root / "detections_orig.csv")
    run_inference_on_index(
        weights_path=weights,
        frames_csv=frames_csv,
        out_csv=det_csv,
        vis_dir=str(out_root / "vis_detections"),
        conf=float(ycfg["conf_threshold"]),
        iou=float(ycfg["iou_threshold"]),
        imgsz=int(ycfg["imgsz"]),
    )

    if sr_df is not None and not sr_df.empty:
        sr_manifest = str(processed_dir / "sr_pairs_manifest.csv")
        run_inference_on_index(
            weights_path=weights,
            frames_csv=sr_manifest,
            out_csv=str(out_root / "detections_sr_test.csv"),
            vis_dir=str(out_root / "vis_detections_sr"),
            conf=float(ycfg["conf_threshold"]),
            iou=float(ycfg["iou_threshold"]),
            imgsz=int(ycfg["imgsz"]),
            path_col="sr_path",
        )

    attrs_csv = str(out_root / "sam_attributes.csv")
    segment_detections(
        config_path=config_path,
        detections_csv=det_csv,
        out_csv=attrs_csv,
        masks_dir=str(out_root / "masks"),
        review_dir=str(out_root / "masks_review"),
    )

    tracks_df, _ = run_temporal_analysis(
        config_path=config_path,
        attributes_csv=attrs_csv,
        out_dir=str(out_root / "temporal"),
    )

    wind_ref = 3.0
    if era5_nc_path and Path(era5_nc_path).exists() and not tracks_df.empty:
        merged_era5 = associate_era5_to_tracks(
            tracks_csv=str(out_root / "temporal" / "plume_tracks.csv"),
            frames_index_csv=frames_csv,
            era5_nc=era5_nc_path,
            out_csv=str(out_root / "plume_tracks_era5.csv"),
            method="interp",
        )
        if not merged_era5.empty and merged_era5["era5_wind_speed_m_s"].notna().any():
            wind_ref = float(merged_era5["era5_wind_speed_m_s"].mean())

    simulate_and_plot_plume(
        config_path=config_path,
        wind_speed_m_s=wind_ref,
        out_dir=str(out_root / "gaussian_model"),
    )


if __name__ == "__main__":
    main()
