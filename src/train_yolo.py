import json
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import yaml
from ultralytics import YOLO


def train_and_evaluate(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_id = cfg["experiment"]["id"]
    seed = int(cfg["experiment"]["seed"])
    out_dir = Path(cfg["experiment"]["output_dir"]) / "yolo"
    out_dir.mkdir(parents=True, exist_ok=True)

    ycfg = cfg["yolo"]
    aug = ycfg["augmentations"]

    model = YOLO(ycfg["model_variant"])
    train_results = model.train(
        data=ycfg["dataset_yaml"],
        epochs=int(ycfg["epochs"]),
        imgsz=int(ycfg["imgsz"]),
        batch=int(ycfg["batch"]),
        seed=seed,
        deterministic=True,
        project=str(out_dir),
        name=f"{exp_id}_train",
        hsv_h=float(aug["hsv_h"]),
        hsv_s=float(aug["hsv_s"]),
        hsv_v=float(aug["hsv_v"]),
        degrees=float(aug["degrees"]),
        translate=float(aug["translate"]),
        scale=float(aug["scale"]),
        fliplr=float(aug["fliplr"]),
        flipud=float(aug["flipud"]),
    )

    best_weights = Path(train_results.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_weights))
    test_metrics = best_model.val(
        data=ycfg["dataset_yaml"],
        split="test",
        imgsz=int(ycfg["imgsz"]),
        conf=float(ycfg["conf_threshold"]),
        iou=float(ycfg["iou_threshold"]),
        project=str(out_dir),
        name=f"{exp_id}_test_eval",
    )

    summary = {
        "experiment_id": exp_id,
        "model_variant": ycfg["model_variant"],
        "best_weights": str(best_weights),
        "seed": seed,
        "imgsz": int(ycfg["imgsz"]),
        "epochs": int(ycfg["epochs"]),
        "precision": float(test_metrics.box.mp),
        "recall": float(test_metrics.box.mr),
        "mAP50": float(test_metrics.box.map50),
        "mAP50_95": float(test_metrics.box.map),
    }

    with (out_dir / "yolo_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def run_inference_on_index(
    weights_path: str,
    frames_csv: str,
    out_csv: str,
    vis_dir: str | None = None,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    path_col: str = "processed_path",
) -> pd.DataFrame:
    model = YOLO(weights_path)
    df = pd.read_csv(frames_csv)
    rows: list[dict[str, Any]] = []

    vis_path = Path(vis_dir) if vis_dir else None
    if vis_path:
        vis_path.mkdir(parents=True, exist_ok=True)

    for _, row in df.iterrows():
        img_path = str(row[path_col])
        results = model.predict(source=img_path, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
        res = results[0]

        if vis_path:
            plotted = res.plot()
            cv2.imwrite(str(vis_path / f"{row['frame_id']}_det.png"), plotted)

        if res.boxes is None or len(res.boxes) == 0:
            rows.append(
                {
                    "frame_id": row["frame_id"],
                    "sequence_id": row.get("sequence_id", ""),
                    "timestamp_utc": row.get("timestamp_utc", ""),
                    "image_path": img_path,
                    "det_index": -1,
                    "detected": False,
                    "conf": 0.0,
                    "x1": None,
                    "y1": None,
                    "x2": None,
                    "y2": None,
                }
            )
            continue

        for i, box in enumerate(res.boxes):
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            rows.append(
                {
                    "frame_id": row["frame_id"],
                    "sequence_id": row.get("sequence_id", ""),
                    "timestamp_utc": row.get("timestamp_utc", ""),
                    "image_path": img_path,
                    "det_index": i,
                    "detected": True,
                    "conf": float(box.conf[0].item()),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                }
            )

    out_df = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


if __name__ == "__main__":
    train_and_evaluate("config/experiment.yaml")
