# -*- coding: utf-8 -*-
"""Treinamento leve do YOLO na CPU (e SAM opcional/leve) para dataset pequeno de pluma."""

import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Treino YOLO leve na CPU")
    parser.add_argument("--data", type=Path, default=Path("data/processed/yolo_dataset/data.yaml"))
    parser.add_argument("--weights", type=str, default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--run-sam", action="store_true", help="Roda SAM nas deteccoes (pesado em CPU)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cpu_pluma_v1"))
    args = parser.parse_args()

    device = "cpu"
    torch.set_num_threads(max(1, min(4, (torch.get_num_threads() or 2))))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    train_res = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        seed=42,
        deterministic=True,
        device=device,
        project=str(args.out_dir / "yolo"),
        name="plume_cpu",
    )

    best_path = Path(train_res.save_dir) / "weights" / "best.pt"
    detector = YOLO(str(best_path))

    sam_model = None
    masks_dir = args.out_dir / "sam_masks"
    if args.run_sam:
        from ultralytics import SAM
        sam_model = SAM("sam2.1_b.pt")
        masks_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = args.data.parent
    rows = []
    for split in ["train", "val", "test"]:
        img_dir = dataset_root / "images" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.png")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            det = detector.predict(
                source=str(img_path),
                conf=args.conf,
                imgsz=args.imgsz,
                device=device,
                verbose=False,
            )[0]
            boxes = det.boxes.xyxy.cpu().numpy() if det.boxes is not None else np.empty((0, 4))
            confs = det.boxes.conf.cpu().numpy() if det.boxes is not None else np.empty((0,))

            if len(boxes) == 0:
                rows.append({
                    "split": split,
                    "frame_id": img_path.stem,
                    "detected": False,
                    "conf": 0.0,
                    "x1": np.nan,
                    "y1": np.nan,
                    "x2": np.nan,
                    "y2": np.nan,
                    "area_px": 0,
                })
                continue

            for idx, (box, conf) in enumerate(zip(boxes, confs)):
                x1, y1, x2, y2 = [float(v) for v in box]
                area_px = 0
                mask_file = ""
                if sam_model is not None:
                    sres = sam_model.predict(
                        source=str(img_path),
                        bboxes=[[x1, y1, x2, y2]],
                        device=device,
                        verbose=False,
                    )[0]
                    if sres.masks is not None and len(sres.masks.data) > 0:
                        mask = sres.masks.data[0].cpu().numpy().astype(np.uint8)
                        if mask.shape[:2] != img.shape[:2]:
                            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                        area_px = int(np.count_nonzero(mask > 0))
                        mpath = masks_dir / f"{img_path.stem}_d{idx}.png"
                        cv2.imwrite(str(mpath), mask * 255)
                        mask_file = str(mpath)

                rows.append({
                    "split": split,
                    "frame_id": img_path.stem,
                    "detected": True,
                    "conf": round(float(conf), 4),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "area_px": area_px,
                    "mask_path": mask_file,
                })

    out_csv = args.out_dir / "yolo_cpu_detections.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Concluido. Pesos: {best_path} | CSV: {out_csv}")


if __name__ == "__main__":
    main()
