import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import yaml


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_utc_timestamp(ts: str) -> datetime:
    cleaned = ts.replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    return dt.astimezone(timezone.utc)


def extract_and_preprocess_video(
    seq_meta: dict[str, Any],
    out_frames_dir: Path,
    frame_interval_s: float,
    target_resolution: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    video_path = Path(seq_meta["video_path"])
    if not video_path.exists():
        raise FileNotFoundError(f"Video nao encontrado: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Falha ao abrir video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or float(seq_meta.get("fps", 30.0))
    step = max(1, int(round(fps * frame_interval_s)))
    start_utc = parse_utc_timestamp(seq_meta["start_time_utc"])
    video_hash = sha256_file(video_path)

    seq_id = seq_meta["sequence_id"]
    seq_dir = out_frames_dir / seq_id
    seq_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            orig_h, orig_w = frame.shape[:2]
            transforms = []
            processed = frame.copy()

            if target_resolution is not None:
                tw, th = target_resolution
                if (orig_w, orig_h) != (tw, th):
                    processed = cv2.resize(processed, (tw, th), interpolation=cv2.INTER_AREA)
                    transforms.append(f"resize:{orig_w}x{orig_h}->{tw}x{th}")

            elapsed_s = frame_idx / fps
            frame_utc = start_utc + timedelta(seconds=elapsed_s)
            filename = f"{seq_id}_f{saved_idx:05d}.png"
            out_path = seq_dir / filename
            cv2.imwrite(str(out_path), processed)

            records.append(
                {
                    "frame_id": f"{seq_id}_f{saved_idx:05d}",
                    "sequence_id": seq_id,
                    "location_id": seq_meta["location_id"],
                    "capture_date": seq_meta["capture_date"],
                    "frame_index": frame_idx,
                    "elapsed_s": round(elapsed_s, 4),
                    "timestamp_utc": frame_utc.isoformat(),
                    "timezone_original": seq_meta.get("timezone", "UTC"),
                    "latitude": seq_meta["latitude"],
                    "longitude": seq_meta["longitude"],
                    "location_uncertainty_m": seq_meta.get("location_uncertainty_m"),
                    "camera_azimuth_deg": seq_meta.get("camera_azimuth_deg"),
                    "camera_pitch_deg": seq_meta.get("camera_pitch_deg"),
                    "contains_plume": bool(seq_meta.get("contains_plume", True)),
                    "is_hard_negative": bool(seq_meta.get("is_hard_negative", False)),
                    "raw_video_path": str(video_path),
                    "raw_video_sha256": video_hash,
                    "processed_path": str(out_path),
                    "width": processed.shape[1],
                    "height": processed.shape[0],
                    "transforms": ";".join(transforms) if transforms else "none",
                }
            )
            saved_idx += 1
        frame_idx += 1

    cap.release()
    return records


def grouped_split(
    df: pd.DataFrame,
    group_cols: list[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
) -> pd.DataFrame:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("As proporcoes de divisao devem somar 1.0.")

    df = df.copy()
    group_key = df[group_cols].astype(str).agg("|".join, axis=1)
    unique_groups = sorted(group_key.unique().tolist())

    rng = random.Random(seed)
    rng.shuffle(unique_groups)

    n = len(unique_groups)
    n_train = max(1, int(round(n * train_ratio))) if n >= 3 else max(1, n - 1)
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_val = max(1, n - n_train - 1)

    train_groups = set(unique_groups[:n_train])
    val_groups = set(unique_groups[n_train : n_train + n_val])

    def assign_split(k: str) -> str:
        if k in train_groups:
            return "train"
        if k in val_groups:
            return "val"
        return "test"

    df["group_key"] = group_key
    df["split"] = df["group_key"].map(assign_split)
    return df


def run_preprocessing(config_path: str) -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    meta_path = Path(cfg["data"]["metadata_file"])
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    out_dir = Path(cfg["data"]["processed_dir"])
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    target_res = tuple(cfg["data"]["target_resolution"]) if cfg["data"].get("target_resolution") else None
    interval_s = float(cfg["data"]["frame_interval_s"])

    all_records: list[dict[str, Any]] = []
    for seq in meta["sequences"]:
        recs = extract_and_preprocess_video(seq, frames_dir, interval_s, target_res)
        all_records.extend(recs)

    df = pd.DataFrame(all_records)
    ratios = cfg["data"]["split_ratios"]
    df = grouped_split(
        df,
        group_cols=cfg["data"]["group_by_fields"],
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        seed=int(cfg["experiment"]["seed"]),
    )

    index_path = out_dir / "frames_index.csv"
    df.to_csv(index_path, index=False)
    return df


if __name__ == "__main__":
    run_preprocessing("config/experiment.yaml")
