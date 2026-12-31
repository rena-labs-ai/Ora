"""Validate a prepared LeRobot v3 renav2 dataset before spending GPU time on codec or VLM training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REQUIRED_CAMERAS = (
    "observation.images.image_0",
    "observation.images.image_1",
    "observation.images.image_2",
)
ACTION_DIM = 7


def validate_metadata_and_parquets(data_root: Path) -> dict:
    """Verify info.json, stats.json, and every parquet file's schema, shapes, and finiteness."""
    info = json.loads((data_root / "meta/info.json").read_text())
    features = info["features"]
    for cam in REQUIRED_CAMERAS:
        if cam not in features:
            raise ValueError(f"Missing camera feature {cam!r} in {data_root}/meta/info.json")
    codecs = {(features[cam].get("info") or {}).get("video.codec") for cam in REQUIRED_CAMERAS}
    if len(codecs) != 1:
        raise ValueError(f"Mismatched camera video codecs in info.json: {codecs}")

    stats = json.loads((data_root / "meta/stats.json").read_text())
    for key in ("observation.state", "action"):
        for q in ("q01", "q99"):
            vals = np.asarray(stats[key][q], dtype=np.float64)
            if vals.shape != (ACTION_DIM,) or not np.isfinite(vals).all():
                raise ValueError(f"Invalid {key}.{q} stats: {vals}")

    parquets = sorted(data_root.glob("data/**/*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files under {data_root}/data")

    first_schema = None
    total_rows = 0
    for path in parquets:
        table = pq.read_table(path)
        if first_schema is None:
            first_schema = table.schema
        elif table.schema != first_schema:
            raise ValueError(f"Parquet schema drift in {path}: {table.schema} != {first_schema}")

        for col in ("observation.state", "action"):
            arr = np.stack(table[col].to_numpy()).astype(np.float32, copy=False)
            if arr.ndim != 2 or arr.shape[1] != ACTION_DIM or not np.isfinite(arr).all():
                raise ValueError(f"Invalid {col} values in {path}: shape={arr.shape}")
        total_rows += len(table)

    return {
        "total_episodes": int(info["total_episodes"]),
        "total_frames": int(info["total_frames"]),
        "parquet_files": len(parquets),
        "parquet_rows": total_rows,
        "video_codec": next(iter(codecs)),
        "fps": int(info["fps"]),
    }


def validate_video_decode(data_root: Path, repo_id: str, sample_count: int = 8) -> dict:
    """Decode sample frames spanning the merged dataset through LeRobotDataset + PyAV."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=data_root, video_backend="pyav")
    n = len(dataset)
    if n == 0:
        raise ValueError(f"Empty LeRobotDataset at {data_root}")

    indices = sorted({int(i) for i in np.linspace(0, n - 1, min(sample_count, n))})
    shapes: dict[str, list[int]] = {}
    for idx in indices:
        row = dataset[idx]
        state = row["observation.state"]
        action = row["action"]
        if tuple(state.shape) != (ACTION_DIM,) or not torch.isfinite(state).all():
            raise ValueError(f"Bad observation.state at frame {idx}: shape={tuple(state.shape)}")
        if tuple(action.shape) != (ACTION_DIM,) or not torch.isfinite(action).all():
            raise ValueError(f"Bad action at frame {idx}: shape={tuple(action.shape)}")
        if not isinstance(row["task"], str) or not row["task"].strip():
            raise ValueError(f"Empty task string at frame {idx}: {row['task']!r}")
        for cam in REQUIRED_CAMERAS:
            img = row[cam]
            if img.ndim != 3 or img.shape[0] != 3 or not torch.isfinite(img).all():
                raise ValueError(f"Bad {cam} tensor at frame {idx}: shape={tuple(img.shape)}")
            shapes[cam] = list(img.shape)

    return {"decoded_frames": len(indices), "sample_indices": indices, "camera_shapes": shapes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--repo-id", default="renav2/ora_mix")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = validate_metadata_and_parquets(args.data)
    report.update(validate_video_decode(args.data, args.repo_id, sample_count=args.samples))
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
