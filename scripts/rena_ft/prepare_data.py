"""Pull renav2 LeRobot v2.1 datasets from S3, clean non-training columns, and convert to v3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# Columns excluded from LeRobot v3 training: openpi-only fields (scalar task_stage and all-NaN
# bbox) plus the optional front stereo cameras that only newer datasets record.
DROP_COLUMNS = (
    "observation.task_stage",
    "annotation.bbox_normalized",
    "observation.images.image_3",
    "observation.images.image_4",
)
DROP_VIDEO_KEYS = ("observation.images.image_3", "observation.images.image_4")
CANONICAL_PARQUET_TYPES = {
    "observation.state": pa.list_(pa.float32()),
    "action": pa.list_(pa.float32()),
    "timestamp": pa.float32(),
    "frame_index": pa.int64(),
    "episode_index": pa.int64(),
    "index": pa.int64(),
    "task_index": pa.int64(),
}
READY_MARKER = ".ora_rena_ready"


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    stripped = uri.removeprefix("s3://")
    bucket, _, prefix = stripped.partition("/")
    if not bucket or not prefix:
        raise ValueError(f"Expected s3://<bucket>/<prefix>, got {uri!r}")
    return bucket, prefix.rstrip("/")


def _is_dropped_video_relpath(rel: str) -> bool:
    parts = Path(rel).parts
    return any(key in parts for key in DROP_VIDEO_KEYS)


def _pull_s3_boto3(uri: str, dest: Path) -> None:
    import boto3

    bucket, prefix = _parse_s3_uri(uri)
    client = boto3.client("s3")
    paginator = client.get_paginator("list_objects_v2")
    prefix_slash = f"{prefix}/"

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix_slash):
        for obj in page.get("Contents", ()):
            key = obj["Key"]
            rel = key.removeprefix(prefix_slash)
            if not rel or rel.endswith("/") or _is_dropped_video_relpath(rel):
                continue
            target = dest / rel
            if target.exists() and target.stat().st_size == obj["Size"]:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(target))


def pull_dataset(
    source: str, raw_root: Path, local_cache_dir: Path | None = None
) -> tuple[Path, bool]:
    """Return (local_path, owned_by_raw_root) for an S3 URI or local dataset directory."""
    if not source.startswith("s3://"):
        path = Path(source).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Local dataset directory not found: {path}")
        return path, False

    bucket, prefix = _parse_s3_uri(source)
    name = prefix.rsplit("/", 1)[-1]
    if local_cache_dir is not None:
        cached = local_cache_dir / name
        if (cached / "meta/info.json").is_file():
            return cached.resolve(), False

    digest = hashlib.sha256(source.encode()).hexdigest()[:8]
    dest = raw_root / f"{name}-{digest}"
    dest.mkdir(parents=True, exist_ok=True)

    if shutil.which("aws"):
        cmd = [
            "aws",
            "s3",
            "sync",
            f"s3://{bucket}/{prefix}/",
            str(dest),
            "--only-show-errors",
        ]
        for key in DROP_VIDEO_KEYS:
            cmd.extend(["--exclude", f"videos/*/{key}/*"])
        subprocess.run(cmd, check=True)
        return dest, True

    _pull_s3_boto3(source, dest)
    return dest, True


def _copy_hardlink_mp4(src: str, dst: str) -> str:
    """Hardlink video files on the same filesystem to avoid duplicating gigabytes of mp4s."""
    if src.endswith(".mp4"):
        try:
            os.link(src, dst)
            return dst
        except OSError:
            pass
    return shutil.copy2(src, dst)


def _ignore_dropped_videos(_directory: str, entries: list[str]) -> set[str]:
    return {entry for entry in entries if entry in DROP_VIDEO_KEYS}


def clean_v21(root: Path) -> None:
    """Strip non-training columns/videos and flatten dict-valued feature names in a v2.1 copy."""
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    for col in DROP_COLUMNS:
        info["features"].pop(col, None)
    for feature in info["features"].values():
        if isinstance(feature.get("names"), dict):
            feature["names"] = next(iter(feature["names"].values()))
    info_path.write_text(json.dumps(info, indent=2))

    stats_path = root / "meta/episodes_stats.jsonl"
    if stats_path.exists():
        rows = [json.loads(line) for line in stats_path.read_text().splitlines() if line]
        for row in rows:
            for col in DROP_COLUMNS:
                row.get("stats", {}).pop(col, None)
        stats_path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    for key in DROP_VIDEO_KEYS:
        for video_dir in root.glob(f"videos/**/{key}"):
            if video_dir.is_dir():
                shutil.rmtree(video_dir, ignore_errors=True)

    for parquet_path in sorted(root.glob("data/**/*.parquet")):
        table = pq.read_table(parquet_path)
        present = [c for c in table.column_names if c not in DROP_COLUMNS]
        canonical_order = [c for c in CANONICAL_PARQUET_TYPES if c in present]
        extra = [c for c in present if c not in CANONICAL_PARQUET_TYPES]
        keep = canonical_order + extra
        changed = keep != table.column_names
        if changed:
            table = table.select(keep)

        # Deployment datasets store float64 while lab datasets store float32; cast both to
        # float32 so multi-dataset parquet merge never fails on mixed dtypes.
        fields = []
        for field in table.schema:
            target = CANONICAL_PARQUET_TYPES.get(field.name, field.type)
            if field.type != target:
                changed = True
            fields.append(pa.field(field.name, target))
        if changed:
            pq.write_table(table.cast(pa.schema(fields)), parquet_path)


def recompute_relative_stats(repo_id: str, root: Path, chunk_size: int) -> None:
    """Recompute meta/stats.json in place with relative-joint quantiles (gripper absolute)."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_edit_dataset",
            f"--repo_id={repo_id}",
            f"--root={root}",
            f"--new_root={root}",
            "--operation.type=recompute_stats",
            "--operation.overwrite=true",
            "--operation.skip_image_video=true",
            "--operation.num_workers=8",
            "--operation.relative_action=true",
            f"--operation.chunk_size={chunk_size}",
            '--operation.relative_exclude_joints=["gripper"]',
        ],
        check=True,
    )
    stats = json.loads((root / "meta/stats.json").read_text())
    if "q99" not in stats["action"]:
        raise RuntimeError(f"Expected quantile stats in {root}/meta/stats.json")


def _needs_h264_reencode(root: Path) -> bool:
    info = json.loads((root / "meta/info.json").read_text())
    for feature in info.get("features", {}).values():
        if feature.get("dtype") != "video":
            continue
        codec = (feature.get("info") or {}).get("video.codec")
        if codec and codec != "h264":
            return True
    return False


def _reencode_to_h264(repo_id: str, root: Path) -> None:
    """Normalize non-h264 datasets (e.g. legacy av1 lab sets) so multi-dataset merge succeeds."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_edit_dataset",
            f"--repo_id={repo_id}",
            f"--root={root}",
            f"--new_root={root}",
            "--operation.type=reencode_videos",
            "--operation.rgb_encoder.vcodec=h264",
            "--operation.rgb_encoder.pix_fmt=yuv420p",
            "--operation.num_workers=8",
            "--operation.overwrite=true",
        ],
        check=True,
    )


def _convert_one(
    src: Path, dest: Path, repo_id: str, chunk_size: int, *, compute_stats: bool
) -> Path:
    if (dest / READY_MARKER).exists():
        return dest

    tmp = dest.with_name(f"{dest.name}.tmp")
    for stale in (tmp, Path(f"{tmp}_old"), Path(f"{tmp}_v30"), dest):
        shutil.rmtree(stale, ignore_errors=True)

    shutil.copytree(src, tmp, copy_function=_copy_hardlink_mp4, ignore=_ignore_dropped_videos)
    clean_v21(tmp)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.convert_dataset_v21_to_v30",
            f"--repo-id={repo_id}",
            f"--root={tmp}",
            "--push-to-hub=false",
        ],
        check=True,
    )
    shutil.rmtree(f"{tmp}_old", ignore_errors=True)
    if _needs_h264_reencode(tmp):
        _reencode_to_h264(repo_id, tmp)
    if compute_stats:
        recompute_relative_stats(repo_id, tmp, chunk_size)
    (tmp / READY_MARKER).touch()
    tmp.rename(dest)
    return dest


def load_sources(sources: list[str], sources_file: Path | None) -> list[str]:
    items = [s.strip() for s in sources if s.strip()]
    if sources_file is not None:
        for line in sources_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                items.append(line)
    if not items:
        raise ValueError("At least one dataset source is required")
    return items


def prepare_datasets(
    sources: list[str],
    work_dir: Path,
    repo_id: str,
    chunk_size: int,
    *,
    restats: bool = False,
    local_cache_dir: Path | None = None,
    clean_intermediate: bool = True,
) -> Path:
    if not sources:
        raise ValueError("At least one dataset source is required")

    raw_root = work_dir / "raw"
    v3_root = work_dir / "v3"
    v3_root.mkdir(parents=True, exist_ok=True)

    is_mix = len(sources) > 1
    mix_digest = hashlib.sha256("|".join(sorted(sources)).encode()).hexdigest()[:10]
    merged = v3_root / f"{repo_id.replace('/', '_')}-{mix_digest}-merged"
    if is_mix and (merged / READY_MARKER).exists():
        if restats:
            recompute_relative_stats(repo_id, merged, chunk_size)
        return merged

    converted: list[tuple[str, Path]] = []
    for idx, src_uri in enumerate(sources):
        local_raw, owned_raw = pull_dataset(src_uri, raw_root, local_cache_dir=local_cache_dir)
        part_repo = repo_id if not is_mix else f"{repo_id}_part_{idx}"
        part_dest = v3_root / f"{local_raw.name}-v3"
        _convert_one(local_raw, part_dest, part_repo, chunk_size, compute_stats=not is_mix)
        converted.append((part_repo, part_dest))
        if clean_intermediate and owned_raw:
            shutil.rmtree(local_raw, ignore_errors=True)

    if not is_mix:
        root = converted[0][1]
        if restats:
            recompute_relative_stats(repo_id, root, chunk_size)
        return root

    shutil.rmtree(merged, ignore_errors=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_edit_dataset",
            f"--new_repo_id={repo_id}",
            f"--new_root={merged}",
            "--operation.type=merge",
            "--operation.concatenate_videos=false",
            "--operation.concatenate_data=false",
            f"--operation.repo_ids={json.dumps([r for r, _ in converted])}",
            f"--operation.roots={json.dumps([str(p) for _, p in converted])}",
        ],
        check=True,
    )
    if clean_intermediate:
        for _, part_dest in converted:
            shutil.rmtree(part_dest, ignore_errors=True)
    recompute_relative_stats(repo_id, merged, chunk_size)
    (merged / READY_MARKER).touch()
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", default=[], help="S3 URI or local v2.1 dir (repeatable)")
    parser.add_argument("--sources-file", type=Path, default=None, help="Newline-separated list of sources")
    parser.add_argument("--local-cache-dir", type=Path, default=None, help="Reuse local <dir>/<name> if present")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default="renav2/ora_mix")
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--restats", action="store_true")
    parser.add_argument("--keep-intermediate", action="store_true")
    args = parser.parse_args()

    sources = load_sources(args.source, args.sources_file)
    out_dir = prepare_datasets(
        sources,
        args.work_dir,
        args.repo_id,
        args.chunk_size,
        restats=args.restats,
        local_cache_dir=args.local_cache_dir,
        clean_intermediate=not args.keep_intermediate,
    )
    print(out_dir)


if __name__ == "__main__":
    main()
