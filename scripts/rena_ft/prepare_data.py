"""Pull renav2 LeRobot v2.1 datasets from S3, clean openpi-only columns, and convert to v3."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq

# Columns read only by openpi's stage head and bbox grounding; LeRobot v3 rejects scalar task_stage
# and all-NaN bbox columns.
DROP_COLUMNS = ("observation.task_stage", "annotation.bbox_normalized")
READY_MARKER = ".ora_rena_ready"


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    stripped = uri.removeprefix("s3://")
    bucket, _, prefix = stripped.partition("/")
    if not bucket or not prefix:
        raise ValueError(f"Expected s3://<bucket>/<prefix>, got {uri!r}")
    return bucket, prefix.rstrip("/")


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
            if not rel or rel.endswith("/"):
                continue
            target = dest / rel
            if target.exists() and target.stat().st_size == obj["Size"]:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(target))


def pull_dataset(source: str, raw_root: Path) -> Path:
    """Return local path for an S3 URI or existing local dataset directory."""
    if not source.startswith("s3://"):
        path = Path(source).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Local dataset directory not found: {path}")
        return path

    bucket, prefix = _parse_s3_uri(source)
    digest = hashlib.sha256(source.encode()).hexdigest()[:8]
    name = prefix.rsplit("/", 1)[-1]
    dest = raw_root / f"{name}-{digest}"
    dest.mkdir(parents=True, exist_ok=True)

    if shutil.which("aws"):
        subprocess.run(
            ["aws", "s3", "sync", f"s3://{bucket}/{prefix}/", str(dest), "--only-show-errors"],
            check=True,
        )
        return dest

    _pull_s3_boto3(source, dest)
    return dest


def clean_v21(root: Path) -> None:
    """Strip openpi-only columns and flatten dict-valued feature names in a v2.1 copy."""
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

    for parquet_path in sorted(root.glob("data/**/*.parquet")):
        table = pq.read_table(parquet_path)
        keep = [c for c in table.column_names if c not in DROP_COLUMNS]
        if len(keep) != len(table.column_names):
            pq.write_table(table.select(keep), parquet_path)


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
            "--operation.relative_action=true",
            f"--operation.chunk_size={chunk_size}",
            '--operation.relative_exclude_joints=["gripper"]',
        ],
        check=True,
    )
    stats = json.loads((root / "meta/stats.json").read_text())
    if "q99" not in stats["action"]:
        raise RuntimeError(f"Expected quantile stats in {root}/meta/stats.json")


def _convert_one(src: Path, dest: Path, repo_id: str, chunk_size: int) -> Path:
    if (dest / READY_MARKER).exists():
        return dest

    tmp = dest.with_name(f"{dest.name}.tmp")
    for stale in (tmp, Path(f"{tmp}_old"), Path(f"{tmp}_v30"), dest):
        shutil.rmtree(stale, ignore_errors=True)

    shutil.copytree(src, tmp)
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
    recompute_relative_stats(repo_id, tmp, chunk_size)
    (tmp / READY_MARKER).touch()
    tmp.rename(dest)
    return dest


def prepare_datasets(
    sources: list[str],
    work_dir: Path,
    repo_id: str,
    chunk_size: int,
    restats: bool = False,
) -> Path:
    if not sources:
        raise ValueError("At least one dataset source is required")

    raw_root = work_dir / "raw"
    v3_root = work_dir / "v3"
    v3_root.mkdir(parents=True, exist_ok=True)

    converted: list[tuple[str, Path]] = []
    for idx, src_uri in enumerate(sources):
        local_raw = pull_dataset(src_uri, raw_root)
        part_repo = repo_id if len(sources) == 1 else f"{repo_id}_part_{idx}"
        part_dest = v3_root / f"{local_raw.name}-v3"
        converted.append((part_repo, _convert_one(local_raw, part_dest, part_repo, chunk_size)))

    if len(converted) == 1:
        root = converted[0][1]
        if restats:
            recompute_relative_stats(repo_id, root, chunk_size)
        return root

    mix_digest = hashlib.sha256("|".join(sorted(sources)).encode()).hexdigest()[:10]
    merged = v3_root / f"{repo_id.replace('/', '_')}-{mix_digest}-merged"
    if not (merged / READY_MARKER).exists():
        shutil.rmtree(merged, ignore_errors=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "lerobot.scripts.lerobot_edit_dataset",
                f"--new_repo_id={repo_id}",
                f"--new_root={merged}",
                "--operation.type=merge",
                f"--operation.repo_ids={json.dumps([r for r, _ in converted])}",
                f"--operation.roots={json.dumps([str(p) for _, p in converted])}",
            ],
            check=True,
        )
        recompute_relative_stats(repo_id, merged, chunk_size)
        (merged / READY_MARKER).touch()
    elif restats:
        recompute_relative_stats(repo_id, merged, chunk_size)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, help="S3 URI or local v2.1 dir (repeatable)")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default="renav2/ora_mix")
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--restats", action="store_true")
    args = parser.parse_args()

    out_dir = prepare_datasets(args.source, args.work_dir, args.repo_id, args.chunk_size, restats=args.restats)
    print(out_dir)


if __name__ == "__main__":
    main()
