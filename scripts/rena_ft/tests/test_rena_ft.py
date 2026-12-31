"""CPU-only unit tests for scripts/rena_ft."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prepare_data
import serve
import train_codec
import train_ora
import validate_data


def test_clean_v21_strips_openpi_columns_and_flattens_names(tmp_path: Path) -> None:
    meta = tmp_path / "meta"
    data = tmp_path / "data/chunk-000"
    extra_cam = tmp_path / "videos/chunk-000/observation.images.image_3"
    keep_cam = tmp_path / "videos/chunk-000/observation.images.image_0"
    meta.mkdir(parents=True)
    data.mkdir(parents=True)
    extra_cam.mkdir(parents=True)
    keep_cam.mkdir(parents=True)
    (extra_cam / "episode_000000.mp4").write_bytes(b"unused")
    (keep_cam / "episode_000000.mp4").write_bytes(b"keep")

    info = {
        "features": {
            "action": {"shape": [7], "names": {"motors": ["joint_1", "gripper"]}},
            "observation.images.image_0": {"shape": [480, 640, 3]},
            "observation.images.image_3": {"shape": [480, 640, 3]},
            "observation.task_stage": {"shape": [1]},
            "annotation.bbox_normalized": {"shape": [4]},
        }
    }
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "episodes_stats.jsonl").write_text(
        json.dumps(
            {
                "episode_index": 0,
                "stats": {
                    "action": {},
                    "observation.images.image_3": {},
                    "observation.task_stage": {},
                },
            }
        )
        + "\n"
    )
    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array([[0.1, 0.2]], type=pa.list_(pa.float64())),
                "action": pa.array([[0.1, 0.2]], type=pa.list_(pa.float64())),
                "timestamp": pa.array([0.04], type=pa.float64()),
                "observation.task_stage": [1],
                "annotation.bbox_normalized": [[0.0]],
            }
        ),
        data / "episode_000000.parquet",
    )

    prepare_data.clean_v21(tmp_path)

    cleaned_info = json.loads((meta / "info.json").read_text())
    assert list(cleaned_info["features"]) == ["action", "observation.images.image_0"]
    assert cleaned_info["features"]["action"]["names"] == ["joint_1", "gripper"]
    assert not extra_cam.exists()
    assert keep_cam.exists()

    cleaned_stats = json.loads((meta / "episodes_stats.jsonl").read_text().strip())
    assert list(cleaned_stats["stats"]) == ["action"]
    cleaned_table = pq.read_table(data / "episode_000000.parquet")
    assert cleaned_table.column_names == ["observation.state", "action", "timestamp"]
    assert cleaned_table.schema.field("observation.state").type == pa.list_(pa.float32())
    assert cleaned_table.schema.field("action").type == pa.list_(pa.float32())
    assert cleaned_table.schema.field("timestamp").type == pa.float32()


def test_load_sources_and_hardlink_copy(tmp_path: Path) -> None:
    src_file = tmp_path / "sources.txt"
    src_file.write_text("# comment\n\ns3://bucket/a\ns3://bucket/b\n")
    assert prepare_data.load_sources(["s3://bucket/x"], src_file) == [
        "s3://bucket/x",
        "s3://bucket/a",
        "s3://bucket/b",
    ]

    src_mp4 = tmp_path / "ep.mp4"
    dst_mp4 = tmp_path / "ep_copy.mp4"
    src_mp4.write_bytes(b"video-bytes")
    prepare_data._copy_hardlink_mp4(str(src_mp4), str(dst_mp4))
    assert src_mp4.stat().st_ino == dst_mp4.stat().st_ino


def test_needs_h264_reencode_detects_av1_only(tmp_path: Path) -> None:
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(
        json.dumps({"features": {"observation.images.image_0": {"dtype": "video", "info": {"video.codec": "av1"}}}})
    )
    assert prepare_data._needs_h264_reencode(tmp_path) is True

    (meta / "info.json").write_text(
        json.dumps({"features": {"observation.images.image_0": {"dtype": "video", "info": {"video.codec": "h264"}}}})
    )
    assert prepare_data._needs_h264_reencode(tmp_path) is False


def test_extract_relative_chunks_respects_episode_boundaries_and_gripper(tmp_path: Path) -> None:
    data = tmp_path / "data/chunk-000"
    data.mkdir(parents=True)

    # Two episodes of length 3 each; chunk_size=2 yields 2 chunks per episode (4 total), never crossing boundary.
    episodes = [0, 0, 0, 1, 1, 1]
    states = [
        [1.0, 0.2],
        [1.5, 0.4],
        [2.0, 0.6],
        [10.0, 0.1],
        [11.0, 0.8],
        [12.0, 0.9],
    ]
    actions = [
        [1.2, 0.3],
        [1.8, 0.5],
        [2.1, 0.7],
        [10.5, 0.2],
        [11.5, 0.85],
        [12.5, 0.95],
    ]
    pq.write_table(
        pa.table({"episode_index": episodes, "observation.state": states, "action": actions}),
        data / "file-000.parquet",
    )

    gripper_mask = np.array([False, True])
    chunks = train_codec.extract_relative_chunks(tmp_path, chunk_size=2, gripper_mask=gripper_mask)

    assert chunks.shape == (4, 2, 2)
    # Chunk 0 (ep 0, t=0): joint relative to state[0]=1.0, gripper absolute
    np.testing.assert_allclose(chunks[0], [[0.2, 0.3], [0.8, 0.5]], atol=1e-6)
    # Chunk 2 (ep 1, t=0): joint relative to state[3]=10.0, gripper absolute
    np.testing.assert_allclose(chunks[2], [[0.5, 0.2], [1.5, 0.85]], atol=1e-6)


def test_select_best_codec_prefers_chunk50_when_within_error_budget() -> None:
    def make_report(tag: str, chunk: int, tokens: int, err: float) -> train_codec.CodecReport:
        return train_codec.CodecReport(
            tag=tag,
            chunk_size=chunk,
            tokens=tokens,
            codec_dir=f"/tmp/{tag}",
            num_chunks=100,
            train_seconds=10.0,
            codebook_usage=0.5,
            joint_err_rad_p50=err / 2,
            joint_err_rad_p90=err * 0.8,
            joint_err_rad_p99=err * 1.2,
            worst_joint_err_rad_p90=err,
            worst_joint_err_rad_moving_p90=err,
            worst_joint_err_rad_moving_p99=err * 1.3,
            gripper_err_p90=0.01,
            gripper_err_p99=0.02,
        )

    reports_ok = [
        make_report("c50_t10", 50, 10, 0.04),
        make_report("c50_t20", 50, 20, 0.03),
        make_report("c10_t10", 10, 10, 0.01),
    ]
    # Both chunk=50 codecs pass <= 0.05; pick fewer tokens (c50_t10) for faster VLM decode.
    assert train_codec.select_best_codec(reports_ok, 50, 0.05).tag == "c50_t10"

    reports_fallback = [
        make_report("c50_t10", 50, 10, 0.12),
        make_report("c50_t20", 50, 20, 0.08),
        make_report("c10_t10", 10, 10, 0.015),
    ]
    assert train_codec.select_best_codec(reports_fallback, 50, 0.05).tag == "c10_t10"
    assert train_codec.select_best_codec(reports_fallback, 50, 0.05, force_chunk=50).tag == "c50_t20"


def test_msgpack_roundtrip_and_jpeg_decoding() -> None:
    arr = np.arange(14, dtype=np.float32).reshape(2, 7)
    packed = serve.packb({"actions": arr, "scalar": np.float32(1.5)})
    unpacked = serve.unpackb(packed)
    np.testing.assert_array_equal(unpacked["actions"], arr)
    assert unpacked["scalar"] == pytest.approx(1.5)

    img = np.full((32, 48, 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG")
    decoded = serve.decode_image_rgb(buf.getvalue())
    assert decoded.shape == (32, 48, 3)
    assert decoded.dtype == np.uint8


def test_ensure_5d_images_unsqueezes_only_4d_camera_tensors() -> None:
    class FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.ndim = len(shape)

        def unsqueeze(self, dim: int) -> FakeTensor:
            assert dim == 1
            return FakeTensor((self.shape[0], 1, *self.shape[1:]))

    batch = {
        "observation.images.image_0": FakeTensor((4, 3, 240, 320)),
        "observation.images.image_1": FakeTensor((4, 1, 3, 240, 320)),
        "observation.state": FakeTensor((4, 1, 7)),
    }
    fixed = train_ora.ensure_5d_images(
        batch, ["observation.images.image_0", "observation.images.image_1"]
    )
    assert fixed["observation.images.image_0"].shape == (4, 1, 3, 240, 320)
    assert fixed["observation.images.image_1"].shape == (4, 1, 3, 240, 320)
    assert fixed["observation.state"].shape == (4, 1, 7)


def test_validate_metadata_and_parquets_passes_and_catches_drift(tmp_path: Path) -> None:
    meta = tmp_path / "meta"
    data = tmp_path / "data/chunk-000"
    meta.mkdir(parents=True)
    data.mkdir(parents=True)

    cam_feat = {"dtype": "video", "shape": [480, 640, 3], "info": {"video.codec": "h264"}}
    (meta / "info.json").write_text(
        json.dumps(
            {
                "fps": 25,
                "total_episodes": 2,
                "total_frames": 2,
                "features": {
                    "observation.images.image_0": cam_feat,
                    "observation.images.image_1": cam_feat,
                    "observation.images.image_2": cam_feat,
                    "observation.state": {"dtype": "float32", "shape": [7]},
                    "action": {"dtype": "float32", "shape": [7]},
                },
            }
        )
    )
    (meta / "stats.json").write_text(
        json.dumps(
            {
                "observation.state": {"q01": [0.0] * 7, "q99": [1.0] * 7},
                "action": {"q01": [-0.1] * 7, "q99": [0.1] * 7},
            }
        )
    )
    row_f32 = pa.table(
        {
            "observation.state": pa.array([[0.0] * 7], type=pa.list_(pa.float32())),
            "action": pa.array([[0.0] * 7], type=pa.list_(pa.float32())),
        }
    )
    pq.write_table(row_f32, data / "file-000.parquet")
    pq.write_table(row_f32, data / "file-001.parquet")

    report = validate_data.validate_metadata_and_parquets(tmp_path)
    assert report["parquet_files"] == 2
    assert report["video_codec"] == "h264"

    # Mixed float64 in a second shard must be caught loudly.
    row_f64 = pa.table(
        {
            "observation.state": pa.array([[0.0] * 7], type=pa.list_(pa.float64())),
            "action": pa.array([[0.0] * 7], type=pa.list_(pa.float32())),
        }
    )
    pq.write_table(row_f64, data / "file-001.parquet")
    with pytest.raises(ValueError, match="schema drift"):
        validate_data.validate_metadata_and_parquets(tmp_path)

