"""Load a fine-tuned Ora checkpoint (LoRA or full) and verify inference + latency on a real frame."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def load_ora_policy(
    checkpoint_dir: Path,
    codec_dir: Path | None,
    *,
    compile_model: bool = False,
    device: str = "cuda",
):
    """Load an OraPolicy and its processors, swapping in codec_dir for LoRA adapters."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.ora.modeling_ora import OraPolicy

    config = PreTrainedConfig.from_pretrained(str(checkpoint_dir))
    config.device = device
    config.compile_model = compile_model
    if codec_dir is not None:
        config.action_codec = str(codec_dir)

    if (checkpoint_dir / "adapter_config.json").exists():
        from peft import PeftConfig, PeftModel

        adapter = PeftConfig.from_pretrained(str(checkpoint_dir))
        base = OraPolicy.from_pretrained(adapter.base_model_name_or_path, config=config)
        policy = PeftModel.from_pretrained(base, str(checkpoint_dir), config=adapter).get_base_model()
    else:
        policy = OraPolicy.from_pretrained(str(checkpoint_dir), config=config)

    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        config,
        str(checkpoint_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post, config


def sample_action_chunk(
    policy,
    pre,
    post,
    frame: dict,
    *,
    samples: int = 1,
    temperature: float | None = None,
) -> np.ndarray:
    """Run one-step conversation inference (resetting state per call) and optionally average samples."""
    import torch

    orig_temp = policy.config.action_temperature
    if temperature is not None:
        policy.config.action_temperature = temperature

    chunks: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for _ in range(samples):
                for part in (policy, pre, post):
                    part.reset()
                actions = post(policy.predict_action_chunk(pre(frame)))
                arr = actions[0].float().cpu().numpy()
                arr[:, -1] = np.clip(arr[:, -1], 0.0, 1.0)
                chunks.append(arr)
    finally:
        policy.config.action_temperature = orig_temp

    return np.mean(chunks, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--repo-id", default="renav2/ora_mix")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--warm-runs", type=int, default=5)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    policy, pre, post, config = load_ora_policy(args.checkpoint, args.codec, compile_model=args.compile)
    dataset = LeRobotDataset(args.repo_id, root=args.data)
    row = dataset[0]

    frame = {
        "observation.state": row["observation.state"].float()[None],
        "task": [str(row["task"])],
    }
    for key in sorted(config.image_features):
        frame[key] = row[key].float()[None]

    t0 = time.monotonic()
    first = sample_action_chunk(policy, pre, post, frame, samples=args.samples)
    cold_ms = (time.monotonic() - t0) * 1000.0

    warm_ms: list[float] = []
    for _ in range(args.warm_runs):
        t_start = time.monotonic()
        last = sample_action_chunk(policy, pre, post, frame, samples=args.samples)
        warm_ms.append((time.monotonic() - t_start) * 1000.0)

    expected_shape = (int(config.chunk_size), 7)
    if tuple(last.shape) != expected_shape:
        raise RuntimeError(f"Expected actions shape {expected_shape}, got {tuple(last.shape)}")
    if not np.isfinite(last).all():
        raise RuntimeError("Non-finite values in predicted actions")

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "codec": str(args.codec),
        "chunk_size": int(config.chunk_size),
        "action_shape": list(last.shape),
        "samples": args.samples,
        "compile_model": args.compile,
        "cold_ms": round(cold_ms, 1),
        "warm_mean_ms": round(float(np.mean(warm_ms)), 1),
        "warm_p50_ms": round(float(np.percentile(warm_ms, 50)), 1),
        "peak_vram_gb": peak_vram_gb,
        "first_action": [round(float(x), 4) for x in first[0]],
        "gripper_range": [round(float(last[:, -1].min()), 4), round(float(last[:, -1].max()), 4)],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
