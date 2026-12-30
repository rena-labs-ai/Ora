"""Train and benchmark Ora FSQ action codecs on renav2 relative joint chunks."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

FSQ_LEVELS = (8, 8, 8, 8)
MOVING_THRESHOLD_RAD = 0.02


@dataclass(frozen=True)
class CodecCandidate:
    chunk_size: int
    tokens: int

    @property
    def tag(self) -> str:
        return f"c{self.chunk_size}_t{self.tokens}"


@dataclass(frozen=True)
class CodecReport:
    tag: str
    chunk_size: int
    tokens: int
    codec_dir: str
    num_chunks: int
    train_seconds: float
    codebook_usage: float
    joint_err_rad_p50: float
    joint_err_rad_p90: float
    joint_err_rad_p99: float
    worst_joint_err_rad_p90: float
    worst_joint_err_rad_moving_p90: float
    worst_joint_err_rad_moving_p99: float
    gripper_err_p90: float
    gripper_err_p99: float


def parse_candidates(spec: str) -> list[CodecCandidate]:
    candidates: list[CodecCandidate] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        chunk_s, sep, tokens_s = item.partition(":")
        if not sep:
            raise ValueError(f"Expected <chunk>:<tokens>, got {item!r}")
        candidates.append(CodecCandidate(int(chunk_s), int(tokens_s)))
    if not candidates:
        raise ValueError("No codec candidates parsed")
    return candidates


def load_action_names(data_root: Path) -> list[str]:
    info = json.loads((data_root / "meta/info.json").read_text())
    names = info["features"]["action"].get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()))
    if not names:
        dim = info["features"]["action"]["shape"][0]
        return [f"joint_{i + 1}" for i in range(dim - 1)] + ["gripper"]
    return list(names)


def extract_relative_chunks(
    data_root: Path, chunk_size: int, gripper_mask: np.ndarray
) -> np.ndarray:
    """Build (N, chunk_size, D) chunks: non-gripper dims relative to state[t], gripper absolute."""
    parquets = sorted(data_root.glob("data/**/*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files under {data_root}/data")

    episodes: list[np.ndarray] = []
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for path in parquets:
        table = pq.read_table(path, columns=["episode_index", "observation.state", "action"])
        episodes.append(table["episode_index"].to_numpy())
        states.append(np.stack(table["observation.state"].to_numpy()).astype(np.float32))
        actions.append(np.stack(table["action"].to_numpy()).astype(np.float32))

    ep_all = np.concatenate(episodes)
    state_all = np.concatenate(states)
    action_all = np.concatenate(actions)
    rel_mask = ~gripper_mask

    chunks: list[np.ndarray] = []
    boundaries = np.flatnonzero(np.diff(ep_all)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(ep_all)]))

    for start, end in zip(starts, ends, strict=True):
        ep_len = end - start
        if ep_len < chunk_size:
            continue
        ep_states = state_all[start:end]
        ep_actions = action_all[start:end]
        windows = np.lib.stride_tricks.sliding_window_view(ep_actions, chunk_size, axis=0)
        # sliding_window_view puts the window axis last: (M, D, chunk_size) -> (M, chunk_size, D)
        windows = np.swapaxes(windows, 1, 2).copy()
        anchor = ep_states[: ep_len - chunk_size + 1, None, :]
        windows[:, :, rel_mask] -= anchor[:, :, rel_mask]
        chunks.append(windows)

    if not chunks:
        raise RuntimeError(f"No episode had >= {chunk_size} frames under {data_root}")
    return np.concatenate(chunks, axis=0)


def select_best_codec(
    reports: list[CodecReport],
    preferred_chunk: int,
    max_joint_err_rad: float,
    force_chunk: int | None = None,
) -> CodecReport:
    """Pick the lowest-error codec at preferred_chunk within budget, else fall back to smallest error."""
    if not reports:
        raise ValueError("Cannot select from empty codec reports")

    if force_chunk is not None:
        forced = [r for r in reports if r.chunk_size == force_chunk]
        if not forced:
            raise ValueError(f"No trained codec matches forced chunk_size={force_chunk}")
        return min(forced, key=lambda r: r.worst_joint_err_rad_moving_p90)

    preferred = [
        r
        for r in reports
        if r.chunk_size == preferred_chunk and r.worst_joint_err_rad_moving_p90 <= max_joint_err_rad
    ]
    if preferred:
        return min(preferred, key=lambda r: (r.tokens, r.worst_joint_err_rad_moving_p90))

    return min(reports, key=lambda r: r.worst_joint_err_rad_moving_p90)


def _train_one(
    data_root: Path,
    out_dir: Path,
    candidate: CodecCandidate,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> CodecReport:
    import torch
    from lerobot.policies.ora.action_codec_ora import save_ora_codec, train_ora_codec

    action_names = load_action_names(data_root)
    gripper_mask = np.array(["gripper" in name.lower() for name in action_names], dtype=bool)
    relative_names = [name for name, is_g in zip(action_names, gripper_mask, strict=True) if not is_g]

    chunks = extract_relative_chunks(data_root, candidate.chunk_size, gripper_mask)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec_config = {
        "action_dim": chunks.shape[-1],
        "chunk_length": candidate.chunk_size,
        "width": 512,
        "depth": 4,
        "decoder_depth": 4,
        "heads": 8,
        "latent_positions": candidate.tokens,
        "fsq_groups": 1,
        "fsq_levels": list(FSQ_LEVELS),
        "clip_value": 4.0,
        "mu_law": 30.0,
        "motion_offset": "zero",
        "action_names": action_names,
        "relative_action_names": relative_names,
    }

    started = time.monotonic()
    codec, base_metrics = train_ora_codec(
        chunks,
        codec_config,
        gripper_mask,
        motion_offset="zero",
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        device=device,
        seed=seed,
    )
    elapsed = time.monotonic() - started
    save_ora_codec(codec, out_dir)

    codec = codec.to(device).eval()
    eval_chunks = chunks[:: max(1, len(chunks) // 50_000)]
    decoded_parts: list[np.ndarray] = []
    with torch.no_grad():
        for idx in range(0, len(eval_chunks), 4096):
            batch = torch.from_numpy(eval_chunks[idx : idx + 4096]).to(device)
            decoded_parts.append(codec.decode(codec.encode(batch)).cpu().numpy())
    decoded = np.concatenate(decoded_parts, axis=0)

    abs_err = np.abs(decoded - eval_chunks)
    joint_err = abs_err[:, :, ~gripper_mask]
    worst_joint = joint_err.max(axis=-1)
    moving = np.abs(eval_chunks[:, -1, ~gripper_mask]).max(axis=-1) > MOVING_THRESHOLD_RAD
    moving_worst = worst_joint[moving] if moving.any() else worst_joint
    gripper_err = abs_err[:, :, gripper_mask]

    report = CodecReport(
        tag=candidate.tag,
        chunk_size=candidate.chunk_size,
        tokens=candidate.tokens,
        codec_dir=str(out_dir),
        num_chunks=int(len(chunks)),
        train_seconds=round(elapsed, 1),
        codebook_usage=round(float(base_metrics["codebook_usage"]), 4),
        joint_err_rad_p50=round(float(np.percentile(joint_err, 50)), 5),
        joint_err_rad_p90=round(float(np.percentile(joint_err, 90)), 5),
        joint_err_rad_p99=round(float(np.percentile(joint_err, 99)), 5),
        worst_joint_err_rad_p90=round(float(np.percentile(worst_joint, 90)), 5),
        worst_joint_err_rad_moving_p90=round(float(np.percentile(moving_worst, 90)), 5),
        worst_joint_err_rad_moving_p99=round(float(np.percentile(moving_worst, 99)), 5),
        gripper_err_p90=round(float(np.percentile(gripper_err, 90)), 5),
        gripper_err_p99=round(float(np.percentile(gripper_err, 99)), 5),
    )
    (out_dir / "metrics.json").write_text(json.dumps(asdict(report), indent=2))
    return report


def format_markdown(reports: list[CodecReport], selected: CodecReport, max_err: float) -> str:
    lines = [
        "# Ora FSQ Codec Benchmark (`renav2` relative joints)",
        "",
        f"Selection rule: prefer `chunk=50` when moving worst-joint p90 <= `{max_err}` rad; selected **`{selected.tag}`**.",
        "",
        "| Tag | Chunk | Tokens | Joint p50 (rad) | Joint p90 (rad) | Worst-joint moving p90 (rad) | Gripper p90 | Codebook usage | Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        mark = " **<-- selected**" if r.tag == selected.tag else ""
        lines.append(
            f"| {r.tag}{mark} | {r.chunk_size} | {r.tokens} | {r.joint_err_rad_p50:.4f} | "
            f"{r.joint_err_rad_p90:.4f} | {r.worst_joint_err_rad_moving_p90:.4f} | "
            f"{r.gripper_err_p90:.4f} | {r.codebook_usage:.2%} | {r.train_seconds:.0f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--candidates", default="50:10,50:20,10:10")
    parser.add_argument("--preferred-chunk", type=int, default=50)
    parser.add_argument("--max-joint-err-rad", type=float, default=0.05)
    parser.add_argument("--force-chunk", type=int, default=None)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    candidates = parse_candidates(args.candidates)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    reports: list[CodecReport] = []
    for candidate in candidates:
        logger.info("Training codec %s (%d steps)...", candidate.tag, args.steps)
        report = _train_one(
            args.data,
            args.out_dir / candidate.tag,
            candidate,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        logger.info("Finished %s: moving worst-joint p90 = %.4f rad", report.tag, report.worst_joint_err_rad_moving_p90)
        reports.append(report)

    selected = select_best_codec(
        reports,
        preferred_chunk=args.preferred_chunk,
        max_joint_err_rad=args.max_joint_err_rad,
        force_chunk=args.force_chunk,
    )
    summary = {
        "selected": asdict(selected),
        "max_joint_err_rad": args.max_joint_err_rad,
        "candidates": [asdict(r) for r in reports],
    }
    (args.out_dir / "codec_benchmark.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "codec_benchmark.md").write_text(format_markdown(reports, selected, args.max_joint_err_rad))
    print(json.dumps(asdict(selected)))


if __name__ == "__main__":
    main()
