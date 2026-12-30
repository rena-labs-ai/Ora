"""Standalone openpi-compatible WebSocket policy server for fine-tuned Ora checkpoints."""

from __future__ import annotations

import argparse
import asyncio
import functools
import http
import io
import json
import logging
import time
import traceback
from pathlib import Path

import msgpack
import numpy as np
from PIL import Image
import websockets.asyncio.server as ws_server
import websockets.exceptions
import websockets.frames

from smoke_check import load_ora_policy, sample_action_chunk

logger = logging.getLogger(__name__)


def pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)


def decode_image_rgb(raw: bytes | np.ndarray) -> np.ndarray:
    """Decode JPEG bytes or pass through an HWC uint8 RGB numpy array."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    arr = np.asarray(raw, dtype=np.uint8)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    return arr


def obs_to_frame(obs: dict, cameras: list[str]) -> dict:
    import torch

    prompt = obs["prompt"]
    if isinstance(prompt, bytes):
        prompt = prompt.decode("utf-8")

    frame: dict = {
        "observation.state": torch.tensor(np.asarray(obs["observation.state"], dtype=np.float32))[None],
        "task": [prompt],
    }
    for key in cameras:
        rgb = decode_image_rgb(obs[key])
        frame[key] = (torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0)[None]
    return frame


class OraPolicyServer:
    def __init__(
        self,
        checkpoint_dir: Path,
        codec_dir: Path | None,
        *,
        samples: int = 1,
        temperature: float | None = None,
        compile_model: bool = False,
    ) -> None:
        self._policy, self._pre, self._post, self._config = load_ora_policy(
            checkpoint_dir, codec_dir, compile_model=compile_model
        )
        self._cameras = sorted(self._config.image_features)
        self._samples = samples
        self._temperature = temperature
        self.metadata = {
            "model": checkpoint_dir.name,
            "policy": "ora",
            "action_horizon": int(self._config.chunk_size),
        }

    def infer(self, obs: dict) -> dict:
        frame = obs_to_frame(obs, self._cameras)
        started = time.monotonic()
        actions = sample_action_chunk(
            self._policy,
            self._pre,
            self._post,
            frame,
            samples=self._samples,
            temperature=self._temperature,
        )
        return {
            "actions": actions,
            "policy_timing": {"sample_actions_ms": (time.monotonic() - started) * 1000.0},
        }


async def _serve(policy: OraPolicyServer, host: str, port: int) -> None:
    def health_check(connection: ws_server.ServerConnection, request: ws_server.Request):
        if request.path != "/healthz":
            return None
        body = json.dumps({"status": "ok", **policy.metadata}) + "\n"
        return connection.respond(http.HTTPStatus.OK, body)

    async def handler(websocket: ws_server.ServerConnection) -> None:
        await websocket.send(packb(policy.metadata))
        prev_total_ms: float | None = None
        while True:
            try:
                t0 = time.monotonic()
                obs = unpackb(await websocket.recv())
                t_infer = time.monotonic()
                reply = policy.infer(obs)
                reply["server_timing"] = {"infer_ms": (time.monotonic() - t_infer) * 1000.0}
                if prev_total_ms is not None:
                    reply["server_timing"]["prev_total_ms"] = prev_total_ms
                await websocket.send(packb(reply))
                prev_total_ms = (time.monotonic() - t0) * 1000.0
            except websockets.exceptions.ConnectionClosed:
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error",
                )
                raise

    logger.info("Serving Ora policy on ws://%s:%d (%s)", host, port, policy.metadata)
    async with ws_server.serve(
        handler,
        host,
        port,
        compression=None,
        max_size=None,
        process_request=health_check,
    ):
        await asyncio.Future()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--codec", type=Path, default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    server = OraPolicyServer(
        args.checkpoint,
        args.codec,
        samples=args.samples,
        temperature=args.temperature,
        compile_model=args.compile,
    )
    asyncio.run(_serve(server, args.host, args.port))


if __name__ == "__main__":
    main()
