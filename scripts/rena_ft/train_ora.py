"""Thin launcher around lerobot_train that fixes Ora's n_history_steps=1 4-D image batch bug.

When n_history_steps=1, LeRobotDataset drops the length-1 time axis on video frames, yielding
(B, C, H, W) while OraPolicy.window_hidden_states indexes batch[key][b, step] expecting
(B, T, C, H, W). Unsqueezing 4-D camera tensors restores the expected time axis.
"""

from __future__ import annotations

from collections.abc import Iterable


def ensure_5d_images(batch: dict, image_keys: Iterable[str]) -> dict:
    updated = None
    for key in image_keys:
        tensor = batch.get(key)
        if tensor is None or tensor.ndim != 4:
            continue
        if updated is None:
            updated = dict(batch)
        updated[key] = tensor.unsqueeze(1)
    return updated if updated is not None else batch


def patch_ora_window_images() -> None:
    from lerobot.policies.ora.modeling_ora import OraPolicy

    orig_window_hidden_states = OraPolicy.window_hidden_states

    def _patched_window_hidden_states(self, batch, token_ids):
        fixed = ensure_5d_images(batch, self.config.image_features)
        return orig_window_hidden_states(self, fixed, token_ids)

    OraPolicy.window_hidden_states = _patched_window_hidden_states


def main() -> None:
    patch_ora_window_images()
    from lerobot.scripts.lerobot_train import main as lerobot_train_main

    lerobot_train_main()


if __name__ == "__main__":
    main()
