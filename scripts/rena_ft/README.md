# Standalone Ora LoRA Fine-Tuning for `renav2`

Self-contained scripts to pull `renav2` LeRobot v2.1 datasets from S3, benchmark `chunk=50` vs `chunk=10` FSQ action codecs in 7-D relative joint space, fine-tune `lerobot/ora` with LoRA r32 on a single 48–96 GB GPU, verify inference latency, and serve an `openpi`-compatible WebSocket endpoint for `rena-sim`.

Uses an isolated `uv` environment (`scripts/rena_ft/pyproject.toml`) pinned to `huggingface/lerobot` PR `#5763` (`feat/ora`), with no dependency on `rena-training`.

## Smoke run (200 steps)

```bash
S3_URIS="s3://<bucket>/<dataset>" bash scripts/rena_ft/run.sh /tmp/ora_smoke_out
```

Deliverables written to `<OUT_DIR>`:
- `codec_benchmark.json` / `codec_benchmark.md` — reconstruction error across `50:10`, `50:20`, and `10:10`
- `selected_codec/` — winning `ora_fsq` codec (`chunk=50` if moving worst-joint p90 <= `0.05` rad, else `chunk=10`)
- `checkpoint/` — saved LoRA adapter + pre/post processors
- `smoke_report.json` — cold/warm inference latency, peak VRAM, output shape & bounds

## Full `renav2` S3 mix run

Pass a comma-separated `S3_URIS` list and full step budget:

```bash
S3_URIS="s3://<bucket>/<dataset_a>,s3://<bucket>/<dataset_b>" \
REPO_ID="renav2/ora_full_mix" \
STEPS=10000 SAVE_FREQ=2000 WARMUP_STEPS=300 \
bash scripts/rena_ft/run.sh /tmp/ora_full_out
```

## Serve for `rena-sim`

```bash
uv run --project scripts/rena_ft python scripts/rena_ft/serve.py \
  --checkpoint /path/to/checkpoint \
  --codec /path/to/selected_codec \
  --port 8080 \
  --compile
```

Pass `--samples 8 --temperature 1.0` to average 8 sampled action chunks per step (higher accuracy, higher latency).
