#!/usr/bin/env bash
# End-to-end headless Ora LoRA fine-tuning runner for renav2 S3 datasets.
#
# Usage:
#   S3_URIS="s3://bucket/ds1,s3://bucket/ds2" bash scripts/rena_ft/run.sh <OUT_DIR>
#   S3_URIS_FILE=/path/to/datasets.txt        bash scripts/rena_ft/run.sh <OUT_DIR>
#
# Heavy scratch (raw S3 datasets, v3 conversions, HF cache) stays in WORK_DIR
# (default: /tmp/ora_rena_work) so OUT_DIR only carries compact deliverables
# suitable for periodic S3 sync: codec_benchmark.*, selected_codec/,
# checkpoints/<step>/, checkpoint/ (final), and smoke_report.json.
set -euo pipefail

OUT_DIR="${1:?Usage: S3_URIS=... bash scripts/rena_ft/run.sh <OUT_DIR>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

S3_URIS="${S3_URIS:-}"
S3_URIS_FILE="${S3_URIS_FILE:-}"
V3_URI="${V3_URI:-}"
UPLOAD_V3_S3="${UPLOAD_V3_S3:-}"
if [ -z "$S3_URIS" ] && [ -z "$S3_URIS_FILE" ] && [ -z "$V3_URI" ]; then
  echo "Set S3_URIS, S3_URIS_FILE, or V3_URI" >&2
  exit 2
fi

REPO_ID="${REPO_ID:-renav2/ora_smoke}"
WORK_DIR="${WORK_DIR:-/tmp/ora_rena_work}"
LOCAL_CACHE_DIR="${LOCAL_CACHE_DIR:-}"
VALIDATE_ONLY="${VALIDATE_ONLY:-0}"

CODEC_CANDIDATES="${CODEC_CANDIDATES:-50:10,50:20,10:10}"
CODEC_STEPS="${CODEC_STEPS:-5000}"
PREFERRED_CHUNK="${PREFERRED_CHUNK:-50}"
MAX_JOINT_ERR_RAD="${MAX_JOINT_ERR_RAD:-0.05}"
FORCE_CHUNK="${FORCE_CHUNK:-}"
REUSE_CODECS="${REUSE_CODECS:-0}"

STEPS="${STEPS:-200}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SAVE_FREQ="${SAVE_FREQ:-200}"
LOG_FREQ="${LOG_FREQ:-20}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-2e-4}"
LR_END="${LR_END:-2e-5}"
WARMUP_STEPS="${WARMUP_STEPS:-20}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-32}"
IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS:-81920}"
SEED="${SEED:-1000}"
SMOKE_SAMPLES="${SMOKE_SAMPLES:-1}"
AUG="${AUG:-0}"

mkdir -p "$OUT_DIR" "$WORK_DIR"
export GIT_LFS_SKIP_SMUDGE=1
export HF_HOME="${HF_HOME:-$WORK_DIR/hf_cache}"

UV_RUN=(uv run --project "$SCRIPT_DIR")

echo "=== [1/5] Syncing isolated Ora LeRobot environment ==="
uv sync --project "$SCRIPT_DIR"

echo "=== [2/5] Preparing renav2 dataset(s) ==="
if [ -n "$V3_URI" ]; then
  if [[ "$V3_URI" == s3://* ]]; then
    V3_DIR="$WORK_DIR/data/v3_prebuilt"
    mkdir -p "$V3_DIR"
    aws s3 sync "${V3_URI%/}/" "$V3_DIR/" --only-show-errors
  else
    V3_DIR="$V3_URI"
  fi
else
  SOURCE_ARGS=()
  if [ -n "$S3_URIS" ]; then
    IFS=',' read -ra URI_LIST <<< "$S3_URIS"
    for uri in "${URI_LIST[@]}"; do
      trimmed="$(echo "$uri" | xargs)"
      [ -n "$trimmed" ] && SOURCE_ARGS+=(--source "$trimmed")
    done
  fi
  [ -n "$S3_URIS_FILE" ] && SOURCE_ARGS+=(--sources-file "$S3_URIS_FILE")
  [ -n "$LOCAL_CACHE_DIR" ] && SOURCE_ARGS+=(--local-cache-dir "$LOCAL_CACHE_DIR")

  V3_DIR="$("${UV_RUN[@]}" python "$SCRIPT_DIR/prepare_data.py" \
    "${SOURCE_ARGS[@]}" \
    --work-dir "$WORK_DIR/data" \
    --repo-id "$REPO_ID" \
    --chunk-size "$PREFERRED_CHUNK" | tail -n 1)"
fi
echo "Prepared LeRobot v3 dataset: $V3_DIR"

echo "=== [2b/5] Validating merged LeRobot v3 dataset ==="
"${UV_RUN[@]}" python "$SCRIPT_DIR/validate_data.py" \
  --data "$V3_DIR" \
  --repo-id "$REPO_ID" \
  --out "$OUT_DIR/validation_report.json"

if [ -z "$V3_URI" ] && [ -n "$UPLOAD_V3_S3" ]; then
  echo "Caching validated LeRobot v3 dataset to $UPLOAD_V3_S3"
  aws s3 sync "$V3_DIR/" "${UPLOAD_V3_S3%/}/" --only-show-errors
fi

if [ "$VALIDATE_ONLY" = "1" ]; then
  echo "=== VALIDATE_ONLY=1: dataset validation passed; exiting early ==="
  exit 0
fi

if [ "$REUSE_CODECS" = "1" ] && [ -f "$WORK_DIR/codecs/codec_benchmark.json" ]; then
  echo "=== [3/5] Reusing existing codecs from $WORK_DIR/codecs ==="
  SELECTED_JSON="$(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["selected"]))' "$WORK_DIR/codecs/codec_benchmark.json")"
else
  echo "=== [3/5] Training & benchmarking FSQ action codecs ($CODEC_CANDIDATES, $CODEC_STEPS steps) ==="
  CODEC_ARGS=(
    --data "$V3_DIR"
    --out-dir "$WORK_DIR/codecs"
    --candidates "$CODEC_CANDIDATES"
    --preferred-chunk "$PREFERRED_CHUNK"
    --max-joint-err-rad "$MAX_JOINT_ERR_RAD"
    --steps "$CODEC_STEPS"
    --seed "$SEED"
  )
  [ -n "$FORCE_CHUNK" ] && CODEC_ARGS+=(--force-chunk "$FORCE_CHUNK")

  SELECTED_JSON="$("${UV_RUN[@]}" python "$SCRIPT_DIR/train_codec.py" "${CODEC_ARGS[@]}" | tail -n 1)"
fi
cp "$WORK_DIR/codecs/codec_benchmark.json" "$OUT_DIR/"
cp "$WORK_DIR/codecs/codec_benchmark.md" "$OUT_DIR/"

SELECTED_CHUNK="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["chunk_size"])' "$SELECTED_JSON")"
SELECTED_TAG="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["tag"])' "$SELECTED_JSON")"
SELECTED_CODEC_DIR="$WORK_DIR/codecs/$SELECTED_TAG"

rm -rf "$OUT_DIR/selected_codec"
cp -r "$SELECTED_CODEC_DIR" "$OUT_DIR/selected_codec"
echo "Selected codec: $SELECTED_TAG (chunk_size=$SELECTED_CHUNK)"

if [ "$SELECTED_CHUNK" != "$PREFERRED_CHUNK" ]; then
  echo "Recomputing dataset quantile stats for selected chunk_size=$SELECTED_CHUNK"
  "${UV_RUN[@]}" python "$SCRIPT_DIR/prepare_data.py" \
    "${SOURCE_ARGS[@]}" \
    --work-dir "$WORK_DIR/data" \
    --repo-id "$REPO_ID" \
    --chunk-size "$SELECTED_CHUNK" \
    --restats > /dev/null
fi

echo "=== [4/5] Fine-tuning Ora (LoRA r=$LORA_R, steps=$STEPS, batch=${BATCH_SIZE}x${GRAD_ACCUM}, chunk=$SELECTED_CHUNK) ==="
TRAIN_OUT="$WORK_DIR/train_run"
rm -rf "$TRAIN_OUT"
mkdir -p "$OUT_DIR/checkpoints"

# Copy each finished LoRA adapter (no optimizer state) into OUT_DIR as training runs so
# periodic S3 sync preserves intermediate steps for multi-checkpoint sim evaluation.
sweep_checkpoints() {
  local ckpt_root="$TRAIN_OUT/checkpoints"
  [ -L "$ckpt_root/last" ] || return 0
  local latest
  latest="$(basename "$(readlink -f "$ckpt_root/last")")"
  for dir in "$ckpt_root"/[0-9]*; do
    [ -d "$dir/pretrained_model" ] || continue
    local step
    step="$(basename "$dir")"
    if [ "$((10#$step))" -gt "$((10#$latest))" ]; then
      continue
    fi
    local dest="$OUT_DIR/checkpoints/$step"
    if [ ! -f "$dest/.copied" ]; then
      local tmp="$OUT_DIR/checkpoints/.${step}.tmp"
      rm -rf "$tmp" "$dest"
      cp -rL "$dir/pretrained_model" "$tmp"
      touch "$tmp/.copied"
      mv "$tmp" "$dest"
    fi
  done
}

(
  while true; do
    sleep 30
    sweep_checkpoints || true
  done
) &
SWEEPER_PID=$!
trap 'kill "$SWEEPER_PID" 2>/dev/null || true' EXIT

EXTRA_TRAIN_ARGS=()
if [ "$AUG" = "1" ]; then
  EXTRA_TRAIN_ARGS+=(
    --dataset.image_transforms.enable=true
    --dataset.image_transforms.max_num_transforms=2
    --dataset.image_transforms.random_order=false
    '--dataset.image_transforms.tfs={"rotation":{"weight":1.0,"type":"RandomRotation","kwargs":{"degrees":[-5.0,5.0],"interpolation":"bilinear"}},"color":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":0.2,"contrast":[0.8,1.2],"saturation":[0.8,1.2],"hue":0.05}}}'
  )
fi

"${UV_RUN[@]}" python "$SCRIPT_DIR/train_ora.py" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$V3_DIR" \
  --dataset.video_backend=pyav \
  --policy.type=ora \
  --policy.pretrained_path=lerobot/ora \
  --policy.action_codec="$SELECTED_CODEC_DIR" \
  --policy.chunk_size="$SELECTED_CHUNK" \
  --policy.n_action_steps="$SELECTED_CHUNK" \
  --policy.action_start_offset=0 \
  --policy.n_history_steps=1 \
  --policy.opening_reasoning=false \
  --policy.use_relative_actions=true \
  --policy.image_max_pixels="$IMAGE_MAX_PIXELS" \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false \
  --policy.optimizer_lr="$LR" \
  --policy.scheduler_decay_lr="$LR_END" \
  --policy.scheduler_warmup_steps="$WARMUP_STEPS" \
  --policy.scheduler_decay_steps="$STEPS" \
  --accelerator.mixed_precision=bf16 \
  --accelerator.gradient_accumulation.steps="$GRAD_ACCUM" \
  --peft.method_type=LORA \
  --peft.r="$LORA_R" \
  --peft.lora_alpha="$LORA_ALPHA" \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --save_freq="$SAVE_FREQ" \
  --log_freq="$LOG_FREQ" \
  --num_workers="$NUM_WORKERS" \
  --env_eval_freq=0 \
  --seed="$SEED" \
  --job_name="ora_renav2_${SELECTED_TAG}" \
  --output_dir="$TRAIN_OUT" \
  "${EXTRA_TRAIN_ARGS[@]}"

kill "$SWEEPER_PID" 2>/dev/null || true
sweep_checkpoints

FINAL_CKPT="$TRAIN_OUT/checkpoints/last/pretrained_model"
rm -rf "$OUT_DIR/checkpoint"
cp -rL "$FINAL_CKPT" "$OUT_DIR/checkpoint"

echo "=== [5/5] Running post-train inference + latency smoke check ==="
"${UV_RUN[@]}" python "$SCRIPT_DIR/smoke_check.py" \
  --checkpoint "$OUT_DIR/checkpoint" \
  --codec "$OUT_DIR/selected_codec" \
  --data "$V3_DIR" \
  --repo-id "$REPO_ID" \
  --samples "$SMOKE_SAMPLES" \
  --out "$OUT_DIR/smoke_report.json"

echo "=== Done. Deliverables written to $OUT_DIR ==="
ls -lh "$OUT_DIR"
ls -lh "$OUT_DIR/checkpoints"
