#!/usr/bin/env bash
# End-to-end headless Ora LoRA fine-tuning runner for renav2 S3 datasets.
#
# Usage:
#   bash scripts/rena_ft/run.sh <OUT_DIR>
#
# Heavy scratch (raw S3 datasets, v3 conversions, HF cache) stays in WORK_DIR
# (default: /tmp/ora_rena_work) so OUT_DIR only carries compact deliverables
# suitable for periodic S3 sync: codec_benchmark.*, selected_codec/, checkpoint/,
# smoke_report.json, and summary.md.
set -euo pipefail

OUT_DIR="${1:?Usage: S3_URIS=s3://bucket/dataset bash scripts/rena_ft/run.sh <OUT_DIR>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

S3_URIS="${S3_URIS:?Set S3_URIS to a comma-separated list of s3:// URIs or local dataset paths}"
REPO_ID="${REPO_ID:-renav2/ora_smoke}"
WORK_DIR="${WORK_DIR:-/tmp/ora_rena_work}"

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
LOG_FREQ="${LOG_FREQ:-10}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LR="${LR:-2e-4}"
LR_END="${LR_END:-2e-5}"
WARMUP_STEPS="${WARMUP_STEPS:-20}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-32}"
IMAGE_MAX_PIXELS="${IMAGE_MAX_PIXELS:-81920}"
SEED="${SEED:-1000}"
SMOKE_SAMPLES="${SMOKE_SAMPLES:-1}"

mkdir -p "$OUT_DIR" "$WORK_DIR"
export GIT_LFS_SKIP_SMUDGE=1
export HF_HOME="${HF_HOME:-$WORK_DIR/hf_cache}"

UV_RUN=(uv run --project "$SCRIPT_DIR")

echo "=== [1/5] Syncing isolated Ora LeRobot environment ==="
uv sync --project "$SCRIPT_DIR"

echo "=== [2/5] Preparing renav2 S3 dataset(s) ==="
SOURCE_ARGS=()
IFS=',' read -ra URI_LIST <<< "$S3_URIS"
for uri in "${URI_LIST[@]}"; do
  trimmed="$(echo "$uri" | xargs)"
  [ -n "$trimmed" ] && SOURCE_ARGS+=(--source "$trimmed")
done

V3_DIR="$("${UV_RUN[@]}" python "$SCRIPT_DIR/prepare_data.py" \
  "${SOURCE_ARGS[@]}" \
  --work-dir "$WORK_DIR/data" \
  --repo-id "$REPO_ID" \
  --chunk-size "$PREFERRED_CHUNK" | tail -n 1)"
echo "Prepared LeRobot v3 dataset: $V3_DIR"

if [ "$REUSE_CODECS" = "1" ] && [ -f "$WORK_DIR/codecs/codec_benchmark.json" ]; then
  echo "=== [3/5] Reusing existing codecs from $WORK_DIR/codecs ==="
  SELECTED_JSON="$(python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["selected"]))' "$WORK_DIR/codecs/codec_benchmark.json")"
else
  echo "=== [3/5] Training & benchmarking FSQ action codecs ($CODEC_CANDIDATES) ==="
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

echo "=== [4/5] Fine-tuning Ora (LoRA r=$LORA_R, steps=$STEPS, chunk=$SELECTED_CHUNK) ==="
TRAIN_OUT="$WORK_DIR/train_run"
rm -rf "$TRAIN_OUT"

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
  --output_dir="$TRAIN_OUT"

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
