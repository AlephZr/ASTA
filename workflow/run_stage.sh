#!/usr/bin/env bash
# Complete paper-aligned execution workflow for the anonymous ASTA artifact.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARTIFACT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

usage() {
  cat <<'EOF'
Usage: workflow/run_stage.sh STAGE [CONFIG]

Stages:
  prepare      Build and materialize the reasoning-rich candidate pool.
  materialize  Materialize the included ASTA 20% subset.
  warmup       Train the 5% scoring checkpoint (paper: warm-up checkpoint).
  proxy        Extract forward-only step proxies (paper: Proxy Construction).
  score        Compute ordered-history and answer utilities.
  select       Aggregate utilities and select the top 20% samples.
  train        Post-train on the selected subset with the reported LoRA recipe.
  evaluate     Generate benchmark predictions with VLMEvalKit.
  review       Optionally score saved predictions with a local judge.
  analyze      Regenerate compact reports and the calibration figure.
  verify       Run integrity checks and focused unit tests.
EOF
}

if [[ ${1:-} == "--help" || ${1:-} == "-h" || $# -lt 1 ]]; then
  usage
  exit 0
fi

STAGE=$1
CONFIG=${2:-$SCRIPT_DIR/config.env}
if [[ ! -f "$CONFIG" ]]; then
  echo "Configuration not found: $CONFIG" >&2
  echo "Copy workflow/config.example.env to workflow/config.env and edit it." >&2
  exit 2
fi
# shellcheck source=/dev/null
source "$CONFIG"

: "${WORK_ROOT:?Set WORK_ROOT in the configuration}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT in the configuration}"
: "${MMATHCOT_ROOT:?Set MMATHCOT_ROOT in the configuration}"

CANDIDATE_POOL=${CANDIDATE_POOL:-$WORK_ROOT/train_swift.jsonl}
MATERIALIZED_CANDIDATE=$WORK_ROOT/train_swift.materialized.jsonl
MATERIALIZED_WARMUP=${WARMUP_JSONL:-$WORK_ROOT/warmup_5pct.jsonl}
MATERIALIZED_BEST=$WORK_ROOT/asta_selected_20pct.jsonl
PROXY_DIR=$OUTPUT_ROOT/proxy/warmup5
SCORE_DIR=$OUTPUT_ROOT/scores/warmup5
SELECTION_DIR=$OUTPUT_ROOT/selections/asta20
SCORING_OUTPUT_DIR=$OUTPUT_ROOT/checkpoints/scoring-warmup5
SCORING_CHECKPOINT=${SCORING_CHECKPOINT:-$SCORING_OUTPUT_DIR}
MODEL=${MODEL:-Qwen/Qwen3-VL-2B-Instruct}
mkdir -p "$WORK_ROOT" "$OUTPUT_ROOT"

materialize() {
  # Dataset Construction: keep archived paths portable and write execution copies.
  python "$ARTIFACT_ROOT/tools/materialize_image_paths.py" \
    --input "${ASTA_SELECTION_JSONL:?Set ASTA_SELECTION_JSONL to the downloaded ASTA selection}" \
    --output "$MATERIALIZED_BEST" --image_root "$MMATHCOT_ROOT"
}

case "$STAGE" in
  prepare)
    # Dataset Construction: apply the single-image, answer, and step-count rules.
    : "${MMATHCOT_SOURCE:?Set MMATHCOT_SOURCE for the prepare stage}"
    python "$ARTIFACT_ROOT/tools/prepare_mmathcot.py" \
      --input "$MMATHCOT_SOURCE" --output "$CANDIDATE_POOL" \
      --image_root "$MMATHCOT_ROOT" --min_steps "${MIN_REASONING_STEPS:-8}"
    MATERIALIZED_CANDIDATE=$CANDIDATE_POOL
    materialize
    ;;
  materialize)
    materialize
    ;;
  warmup)
    [[ -f "$MATERIALIZED_WARMUP" ]] || { echo "Set WARMUP_JSONL to a locally prepared warm-up dataset." >&2; exit 2; }
    # Warm-up checkpoint: 5% fixed subset and the reported one-epoch LoRA recipe.
    CUDA_VISIBLE_DEVICES=${TRAIN_CUDA_VISIBLE_DEVICES:-0,1,2,3} \
    NPROC_PER_NODE=${TRAIN_NPROC_PER_NODE:-4} \
    MASTER_PORT=${MASTER_PORT:-29500} swift sft \
      --model "$MODEL" --dataset "$MATERIALIZED_WARMUP" \
      --load_from_cache_file true --split_dataset_ratio 0 --train_type lora \
      --torch_dtype bfloat16 --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}" \
      --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
      --attn_impl flash_attn --padding_free true \
      --learning_rate "${LEARNING_RATE:-1e-4}" \
      --lora_rank "${LORA_RANK:-8}" --lora_alpha "${LORA_ALPHA:-32}" \
      --target_modules all-linear --freeze_vit true --freeze_aligner true \
      --packing true --gradient_checkpointing true \
      --vit_gradient_checkpointing false \
      --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}" \
      --max_length "${MAX_LENGTH:-4096}" \
      --warmup_ratio "${WARMUP_TRAIN_RATIO:-0.05}" --deepspeed zero2 \
      --dataset_num_proc 4 --dataloader_num_workers 4 \
      --seed "${PRIMARY_SEED:-42}" --data_seed "${PRIMARY_SEED:-42}" \
      --save_steps "${SAVE_STEPS:-10000}" \
      --save_total_limit "${SAVE_TOTAL_LIMIT:-2}" --logging_steps 5 \
      --report_to tensorboard --run_name asta-scoring-warmup5 \
      --output_dir "$SCORING_OUTPUT_DIR" --add_version false --use_hf true
    ;;
  proxy)
    [[ -f "$CANDIDATE_POOL" ]] || { echo "Candidate pool not found: $CANDIDATE_POOL" >&2; exit 1; }
    [[ -d "$SCORING_CHECKPOINT" ]] || { echo "Scoring checkpoint not found: $SCORING_CHECKPOINT" >&2; exit 1; }
    # Proxy Construction: one forward-only signal pass, aggregated per step.
    CUDA_VISIBLE_DEVICES=${PROXY_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} \
    torchrun --standalone --nproc_per_node "${PROXY_NPROC_PER_NODE:-8}" \
      --master_port "${MASTER_PORT:-29500}" \
      "$ARTIFACT_ROOT/code/collect_proxy_grad.py" \
      --input_file "$CANDIDATE_POOL" --model_path "$SCORING_CHECKPOINT" \
      --output_dir "$PROXY_DIR" --batch_size "${PROXY_BATCH_SIZE:-16}" \
      --num_workers "${PROXY_NUM_WORKERS:-32}" --seed "${PRIMARY_SEED:-42}" \
      --include_answer --step_agg mean --bf16 --report_to none
    ;;
  score)
    # Step-Utility Estimation: ordered prefix history plus final-answer reference.
    python "$ARTIFACT_ROOT/code/comp_score_proxy.py" \
      --proxy_dir "$PROXY_DIR" --output_path "$SCORE_DIR" \
      --history_agg "${HISTORY_AGG:-cumulative_mean}" \
      --final_step_choice answer
    ;;
  select)
    # Sample-Level Aggregation and Budgeted Selection: Eq. weights and 20% budget.
    python "$ARTIFACT_ROOT/code/filter_data_dual_score.py" \
      --score_dataset_path "$SCORE_DIR" --original_data_path "$CANDIDATE_POOL" \
      --output_dir "$SELECTION_DIR" \
      --score_col_a hist_tracin_weighted --score_col_b final_tracin_weighted \
      --score_weight_a "${HISTORY_WEIGHT:-0.3}" \
      --score_weight_b "${ANSWER_WEIGHT:-0.7}" \
      --step_select_mode threshold --step_threshold "${STEP_THRESHOLD:-0.0}" \
      --step_min_keep 1 --sample_agg mean --sample_select_mode top_ratio \
      --sample_top_ratio "${SELECTION_RATIO:-0.2}" \
      --sample_min_selected_steps 1 --output_original_format jsonl \
      --postprocess_mode preserve
    ;;
  train)
    [[ -f "$MATERIALIZED_BEST" ]] || materialize
    if [[ ${TRAIN_DATASET:-best} == best ]]; then
      DATASET=$MATERIALIZED_BEST
    elif [[ ${TRAIN_DATASET:-best} == reconstructed ]]; then
      DATASET=$SELECTION_DIR/selected_original_data.jsonl
    else
      DATASET=$TRAIN_DATASET
    fi
    [[ -f "$DATASET" ]] || { echo "Training dataset not found: $DATASET" >&2; exit 1; }
    # Post-Training: the primary run uses the reported seed and LoRA recipe.
    SEED=${PRIMARY_SEED:-42}
      CUDA_VISIBLE_DEVICES=${TRAIN_CUDA_VISIBLE_DEVICES:-0,1,2,3} \
      NPROC_PER_NODE=${TRAIN_NPROC_PER_NODE:-4} \
      MASTER_PORT=$(( ${MASTER_PORT:-29500} + SEED % 1000 )) swift sft \
        --model "$MODEL" --dataset "$DATASET" --load_from_cache_file true \
        --split_dataset_ratio 0 --train_type lora --torch_dtype bfloat16 \
        --num_train_epochs "${NUM_TRAIN_EPOCHS:-1}" \
        --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
        --attn_impl flash_attn --padding_free true \
        --learning_rate "${LEARNING_RATE:-1e-4}" \
        --lora_rank "${LORA_RANK:-8}" --lora_alpha "${LORA_ALPHA:-32}" \
        --target_modules all-linear --freeze_vit true --freeze_aligner true \
        --packing true --gradient_checkpointing true \
        --vit_gradient_checkpointing false \
        --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}" \
        --max_length "${MAX_LENGTH:-4096}" \
        --warmup_ratio "${WARMUP_TRAIN_RATIO:-0.05}" --deepspeed zero2 \
        --dataset_num_proc 4 --dataloader_num_workers 4 --seed "$SEED" \
        --data_seed "$SEED" --save_steps "${SAVE_STEPS:-10000}" \
        --save_total_limit "${SAVE_TOTAL_LIMIT:-2}" --logging_steps 5 \
        --report_to tensorboard --run_name "asta20-seed${SEED}" \
        --output_dir "$OUTPUT_ROOT/checkpoints/asta20-seed${SEED}" \
        --add_version false --use_hf true
    ;;
  evaluate)
    : "${EVAL_MODEL_OR_CKPT:?Set EVAL_MODEL_OR_CKPT to a trained adapter or merged model}"
    read -r -a DATASETS <<< "${EVAL_DATASETS:?Set EVAL_DATASETS}"
    CUDA_VISIBLE_DEVICES=${EVAL_GPUS:-0} \
    python "$ARTIFACT_ROOT/code/analysis/swift_eval_infer_only.py" \
      --ckpt_dir "$EVAL_MODEL_OR_CKPT" --merge_lora true --use_hf true \
      --eval_backend VLMEvalKit --infer_backend vllm \
      --eval_output_dir "$OUTPUT_ROOT/evaluation/raw" \
      --result_path "$OUTPUT_ROOT/evaluation/eval_result.jsonl" \
      --eval_num_proc 8 --eval_dataset "${DATASETS[@]}"
    ;;
  review)
    # Evaluation Review: score complete saved predictions with a local judge.
    OPENAI_API_BASE=${JUDGE_API_BASE:?Set JUDGE_API_BASE} \
    OPENAI_API_KEY=${JUDGE_API_KEY:?Set JUDGE_API_KEY} \
    LOCAL_LLM=${JUDGE_MODEL:-Qwen/Qwen2.5-72B-Instruct} \
    python "$ARTIFACT_ROOT/code/analysis/rerun_vlmeval_review.py" \
      --run_root "$OUTPUT_ROOT/evaluation" \
      --output_root "$OUTPUT_ROOT/evaluation/reviewed" \
      --judge_model "${JUDGE_MODEL:-Qwen/Qwen2.5-72B-Instruct}" \
      --nproc "${JUDGE_NPROC:-16}"
    ;;
  analyze)
    # Evaluation Analysis: summarize the outputs produced by the evaluation stage.
    python "$ARTIFACT_ROOT/code/analysis/summarize_revision_eval.py" \
      --run_root "$OUTPUT_ROOT/evaluation" \
      --output "$OUTPUT_ROOT/analysis/evaluation_summary.json"
    ;;
  verify)
    python "$ARTIFACT_ROOT/tools/verify_artifact.py" "$ARTIFACT_ROOT"
    PYTHONPATH="$ARTIFACT_ROOT/code" \
      python -m unittest discover -s "$ARTIFACT_ROOT/tests" -p 'test_*.py'
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    usage >&2
    exit 2
    ;;
esac
