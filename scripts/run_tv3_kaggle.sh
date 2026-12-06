#!/usr/bin/env bash
# Script chạy chuẩn cho TV3 trên Kaggle GPU (1xT4 / 2xT4).
#
# Cách dùng trên Kaggle Notebook cell:
#   !bash scripts/run_tv3_kaggle.sh phobert       # Giai đoạn 1: PhoBERT Doc (3 seeds) — chạy ngay!
#   !bash scripts/run_tv3_kaggle.sh ablation      # Giai đoạn 2a: Ablation Stat-only (LogReg & LightGBM)
#   !bash scripts/run_tv3_kaggle.sh hybrid        # Giai đoạn 2b: Hybrid End-to-End (3 seeds, phogpt4b)
#   !bash scripts/run_tv3_kaggle.sh hybrid_lite   # P1: Hybrid Lite (qwen05b cho Web Demo CPU)
#
# Biến môi trường tùy chọn:
#   SEEDS="..."               Danh sách seed (mặc định 42 43 44 cho phobert/hybrid, 42 cho hybrid_lite)
#   CACHE_PAIR=phogpt4b       Cặp cache cho ablation/hybrid (mặc định phogpt4b; hỗ trợ qwen15b)
#   EPOCHS=6                  Số epoch tối đa (mặc định 6, early stopping patience=2)
#   BATCH_SIZE=4              Batch size mỗi bước (mặc định 4; grad-accum=4 => eff batch 16)
#   GRAD_ACCUM=4              Gradient accumulation steps
#   GRAD_CHECKPOINTING=0      Đặt =1 để giảm VRAM nếu chạy trên GPU nhỏ
#   EXPORT_ALL_SPLITS=0       Đặt =1 sau khi chốt siêu tham số trên Val để xuất C3 cả test/calib/stress
#   FORCE_TRAIN=0             Đặt =1 nếu muốn train lại từ đầu thay vì resume/skip khi đã có kết quả
#   UPLOAD_HF=0               Đặt =1 (cần HF_TOKEN) để đẩy checkpoint tốt nhất lên HF Model Repo
#   UPLOAD_PREDS=0            Đặt =1 (cần HF_TOKEN) để đẩy file C3 & báo cáo lên HF Dataset Repo
#   ARCHIVE_OUTPUTS=0         Đặt =1 để nén file C3 & báo cáo ra outputs/tv3_<stage>_results.tar.gz

set -euo pipefail

STAGE="${1:-phobert}"
SEEDS="${SEEDS:-}"
CACHE_PAIR="${CACHE_PAIR:-phogpt4b}"
EPOCHS="${EPOCHS:-6}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
GRAD_CHECKPOINTING="${GRAD_CHECKPOINTING:-0}"
EXPORT_ALL_SPLITS="${EXPORT_ALL_SPLITS:-0}"
FORCE_TRAIN="${FORCE_TRAIN:-0}"
UPLOAD_HF="${UPLOAD_HF:-0}"
UPLOAD_PREDS="${UPLOAD_PREDS:-0}"
ARCHIVE_OUTPUTS="${ARCHIVE_OUTPUTS:-0}"

DATA_DIR="${DATA_DIR:-data}"
WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"
PREDS_DIR="${PREDS_DIR:-preds}"
OUTPUT_ARCHIVE_DIR="${OUTPUT_ARCHIVE_DIR:-outputs}"

export TOKENIZERS_PARALLELISM=false

TRAIN_EXTRA_ARGS=()
if [[ "${GRAD_CHECKPOINTING}" == "1" ]]; then
  TRAIN_EXTRA_ARGS+=(--grad-checkpointing)
fi
if [[ "${FORCE_TRAIN}" != "1" ]]; then
  TRAIN_EXTRA_ARGS+=(--resume)
fi

SPLITS=(
  "${DATA_DIR}/processed/val.jsonl"
)
if [[ "${EXPORT_ALL_SPLITS}" == "1" ]]; then
  SPLITS+=(
    "${DATA_DIR}/processed/test.jsonl"
    "${DATA_DIR}/calib/val_calib.jsonl"
    "${DATA_DIR}/calib/test_calib.jsonl"
    "${DATA_DIR}/stress_test/test_vtp_domain.jsonl"
    "${DATA_DIR}/stress_test/test_iccies_commercial.jsonl"
    "${DATA_DIR}/stress_test/test_rewriting_robustness.jsonl"
  )
fi

EXISTING_SPLITS=()
for data_file in "${SPLITS[@]}"; do
  if [[ -f "${data_file}" ]]; then
    EXISTING_SPLITS+=("${data_file}")
  else
    echo "[WARN] Không thấy file split: ${data_file}"
  fi
done
if (( ${#EXISTING_SPLITS[@]} == 0 )); then
  echo "[ERROR] Không tìm thấy file dữ liệu nào trong SPLITS" >&2
  exit 1
fi

export_splits_for_model() {
  local ckpt="$1"
  local model_name="$2"
  local cache_root="${3:-}"

  for data_file in "${EXISTING_SPLITS[@]}"; do
    local stem
    stem="$(basename "${data_file}" .jsonl)"
    local cmd=(
      python -m src.models.doc_classifier predict
      --checkpoint "${ckpt}"
      --data "${data_file}"
      --output-dir "${PREDS_DIR}"
      --model-name "${model_name}"
      --batch-size 8
    )
    if [[ -n "${cache_root}" ]]; then
      local cache_file="${cache_root}/${stem}.pt"
      if [[ ! -f "${cache_file}" ]]; then
        echo "[WARN] Bỏ qua ${stem} (chưa có cache: ${cache_file})"
        continue
      fi
      cmd+=(--cache "${cache_file}")
    fi
    "${cmd[@]}"
  done
}

copy_best_seed_splits() {
  local src_model="$1"
  local dst_model="$2"
  for data_file in "${EXISTING_SPLITS[@]}"; do
    local stem
    stem="$(basename "${data_file}" .jsonl)"
    local src_file="${PREDS_DIR}/${src_model}_${stem}.jsonl"
    local dst_file="${PREDS_DIR}/${dst_model}_${stem}.jsonl"
    if [[ -f "${src_file}" ]]; then
      cp -f "${src_file}" "${dst_file}"
      echo "Đã sao chép C3 (${src_model} -> ${dst_model}): ${dst_file}"
    else
      echo "[WARN] Không thấy file nguồn để sao chép: ${src_file}"
    fi
  done
}

read_best_seed() {
  local summary_json="$1"
  python -c "import json, sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['best_seed'])" "${summary_json}"
}

build_exact_c3_patterns() {
  local -n _out_patterns=$1
  shift
  _out_patterns=()
  for model_name in "$@"; do
    for data_file in "${EXISTING_SPLITS[@]}"; do
      local stem
      stem="$(basename "${data_file}" .jsonl)"
      if [[ -f "${PREDS_DIR}/${model_name}_${stem}.jsonl" ]]; then
        _out_patterns+=("${model_name}_${stem}.jsonl")
      fi
    done
  done
}

finalize_stage_outputs() {
  local stage_tag="$1"
  local report_file="$2"
  shift 2
  local models=("$@")

  python -m src.models.doc_classifier validate-c3 \
    --preds-dir "${PREDS_DIR}" \
    --data-files "${EXISTING_SPLITS[@]}" \
    --models "${models[@]}"

  local patterns=()
  build_exact_c3_patterns patterns "${models[@]}"

  if [[ "${UPLOAD_PREDS}" == "1" ]]; then
    local up_cmd=(
      python -m src.models.doc_classifier upload-preds
      --preds-dir "${PREDS_DIR}"
      --patterns "${patterns[@]}"
      --report-subdir "${stage_tag}"
    )
    if [[ -f "${report_file}" ]]; then
      up_cmd+=(--report-files "${report_file}")
    fi
    "${up_cmd[@]}"
  fi

  if [[ "${ARCHIVE_OUTPUTS}" == "1" ]]; then
    mkdir -p "${OUTPUT_ARCHIVE_DIR}"
    local archive_path="${OUTPUT_ARCHIVE_DIR}/tv3_${stage_tag}_results.tar.gz"
    local tar_inputs=()
    for pat in "${patterns[@]}"; do
      tar_inputs+=("${PREDS_DIR}/${pat}")
    done
    if [[ -f "${report_file}" ]]; then
      tar_inputs+=("${report_file}")
    fi
    tar -czf "${archive_path}" "${tar_inputs[@]}"
    echo "Đã nén kết quả stage ${stage_tag} -> ${archive_path}"
  fi
}

case "${STAGE}" in
  phobert)
    OUT="${WEIGHTS_DIR}/phobert_doc"
    RUN_SEEDS="${SEEDS:-42 43 44}"
    if [[ "${FORCE_TRAIN}" == "1" || ! -f "${OUT}/summary_3seeds.json" ]]; then
      # shellcheck disable=SC2086
      python -m src.models.doc_classifier train \
        --mode phobert \
        --train "${DATA_DIR}/processed/train.jsonl" \
        --val "${DATA_DIR}/processed/val.jsonl" \
        --output-dir "${OUT}" \
        --seeds ${RUN_SEEDS} \
        --epochs "${EPOCHS}" \
        --batch-size "${BATCH_SIZE}" \
        --grad-accum "${GRAD_ACCUM}" \
        --fp16 \
        "${TRAIN_EXTRA_ARGS[@]}"
    else
      echo "[SKIP] Đã có ${OUT}/summary_3seeds.json (đặt FORCE_TRAIN=1 để train lại)"
    fi

    STAGE_MODELS=("phobert_doc")
    for s in ${RUN_SEEDS}; do
      export_splits_for_model "${OUT}/seed_${s}/best_model.pt" "phobert_doc_seed${s}" ""
      STAGE_MODELS+=("phobert_doc_seed${s}")
    done

    BEST_SEED="$(read_best_seed "${OUT}/summary_3seeds.json")"
    if [[ " ${RUN_SEEDS} " == *" ${BEST_SEED} "* ]]; then
      copy_best_seed_splits "phobert_doc_seed${BEST_SEED}" "phobert_doc"
    else
      export_splits_for_model "${OUT}/seed_${BEST_SEED}/best_model.pt" "phobert_doc" ""
    fi

    if [[ "${UPLOAD_HF}" == "1" ]]; then
      python -m src.models.doc_classifier upload-weights \
        --local-dir "${OUT}/seed_${BEST_SEED}" \
        --path-in-repo "phobert_doc"
    fi

    finalize_stage_outputs "phobert" "${OUT}/summary_3seeds.json" "${STAGE_MODELS[@]}"
    ;;

  ablation)
    PAIR="${CACHE_PAIR}"
    CACHE_ROOT="${DATA_DIR}/features_cache/${PAIR}"
    OUT="${WEIGHTS_DIR}/ablation_stat_${PAIR}"

    if [[ "${FORCE_TRAIN}" == "1" || ! -f "${OUT}/ablation_val_metrics.json" ]]; then
      python -m src.models.doc_classifier ablation-stat \
        --train "${DATA_DIR}/processed/train.jsonl" \
        --train-cache "${CACHE_ROOT}/train.pt" \
        --val "${DATA_DIR}/processed/val.jsonl" \
        --val-cache "${CACHE_ROOT}/val.pt" \
        --output-dir "${OUT}" \
        --seed 42
    else
      echo "[SKIP] Đã có ${OUT}/ablation_val_metrics.json (đặt FORCE_TRAIN=1 để chạy lại)"
    fi

    export_splits_for_model "${OUT}/logreg_model.json" "stat_logreg_${PAIR}" "${CACHE_ROOT}"
    export_splits_for_model "${OUT}/lgbm_meta.json" "stat_lgbm_${PAIR}" "${CACHE_ROOT}"

    finalize_stage_outputs "ablation_${PAIR}" "${OUT}/ablation_val_metrics.json" \
      "stat_logreg_${PAIR}" "stat_lgbm_${PAIR}"
    ;;

  hybrid)
    PAIR="${CACHE_PAIR}"
    CACHE_ROOT="${DATA_DIR}/features_cache/${PAIR}"
    OUT="${WEIGHTS_DIR}/hybrid_${PAIR}"
    RUN_SEEDS="${SEEDS:-42 43 44}"
    if [[ "${FORCE_TRAIN}" == "1" || ! -f "${OUT}/summary_3seeds.json" ]]; then
      # shellcheck disable=SC2086
      python -m src.models.doc_classifier train \
        --mode hybrid \
        --train "${DATA_DIR}/processed/train.jsonl" \
        --train-cache "${CACHE_ROOT}/train.pt" \
        --val "${DATA_DIR}/processed/val.jsonl" \
        --val-cache "${CACHE_ROOT}/val.pt" \
        --output-dir "${OUT}" \
        --seeds ${RUN_SEEDS} \
        --epochs "${EPOCHS}" \
        --batch-size "${BATCH_SIZE}" \
        --grad-accum "${GRAD_ACCUM}" \
        --fp16 \
        "${TRAIN_EXTRA_ARGS[@]}"
    else
      echo "[SKIP] Đã có ${OUT}/summary_3seeds.json (đặt FORCE_TRAIN=1 để train lại)"
    fi

    STAGE_MODELS=("hybrid")
    for s in ${RUN_SEEDS}; do
      export_splits_for_model "${OUT}/seed_${s}/best_model.pt" "hybrid_seed${s}" "${CACHE_ROOT}"
      STAGE_MODELS+=("hybrid_seed${s}")
    done

    BEST_SEED="$(read_best_seed "${OUT}/summary_3seeds.json")"
    if [[ " ${RUN_SEEDS} " == *" ${BEST_SEED} "* ]]; then
      copy_best_seed_splits "hybrid_seed${BEST_SEED}" "hybrid"
    else
      export_splits_for_model "${OUT}/seed_${BEST_SEED}/best_model.pt" "hybrid" "${CACHE_ROOT}"
    fi

    if [[ "${UPLOAD_HF}" == "1" ]]; then
      python -m src.models.doc_classifier upload-weights \
        --local-dir "${OUT}/seed_${BEST_SEED}" \
        --path-in-repo "hybrid_${PAIR}"
    fi

    finalize_stage_outputs "hybrid_${PAIR}" "${OUT}/summary_3seeds.json" "${STAGE_MODELS[@]}"
    ;;

  hybrid_lite)
    CACHE_ROOT="${DATA_DIR}/features_cache/qwen05b"
    OUT="${WEIGHTS_DIR}/hybrid_lite_qwen05b"
    LITE_SEEDS="${SEEDS:-42}"
    if [[ "${FORCE_TRAIN}" == "1" || ! -f "${OUT}/summary_3seeds.json" ]]; then
      # shellcheck disable=SC2086
      python -m src.models.doc_classifier train \
        --mode hybrid \
        --train "${DATA_DIR}/processed/train.jsonl" \
        --train-cache "${CACHE_ROOT}/train.pt" \
        --val "${DATA_DIR}/processed/val.jsonl" \
        --val-cache "${CACHE_ROOT}/val.pt" \
        --output-dir "${OUT}" \
        --seeds ${LITE_SEEDS} \
        --epochs "${EPOCHS}" \
        --batch-size "${BATCH_SIZE}" \
        --grad-accum "${GRAD_ACCUM}" \
        --fp16 \
        "${TRAIN_EXTRA_ARGS[@]}"
    else
      echo "[SKIP] Đã có ${OUT}/summary_3seeds.json (đặt FORCE_TRAIN=1 để train lại)"
    fi

    BEST_SEED="$(read_best_seed "${OUT}/summary_3seeds.json")"
    export_splits_for_model "${OUT}/seed_${BEST_SEED}/best_model.pt" "hybrid_lite" "${CACHE_ROOT}"

    if [[ "${UPLOAD_HF}" == "1" ]]; then
      python -m src.models.doc_classifier upload-weights \
        --local-dir "${OUT}/seed_${BEST_SEED}" \
        --path-in-repo "hybrid_lite_qwen05b"
    fi

    finalize_stage_outputs "hybrid_lite" "${OUT}/summary_3seeds.json" "hybrid_lite"
    ;;

  *)
    echo "Stage không hợp lệ: ${STAGE}. Chọn 1 trong: phobert | ablation | hybrid | hybrid_lite" >&2
    exit 1
    ;;
esac
