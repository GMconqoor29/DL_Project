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
#   EPOCHS=6                  Số epoch tối đa (mặc định 6, early stopping patience=2)
#   BATCH_SIZE=4              Batch size mỗi bước (mặc định 4; grad-accum=4 => eff batch 16)
#   GRAD_ACCUM=4              Gradient accumulation steps
#   EXPORT_ALL_SPLITS=0       Đặt =1 sau khi chốt siêu tham số trên Val để xuất C3 cả test/calib/stress
#   FORCE_TRAIN=0             Đặt =1 nếu muốn train lại từ đầu thay vì bỏ qua khi đã có summary_3seeds.json
#   UPLOAD_HF=0               Đặt =1 (cần HF_TOKEN trong env/.env) để đẩy checkpoint tốt nhất lên HF

set -euo pipefail

STAGE="${1:-phobert}"
SEEDS="${SEEDS:-}"
EPOCHS="${EPOCHS:-6}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
EXPORT_ALL_SPLITS="${EXPORT_ALL_SPLITS:-0}"
FORCE_TRAIN="${FORCE_TRAIN:-0}"
UPLOAD_HF="${UPLOAD_HF:-0}"

DATA_DIR="${DATA_DIR:-data}"
WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"
PREDS_DIR="${PREDS_DIR:-preds}"

export TOKENIZERS_PARALLELISM=false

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

export_splits_for_model() {
  local ckpt="$1"
  local model_name="$2"
  local cache_root="${3:-}"

  for data_file in "${SPLITS[@]}"; do
    if [[ ! -f "${data_file}" ]]; then
      echo "[WARN] Bỏ qua (không thấy file): ${data_file}"
      continue
    fi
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
  for data_file in "${SPLITS[@]}"; do
    if [[ ! -f "${data_file}" ]]; then
      continue
    fi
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
        --fp16
    else
      echo "[SKIP] Đã có ${OUT}/summary_3seeds.json (đặt FORCE_TRAIN=1 để train lại)"
    fi

    for s in ${RUN_SEEDS}; do
      export_splits_for_model "${OUT}/seed_${s}/best_model.pt" "phobert_doc_seed${s}" ""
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
    ;;

  ablation)
    PAIR="${CACHE_PAIR:-phogpt4b}"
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
    ;;

  hybrid)
    CACHE_ROOT="${DATA_DIR}/features_cache/phogpt4b"
    OUT="${WEIGHTS_DIR}/hybrid_phogpt4b"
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
        --fp16
    else
      echo "[SKIP] Đã có ${OUT}/summary_3seeds.json (đặt FORCE_TRAIN=1 để train lại)"
    fi

    for s in ${RUN_SEEDS}; do
      export_splits_for_model "${OUT}/seed_${s}/best_model.pt" "hybrid_seed${s}" "${CACHE_ROOT}"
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
        --path-in-repo "hybrid_phogpt4b"
    fi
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
        --fp16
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
    ;;

  *)
    echo "Stage không hợp lệ: ${STAGE}. Chọn 1 trong: phobert | ablation | hybrid | hybrid_lite" >&2
    exit 1
    ;;
esac
