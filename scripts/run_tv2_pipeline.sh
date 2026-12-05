#!/usr/bin/env bash
# Pipeline GPU của TV2 trên một máy (server riêng hoặc Kaggle). Chạy trong tmux:
#   tmux new -s tv2 "bash scripts/run_tv2_pipeline.sh 2>&1 | tee runs/tv2_pipeline.log"
#
# Các bước (mỗi bước chạy lại được, bước trích đặc trưng tự làm tiếp phần còn thiếu):
#   0. Kiểm tra trên 20 mẫu debug (bắt buộc)
#   1. Gate G1 cho cặp PhoGPT-4B  -> runs/g1_phogpt4b/g1_report.json
#   2. Trích cache PhoGPT-4B toàn bộ data-v1 (Core -> Calib -> ST1 -> ST2 -> ST3) và gộp
#   3. Trích cache Qwen2.5-0.5B (bản Lite) và gộp
#   4. Điểm zero-shot + chọn & đóng băng ngưỡng (val, val_calib) cho cả 2 cặp
#
# Chống dừng giữa chừng:
#   - Trong Python (src/features/extractor.py: build_extractor / extract_batch_safe): OOM -> giảm batch;
#     lỗi kernel -> attention eager; vẫn lỗi -> đổi cách đặt model (shared -> two-gpu -> single); bài đơn lẻ
#     OOM -> bỏ qua + ghi skipped_*.tsv. Lỗi bất kỳ -> ghi phần đã trích trước khi thoát.
#   - Ở đây: mỗi bước trích thử lại tối đa EXTRACT_TRIES lần (tiến trình mới, làm tiếp từ part cuối);
#     một cặp hỏng không chặn cặp còn lại; G1 đã chạy xong thì dùng lại kết quả (FORCE_G1=1 để chạy lại).
#   - Exit 0 = mọi cặp xong; exit 1 = còn cặp lỗi (server_run_all.sh sẽ chạy lại vòng mới).
# Biến môi trường:
#   PAIR_MAIN=phogpt4b   đổi sang qwen15b nếu G1 FAIL (plan 4.2)
#   SKIP_G1=1            bỏ qua G1 (đã chạy)       FORCE_G1=1   chạy lại G1 dù đã có kết quả
#   CONTINUE_ON_G1_FAIL=1  vẫn trích cặp chính dù G1 FAIL (mặc định: chỉ trích bản Lite qwen05b, chờ nhóm quyết định)
#   PUSH_REPO=DLProject05/vi-mixed-ai-detection   đẩy cache đã gộp lên HF (mặc định: không đẩy)
#   BATCH=4 PLACEMENT=auto ATTN=sdpa EXTRACT_TRIES=3
set -uo pipefail
cd "$(dirname "$0")/.."
PAIR_MAIN="${PAIR_MAIN:-phogpt4b}"
BATCH="${BATCH:-4}"
PLACEMENT="${PLACEMENT:-auto}"
ATTN="${ATTN:-sdpa}"
EXTRACT_TRIES="${EXTRACT_TRIES:-3}"
PUSH_ARGS=()
[[ -n "${PUSH_REPO:-}" ]] && PUSH_ARGS=(--push-repo "$PUSH_REPO")
mkdir -p runs
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# trích đặc trưng tự làm tiếp từ part cuối => thử lại (tiến trình mới: CUDA context sạch) nếu lỗi giữa chừng
extract_with_retry() {
  local n rc
  for ((n = 1; n <= EXTRACT_TRIES; n++)); do
    rc=0
    python scripts/extract_features.py "$@" --batch-size "$BATCH" --placement "$PLACEMENT" --attn "$ATTN" || rc=$?
    [[ $rc -eq 0 ]] && return 0
    [[ $rc -eq 2 ]] && { echo "Lỗi cấu hình (exit 2): không thử lại."; return 2; }
    echo "extract_features lỗi (exit $rc, lần $n/$EXTRACT_TRIES)$( ((n < EXTRACT_TRIES)) && echo ', thử lại sau 60s...')"
    ((n < EXTRACT_TRIES)) && sleep 60
  done
  return 1
}

echo "=== [0] Kiểm tra trên 20 mẫu debug ($(date)) ==="
python -m pytest tests/test_tv2_features.py -q || { echo "Unit test FAIL: lỗi code, dừng."; exit 2; }
extract_with_retry --pair qwen05b --inputs data/sample_debug.jsonl --out-dir runs/debug_cache \
  && python scripts/merge_cache.py --pair qwen05b --parts-dir runs/debug_cache/qwen05b/parts \
       --out-dir runs/debug_cache/qwen05b/merged --inputs data/sample_debug.jsonl \
  && python scripts/run_zeroshot.py --cache-dir runs/debug_cache/qwen05b/merged --pair qwen05b-debug --out-dir runs/debug_preds \
  || { echo "Kiểm tra 20 mẫu debug FAIL: không chạy tiếp (lỗi ở đây sẽ lặp lại trên dữ liệu thật)."; exit 1; }

PAIRS_TO_RUN=("$PAIR_MAIN" qwen05b)
FAILED=()
G1_DIR="runs/g1_$PAIR_MAIN"
g1_verdict() {  # in PASS/FAIL nếu báo cáo G1 đầy đủ (lượt G1 chạy hết), ngược lại in rỗng
  python - "$G1_DIR/g1_report.json" <<'PY' 2>/dev/null
import json, sys
r = json.load(open(sys.argv[1]))
if r.get("complete"):
    print("PASS" if r["G1_pass"] else "FAIL")
PY
}
if [[ -z "${SKIP_G1:-}" ]]; then
  VERDICT=""
  [[ -z "${FORCE_G1:-}" ]] && VERDICT="$(g1_verdict)"
  if [[ -n "$VERDICT" ]]; then
    echo "=== [1] Gate G1: $PAIR_MAIN — dùng lại kết quả đã có: $VERDICT ($G1_DIR/g1_report.json) ==="
  else
    for n in 1 2; do
      echo "=== [1] Gate G1: $PAIR_MAIN, lần $n ($(date)) ==="
      python scripts/g1_check.py --pair "$PAIR_MAIN" --n-auroc 100 --batch-size "$BATCH" \
          --placement "$PLACEMENT" --attn "$ATTN" --out "$G1_DIR"
      VERDICT="$(g1_verdict)"
      [[ -n "$VERDICT" ]] && break
      echo "G1 không chạy hết (lỗi, lần $n/2)"; ((n < 2)) && { echo "thử lại sau 60s..."; sleep 60; }
    done
  fi
  if [[ "$VERDICT" == "PASS" ]]; then
    echo "G1_PASS" > runs/G1_STATUS
  elif [[ -n "${CONTINUE_ON_G1_FAIL:-}" ]]; then
    echo "G1 ${VERDICT:-LỖI} nhưng CONTINUE_ON_G1_FAIL=1 -> vẫn trích $PAIR_MAIN"
    echo "G1_${VERDICT:-ERROR}" > runs/G1_STATUS
  else
    # G1 lỗi (không phải FAIL) sẽ được chạy lại ở vòng sau vì báo cáo chưa có "complete"
    echo "G1 ${VERDICT:-LỖI} -> KHÔNG trích $PAIR_MAIN; chỉ trích bản Lite qwen05b. Xem $G1_DIR/g1_report.json"
    echo "G1_${VERDICT:-ERROR}" > runs/G1_STATUS
    PAIRS_TO_RUN=(qwen05b)
    [[ -z "$VERDICT" ]] && FAILED+=("G1:$PAIR_MAIN")  # G1 lỗi != G1 FAIL: exit 1 để vòng sau chạy lại G1
  fi
fi

run_pair() {
  local PAIR="$1"
  echo "=== [2/3] Trích cache $PAIR ($(date)) ==="
  extract_with_retry --pair "$PAIR" --out-dir features_cache || return 1
  python scripts/merge_cache.py --pair "$PAIR" --parts-dir "features_cache/$PAIR/parts" \
      --out-dir "features_cache/$PAIR" "${PUSH_ARGS[@]}" || return 1
  echo "=== [4] Zero-shot + ngưỡng $PAIR ($(date)) ==="
  if [[ -f "preds/thresholds_zs-$PAIR.json" ]]; then
    python scripts/run_zeroshot.py --cache-dir "features_cache/$PAIR" || return 1
  else
    python scripts/run_zeroshot.py --cache-dir "features_cache/$PAIR" --calibrate || return 1
  fi
}

for PAIR in "${PAIRS_TO_RUN[@]}"; do
  run_pair "$PAIR" || { echo "!!! Cặp $PAIR lỗi — chuyển sang cặp tiếp theo"; FAILED+=("$PAIR"); }
done
if ((${#FAILED[@]})); then
  echo "=== XONG MỘT PHẦN ($(date)): lỗi ở ${FAILED[*]} ==="
  exit 1
fi
echo "=== XONG ($(date)) ==="
