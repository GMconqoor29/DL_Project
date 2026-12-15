#!/bin/sh
set -eu

mode="${TV6_MODE:-fast}"
checkpoint_cache="${TV6_CHECKPOINT_CACHE:-/app/checkpoints}"

case "$mode" in
  fast|lite|full) ;;
  *) echo "[tv6] Lỗi: TV6_MODE phải là fast, lite hoặc full (nhận: $mode)." >&2; exit 2 ;;
esac

echo "[tv6] Khởi động Mode $mode; checkpoint: $checkpoint_cache; Hugging Face cache: ${HF_HUB_CACHE:-/app/weights/hf}."
mkdir -p "$checkpoint_cache" "${HF_HUB_CACHE:-/app/weights/hf}"

echo "[tv6] Kiểm tra và tải checkpoint của Mode $mode..."
if python scripts/download_weights.py --mode "$mode" --cache-dir "$checkpoint_cache"; then
  echo "[tv6] Checkpoint Mode $mode đã sẵn sàng."
  checkpoints_ready=1
else
  status=$?
  echo "[tv6] Không thể chuẩn bị checkpoint Mode $mode (mã lỗi $status). Giao diện sẽ mở nhưng không chạy mock." >&2
  checkpoints_ready=0
fi

if [ "$checkpoints_ready" -eq 1 ]; then
  case "$mode" in
    fast) resource_script="scripts/download_fast_resources.py" ;;
    lite) resource_script="scripts/download_lite_resources.py" ;;
    full) resource_script="scripts/download_full_resources.py" ;;
  esac
  echo "[tv6] Kiểm tra và tải backbone của Mode $mode..."
  if python "$resource_script"; then
    echo "[tv6] Backbone Mode $mode đã sẵn sàng."
  else
    status=$?
    echo "[tv6] Không thể chuẩn bị backbone Mode $mode (mã lỗi $status)." >&2
  fi
fi

if python -c 'import os,sys; from app.inference_pipeline import available_modes,fast_unavailable_reason; mode=os.environ.get("TV6_MODE", "fast"); ready=mode in available_modes(); reason="" if ready else (fast_unavailable_reason() if mode == "fast" else "thiếu adapter hoặc tài nguyên suy luận"); print("[tv6] Mode %s: %s" % (mode, "sẵn sàng" if ready else reason), flush=True); sys.exit(0 if ready else 3)'; then
  echo "[tv6] Mode $mode có thể suy luận."
else
  echo "[tv6] Mode $mode chưa khả dụng; giao diện sẽ ẩn mode thiếu model và không chạy mock." >&2
fi

echo "[tv6] Mở Gradio tại 0.0.0.0:7860 (share link tắt)."
exec python -m app.main
