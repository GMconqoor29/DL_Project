#!/usr/bin/env bash
# Chạy TOÀN BỘ phần GPU của TV2 trên server riêng, không cần giám sát (tắt laptop được).
#
# Khởi động (một lần, từ gốc repo trên server):
#   tmux new -d -s tv2run "bash scripts/server_run_all.sh"
# Xem tiến độ:   tail -f runs/server_run_all.log      |   cat runs/STATUS
# Dừng:          tmux kill-session -t tv2run          (chạy lại lệnh trên sẽ làm tiếp, không trích lại phần đã xong)
#
# Các bước:
#   1. Chờ các phiên tải model (tmux tv2models / tv2qwen) xong
#   2. Cài phiên bản thư viện đã pin (requirements-tv2.txt: transformers 4.47.1 cho PhoGPT)
#   3. Lấy code mới nhất của branch BRANCH
#   4. scripts/run_tv2_pipeline.sh: kiểm tra 20 mẫu -> G1 -> trích PhoGPT-4B + Qwen-0.5B -> gộp -> zero-shot + ngưỡng
#   5. (P1, không bắt buộc) QLoRA Qwen2.5-1.5B nếu RUN_QLORA=1
# Chống dừng: bước 4 tự chạy lại tối đa ROUNDS vòng (mặc định 3, nghỉ 5 phút giữa các vòng). Mỗi vòng làm tiếp
# phần còn thiếu (part đã ghi, G1 đã xong được dùng lại). Exit 2 (unit test FAIL / lỗi cấu hình) thì không chạy lại.
# Biến môi trường: VENV, BRANCH, RUN_QLORA, ROUNDS, và mọi biến của run_tv2_pipeline.sh (PAIR_MAIN, BATCH, PUSH_REPO...)
set -uo pipefail
cd "$(dirname "$0")/.."
REPO_DIR="$(pwd)"
VENV="${VENV:-$HOME/venvs/dlproject}"
BRANCH="${BRANCH:-feat/tv2-zeroshot-features}"
mkdir -p runs
LOG="$REPO_DIR/runs/server_run_all.log"
exec > >(tee -a "$LOG") 2>&1
status() { echo "$(date '+%F %T') $*" | tee "$REPO_DIR/runs/STATUS"; }

status "BẮT ĐẦU"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

status "1/5 chờ tải model xong"
while tmux has-session -t tv2models 2>/dev/null || tmux has-session -t tv2qwen 2>/dev/null; do sleep 60; done
export HF_HUB_DISABLE_XET=1
for m in vinai/PhoGPT-4B vinai/PhoGPT-4B-Chat Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-0.5B-Instruct; do
  python -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','*.py','*.safetensors','*.bin','*.txt','*.model'])" \
    || { status "LỖI: không tải được $m"; exit 1; }
done

status "2/5 lấy code branch $BRANCH"
git fetch -q origin "$BRANCH" && git checkout -q -f -B "$BRANCH" "origin/$BRANCH" || { status "LỖI: git"; exit 1; }
git log --oneline -1

status "3/5 cài thư viện đã pin"
pip install -q -r requirements-tv2.txt || { status "LỖI: pip"; exit 1; }
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpus', torch.cuda.device_count())"

ROUNDS="${ROUNDS:-3}"
for ((round = 1; ; round++)); do
  status "4/5 pipeline TV2 (G1 -> trích -> gộp -> zero-shot), vòng $round/$ROUNDS"
  rc=0
  bash scripts/run_tv2_pipeline.sh || rc=$?
  if [[ $rc -eq 0 ]]; then
    status "4/5 pipeline XONG ($(cat runs/G1_STATUS 2>/dev/null))"
    break
  fi
  if [[ $rc -eq 2 || $round -ge $ROUNDS ]]; then
    status "LỖI: pipeline dừng (exit $rc, vòng $round/$ROUNDS) — xem runs/server_run_all.log; chạy lại lệnh khởi động để làm tiếp"
    exit 1
  fi
  status "4/5 vòng $round lỗi (exit $rc) — nghỉ 5 phút rồi chạy vòng $((round + 1)) (làm tiếp phần còn thiếu)"
  sleep 300
done

if [[ "${RUN_QLORA:-0}" == "1" ]]; then
  status "5/5 QLoRA Qwen2.5-1.5B (P1)"
  python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-1.5B', allow_patterns=['*.json','*.safetensors','*.txt'])"
  CUDA_VISIBLE_DEVICES=0 python scripts/train_qlora.py --out runs/qlora_qwen15b \
    && status "5/5 QLoRA XONG" || status "QLoRA lỗi (P1, không ảnh hưởng phần P0) — xem log"
fi
status "HOÀN TẤT: features_cache/, preds/, runs/g1_*/g1_report.json"
