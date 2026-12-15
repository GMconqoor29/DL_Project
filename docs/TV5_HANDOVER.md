# TV5 — Bàn giao triển khai

## Phạm vi và trạng thái

Đã triển khai PhoBERT Boundary, hợp đồng C3 kiểm định chặt, đánh giá Doc/Boundary,
bootstrap ghép cặp và runner/notebook Kaggle–Colab. ST1–ST3 đã được TV1 phát hành
trong data-v1 theo `data/README.md`; không dựng lại hoặc thay đổi dữ liệu đã đóng băng.

Đã kiểm tra gói Kaggle `tv5_handover.zip` ngày 14/12/2026: checkpoint thật seed 42,
7 epoch (best epoch 4), đủ 1.237 dự đoán Test raw/step và 96 báo cáo đánh giá.
Kết quả tổng hợp nằm trong `reports/tv5_results/`. Checkpoint đã upload HF revision
`97bd0e77c80fb0295d40d097ca0a69f2d559365f`, path `phobert_boundary/best_model.pt`.
Smoke adapter Fast TV6 với model Doc + Boundary thật đạt 20/20 mẫu CPU;
chưa nghiệm thu Docker/web UI. PhoBERT Boundary có MAE kém baseline
cắt giữa bài, cần ghi rõ giới hạn này thay vì coi checkpoint là đã đạt chất lượng.

## Chạy trên Kaggle hoặc Colab

Mở `scripts/kaggle_colab_tv5.ipynb`, bật GPU và Internet, thêm secret `HF_TOKEN`
có quyền đọc `DLProject05/vi-mixed-ai-detection` nếu dataset private. Notebook chứa
bản chụp code TV5 cục bộ nên không cần push GitHub trước khi chạy. Sau mỗi lần sửa
code, sinh lại bằng `python scripts/build_tv5_notebook.py`.

Các cell lần lượt kiểm thử, debug trên 20 mẫu, tải dữ liệu/predictions, huấn luyện,
đánh giá rồi đóng gói `tv5_handover.zip`. Bản review chạy sanity và ba seed
Boundary 42/43/44 với recipe v2. Dùng một GPU T4/P100. Gradient checkpointing bật,
window batch 2; nếu thiếu VRAM giảm xuống 1 trong `scripts/run_tv5.py`.

Notebook dùng `requirements-tv5.txt` độc lập. Không cài chung `requirements.txt`
hiện tại: file đó yêu cầu huggingface_hub>=2 trong khi transformers 4.47 cần hub<1.

Chạy bằng CLI ở thư mục gốc repo:

```bash
python -m pip install -r requirements-tv5.txt
python -m pytest tests/test_tv5_evaluation.py tests/test_tv5_boundary.py -q
python scripts/run_tv5.py train --debug --epochs 1 --device cuda
python scripts/download_data.py --subdir processed calib stress_test preds
python scripts/run_tv5.py train --epochs 10 --seeds 42 --device cuda
python scripts/run_tv5.py evaluate-all
```

Điều khiển âm: `python scripts/run_tv5.py train --shuffle-labels --epochs 10`.
Chỉ đảo nhãn câu của Train; Val giữ nguyên. Xuất AUROC **mức câu** trên Val, kỳ vọng
gần 0.5; không ép kết quả pass và không trộn checkpoint đối chứng vào đánh giá chính.
Đối chứng AUROC mức tài liệu cho TV3 vẫn cần chạy riêng trong pipeline TV3.

## Kiến trúc Boundary

- PhoBERT `vinai/phobert-base-v2`; tách từ PyVi giống train/inference.
- Cửa sổ tối đa 5 câu (cấu hình 3–5), stride 1 câu; tối đa 256 subword có special token.
- Nếu vượt giới hạn, chia thành chunk token để giữ đủ mọi câu, kể cả câu dài và đuôi bài.
  Chunk thực tế có thể ít hơn 3 câu; không cắt bỏ nhãn hoặc lặp điểm cuối để bù đuôi.
- Mean pooling token trong mỗi câu/cửa sổ; lấy trung bình các biểu diễn trùng câu;
  BiLSTM hai chiều và linear tạo xác suất AI từng câu; BCE trên câu thật.
- Fine-tune toàn encoder; chọn checkpoint bằng Val BCE, early stopping; không đọc
  Test/Calib/Stress khi chọn model. Có gradient accumulation và clipping.
- Xuất `*_raw_<split>.jsonl` và `*_step_<split>.jsonl`; bản raw dùng nhãn câu độc lập
  p>=0.5; bản step dùng decoder O(N) của TV4. `doc_score=null` cho model Boundary.

## Bàn giao cho TV6

```python
from pathlib import Path
from src.models.boundary_phobert import PhoBERTBoundary

boundary = PhoBERTBoundary.from_checkpoint(Path("weights/phobert_boundary/best_model.pt"), "cpu")
prediction = boundary.predict_sentences(sentences)
# prediction.sentences giữ đúng danh sách đầu vào; prediction.sent_probs cùng độ dài.
```

`PhoBERTBoundary` là `torch.nn.Module`, hỗ trợ `.to('cpu').eval()`. Khi có
`app.inference_pipeline`, hàm trả đúng lớp `BoundaryPrediction` mà FastPredictor
của nhánh TV6 yêu cầu. Khi không có app, dùng dataclass tương đương trong module.
Checkpoint `.pt` chứa cả encoder config, state dict và tokenizer; có thể tải riêng
file `.pt`, tokenizer sẽ được phục hồi cạnh checkpoint và load offline.

Sau khi huấn luyện xong mới điền path/revision thật vào manifest weights TV6, đăng
ký Fast, chạy smoke 20 mẫu và kiểm tra RAM/inference/Docker. Không thay placeholder
bằng đường dẫn hoặc revision chưa tồn tại. Chưa tự upload weights hay push GitHub.

## Quy ước đánh giá

- AUROC, Macro-F1, Accuracy, Balanced Accuracy; ngưỡng Youden chọn trên Val core.
- TPR tại ngưỡng mục tiêu 1% FPR chọn trên **Val-Calib**, không chọn lại trên Test.
  FPR thực tế có thể khác 1%; đo trên Human Core Test + Test-Calib và tách miền;
  báo cáo số mẫu thực tế (đầy đủ data-v1 sẽ là 820).
- Sentence-F1: micro F1, lớp dương AI, toàn Core Test. MAE/Acc@0/1/2 chỉ trên Mixed;
  Pure-doc accuracy chỉ trên bài thuần, b_hat phải đúng 0 hoặc N.
- Bootstrap percentile 95%, 1.000 lần theo **tài liệu**, phân tầng nhãn tài liệu;
  ngưỡng giữ cố định. So sánh ghép cặp dùng cùng indices; mỗi model dùng ngưỡng riêng.
  Metric không xác định là null; ghi số replicate hợp lệ, không biến thành 0.
- Tách ID/OOD (kèm CI), miền, generator×doc_type, vị trí ranh giới và độ dài **token**
  khi có `data/token_counts/<split>.json` do notebook tạo bằng PhoBERT+PyVi.
- Baseline b=round(0.5N) và b=round(median(b/N trên toàn Train core) × N).
- ST1/ST2/ST3: Doc-only; ST3 so từng rewrite_stage với cùng nhóm Human.
- Kiểm tra ID, coverage chính xác, xác suất hữu hạn, số câu, b_hat và bất biến C1.
  Lưu commit, hash code/dữ liệu/predictions, seed và version dữ liệu.

CLI chi tiết:

```bash
python -m src.evaluation.evaluate calibrate --help
python -m src.evaluation.evaluate evaluate --help
```

So sánh hai Doc model: `evaluate --compare-preds B_test.jsonl
--compare-thresholds B_thresholds.json` cùng các tham số model A.
So trước/sau decoding: `--task boundary --decoding step --compare-preds raw_test.jsonl
--compare-decoding raw`. Runner tự làm so sánh này nếu có cặp file raw/step.

`reports/tv5_results/manifest.json` liệt kê báo cáo đã chạy và artifact còn thiếu.
`seed_summary.json` tổng hợp mean/std của các seed thực sự có predictions, kèm số
seed thực tế; không mặc định coi một seed là kết quả của ba seed.
Kết quả nhiều seed Doc/ablation do TV3 xuất cần được cung cấp đủ C3 để đánh giá;
runner không suy đoán kết quả từ hình vẽ hoặc điền số giả khi thiếu file.
