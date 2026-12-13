# Báo cáo triển khai TV5 — cập nhật 14/12/2026

## Đã thực hiện

1. `src/models/boundary_phobert.py`: PhoBERT cửa sổ nhiều câu, PyVi, token mean pooling,
   trung bình cửa sổ trùng, BiLSTM, fine-tune end-to-end, early stopping trên Val,
   gradient accumulation/checkpointing, xuất C3 raw và step. Không bỏ câu dài/đuôi bài.
2. Checkpoint tự chứa config, weights và tokenizer; load offline; interface
   `predict_sentences` tương thích kiểu dữ liệu FastPredictor của nhánh TV6.
3. `src/evaluation/metrics.py`: kiểm định C1/C3, AUROC/Macro-F1/Accuracy/Balanced
   Accuracy, ngưỡng Youden từ Val core, ngưỡng mục tiêu 1% FPR từ Val-Calib;
   Sentence-F1, MAE, Acc@0/1/2, Pure-doc accuracy; baseline ranh giới.
4. `src/evaluation/bootstrap.py`: bootstrap phân tầng theo tài liệu, CI percentile
   95%, mặc định 1.000 lần; paired bootstrap cùng indices và ngưỡng riêng từng model.
5. `src/evaluation/evaluate.py`: CLI hiệu chỉnh/đánh giá tách biệt; phân rã ID/OOD,
   miền, generator×doc_type, độ dài token, vị trí ranh giới; FPR Human Core Test +
   Test-Calib; ST1–ST3 Doc-only; kiểm tra coverage và lưu hash nguồn/dữ liệu/dự đoán.
6. `scripts/run_tv5.py`: chạy huấn luyện và đánh giá các model có đủ artifact;
   so raw/step ghép cặp; thống kê nhiều seed và liệt kê artifact thiếu. Có điều
   khiển đảo nhãn Train để kiểm tra AUROC mức câu trên Val, tách khỏi benchmark chính.
7. `scripts/kaggle_colab_tv5.ipynb`: notebook tự chứa code TV5, pin commit nền,
   kiểm tra hash, đọc secret, chạy debug trước dữ liệu thật và đóng gói bàn giao.
   Không phụ thuộc việc code mới đã được push GitHub.
8. Thêm requirements riêng, test, hướng dẫn TV6 và cập nhật README/kế hoạch C3.
   Không dựng lại ST1–ST3 vì dữ liệu này đã được phát hành theo tài liệu data-v1.

## Kiểm thử đã chạy

Môi trường riêng `.venv-tv5`: Python 3.12.14, PyTorch 2.6.0 CPU,
Transformers 4.47.1, PyVi 0.1.1.

```text
python -m pytest tests/test_tv5_evaluation.py tests/test_tv5_boundary.py tests/test_tv4_boundary.py -q
22 passed, 29 subtests passed in 228.41s
```

- Đối chiếu metric với trường hợp tính tay; AUROC có điểm bằng nhau; thiếu lớp.
- Từ chối C3 trùng/thiếu ID, NaN, sai số câu, boundary ngoài giới hạn và C1 sai nhãn.
- Ngưỡng hiệu chỉnh xử lý ties và từ chối dùng Test thay Val.
- Bootstrap lặp lại được; hai model giống nhau có CI hiệu số bằng 0; mỗi model
  dùng ngưỡng riêng. So sánh raw dùng nhãn câu độc lập, không dựng lại từ b_hat.
- FPR kết hợp Test-Calib, phân nhóm token và ST3 đúng split thực tế của repo.
- Forward/backward với encoder BERT rất nhỏ ngẫu nhiên, gradient về encoder/LSTM;
  đủ mọi câu dài, không thay đổi dự đoán khi đổi window batch size.
- Lưu/đọc checkpoint offline kể cả khi chỉ còn file .pt, không có thư mục tokenizer.
- Huấn luyện CLI một epoch bằng encoder nhỏ trên đủ `sample_debug.jsonl`, xuất C3
  cho 20 mẫu, kiểm định coverage và từ chối dùng dữ liệu held-out để train.
- Kiểm tra notebook là JSON hợp lệ, mọi code cell biên dịch được, snapshot và hash
  khớp code cục bộ; `git diff --check` không phát hiện lỗi khoảng trắng.

**Những kiểm thử dùng encoder nhỏ là kiểm thử kỹ thuật. Không phải kết quả
PhoBERT thật và không được dùng làm benchmark của đồ án.**

## Kết quả Kaggle thật đã kiểm tra

Nguồn: `tv5_handover.zip` do người dùng tải từ Kaggle; 319 file, khoảng 972 MiB.
ZIP qua kiểm tra CRC, hash 8 file nguồn khớp code TV5 tại thời điểm chạy. Checkpoint
đọc bằng `torch.load(weights_only=True)`, 209 tensor đều hữu hạn và có tokenizer nhúng.

- Data-v1, seed 42, 7 epoch; early stopping sau 3 epoch không cải thiện.
- Checkpoint tốt nhất: epoch 4, Val BCE **0.8354763**; kích thước 546.099.611 byte.
- Hai file C3 raw/step đều có 1.237 ID duy nhất và 14.701 xác suất câu hợp lệ.
- 96 báo cáo cho 30 model/biến thể, manifest `missing=[]`. Điều này xác nhận đủ
  artifact theo runner, không có nghĩa mọi mục nghiệm thu của project đã hoàn thành.
- Có đánh giá ST1–ST3, FPR trên 820 Người, ablation Doc và tổng hợp 3 seed Doc/Hybrid.
- Có bootstrap 1.000 lần và so sánh ghép cặp raw/step. Các JSON kết quả được lưu ở
  `reports/tv5_results/`; weights và C3 lớn giữ trong ZIP ngoài GitHub.

| Model Boundary | Sentence-F1 | MAE Mixed (câu) | Acc@0 | Acc@1 | Acc@2 | Pure-doc accuracy |
|---|---:|---:|---:|---:|---:|---:|
| PhoBERT raw | 0.8643 | 2.4054 | 0.2471 | 0.4768 | 0.6564 | 0.6940 |
| PhoBERT step | 0.8639 | 2.3378 | 0.2548 | 0.4923 | 0.6680 | 0.7065 |
| SeqXGPT step | 0.8942 | 1.6834 | 0.2741 | 0.5656 | 0.7722 | 0.7260 |
| SeqXGPT Lite step | 0.8956 | 1.5560 | 0.3687 | 0.6544 | 0.7896 | 0.6982 |
| Baseline cắt giữa bài | 0.6574 | 2.0309 | 0.1583 | 0.4614 | 0.6873 | 0.0000 |

PhoBERT step có MAE CI95 **[2.1089, 2.5575]**, Sentence-F1 CI95 **[0.8519, 0.8763]**.
MAE cải thiện so với raw là -0.0676 câu nhưng CI hiệu số **[-0.1478, 0.0156]** chứa 0,
chưa chứng minh cải thiện rõ theo CI này. Pure-doc accuracy tăng 1.25 điểm phần trăm,
CI hiệu số [0.0028, 0.0222].

**Giới hạn:** PhoBERT định vị ranh giới kém baseline giữa bài và SeqXGPT; Train loss
giảm mạnh trong khi Val loss cao/dao động là dấu hiệu overfit. Không chọn lại
hyperparameter trên Test sau khi đã đọc các kết quả này. Một seed Boundary không
cho phép kết luận về độ ổn định nhiều seed; không dùng std=0 từ một seed như bằng
chứng ổn định. Chênh lệch giữa model khác nhau mới là đối chiếu số liệu, chưa có
paired bootstrap trực tiếp PhoBERT Boundary với SeqXGPT trong gói này.

## Chưa chạy / còn phụ thuộc

- Đối chứng nhãn xáo trộn thật.
- Paired bootstrap trực tiếp giữa PhoBERT Boundary và SeqXGPT; so sánh Doc giữa model.
- Phân tích lỗi định tính và hoàn thiện nội dung báo cáo đồ án.
- Công bố checkpoint lên HF với revision thật và tích hợp trên nhánh TV6.
- Kiểm thử Fast với model thật, Docker, latency và RAM.

## Bước tiếp theo

Bàn giao checkpoint thật từ ZIP cho TV6, chạy smoke Fast 20 mẫu và kiểm tra vận hành.
Hoàn thiện các đối chứng/so sánh còn thiếu và ghi rõ hạn chế chất lượng Boundary.

Chi tiết lệnh và giao diện tích hợp: `docs/TV5_HANDOVER.md`.
