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

- Nghiệm thu sanity: đã chạy nhãn xáo trộn thật nhưng AUROC 0.5770 chưa đạt kỳ vọng.
- Recipe v2 đã chạy đủ seed 42/43/44; cần phân tích độ dao động và overfit, chưa thay model mặc định.
- Phân tích lỗi định tính và hoàn thiện nội dung báo cáo đồ án.
- Nghiệm thu Docker/web UI, auto-registration Fast và độ ổn định RAM trong phiên dài.

## Xử lý review — kết quả bổ sung thực tế

- **Problem 1:** chạy lại 30 báo cáo Core Test trên dữ liệu gốc theo eval_track;
  ID=389/170 Người, OOD=848/150 Người. Giữ nguyên C3, ngưỡng Val; xác nhận hash
  Test/C3 và toàn bộ metric overall không đổi. 66 Stress reports không liên quan
  lỗi chia nhóm được giữ nguyên. Breakdown token được tính từ tokenizer PhoBERT.
- **HF bàn giao:** checkpoint model revision `97bd0e77c80fb0295d40d097ca0a69f2d559365f`,
  path `phobert_boundary/best_model.pt`. Bốn C3 Val/Test raw/step được upload bằng
  bốn commit riêng, cuối cùng `730f54bf2e3e4aac4927c15c3054e4c336e2aa77`.
- **Paired bootstrap 1.000 lần:** Hybrid - PhoBERT Doc, AUROC delta 0.02863,
  CI95 [0.01707,0.03928]; Hybrid Lite delta 0.05090, CI95 [0.03674,0.06493].
  Macro-F1 Hybrid delta 0.00328, CI95 [-0.01750,0.02467], không rõ cải thiện.
- SeqXGPT step - PhoBERT Boundary step, MAE delta -0.65444 câu,
  CI95 [-0.90157,-0.41649]; SeqXGPT Lite delta -0.78185,
  CI95 [-1.04455,-0.51615]. Chênh lệch MAE đều có CI không chứa 0.
  Đây là kết quả trên bộ artifact/seed hiện có, không phải kết luận nhiều seed Boundary.
- **Fast smoke thật:** TV6 source revision `47ffde5f0454ae24af79e18286278626004638ef`,
  adapter Fast với checkpoint TV3 và TV5 thật, CPU, 20/20 mẫu đạt. Tổng 132.406 giây
  gồm tải/khởi tạo trong lượt kiểm thử; median request sau lượt đầu 2.079 giây.
  RSS sau request đầu/cuối khoảng 2002/2056 MiB. Đây không phải kiểm định không rò
  bộ nhớ dài hạn, không đại diện cho mọi máy và không xác nhận Docker/web UI.
- **Test code mới:** 24 tests và 29 subtests đạt. Có test LR riêng cho encoder/head,
  warmup/decay và regression ID/OOD. CLI C3 giả tạo/kiểm định đủ 20 mẫu.
- **Rút gọn Git:** báo cáo chi tiết chuyển sang HF; Git chỉ giữ bảng chính,
  paired summary, manifest/revision và báo cáo kỹ thuật. Bản ZIP/local archive vẫn giữ.

## Bước tiếp theo

TV6 dùng revision HF thật để tích hợp auto-registration và kiểm tra Docker/web UI.
Đã nhận và kiểm tra đủ ba seed recipe v2 cùng lượt sanity. Xem
[báo cáo v2](tv5_review_v2/README.md): seed44 tốt nhất theo Val, nhưng recipe mới
chưa chứng minh cải thiện và sanity AUROC 0.5770 chưa đạt kỳ vọng chance-like.
Chưa thay model HF/TV6; tiếp tục điều tra sanity và phân tích lỗi, không tune trên Test.

Chi tiết lệnh và giao diện tích hợp: `docs/TV5_HANDOVER.md`.
