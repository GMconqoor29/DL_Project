# Xử lý review PR #19

## Đã sửa trong code

- Core Test chia bằng `eval_track`; thiếu giá trị hợp lệ thì dừng thay vì đưa
  Người OOD sang ID. Regression test kiểm tra 389/848 bài và 170/150 Người.
- Optimizer tách encoder LR 2e-5 và head LR 1e-3; weight decay 0.01 được ghi rõ;
  linear warmup 10% rồi decay. AdamW cũ đã có weight_decay mặc định 0.01, nên đây
  không phải thay đổi từ weight decay bằng 0. Chưa khẳng định recipe mới tốt hơn.
- Log Train/Val mỗi 50 bài có thời gian còn lại ước tính; checkpoint có recipe JSON.
- Notebook chạy debug, sanity shuffled-labels, rồi đủ seed 42/43/44; giữ Val để
  chọn epoch/seed. Không dùng Test để quyết định cấu hình hoặc seed được bàn giao.
- CLI paired bootstrap cho Hybrid/PhoBERT Doc, Hybrid Lite/PhoBERT Doc,
  SeqXGPT/PhoBERT Boundary và SeqXGPT Lite/PhoBERT Boundary.
- CLI tạo C3 giả có tiền tố `fake_tv5_` để test interface, không lẫn benchmark.
- Bỏ JSON chi tiết khỏi Git; vẫn giữ bản local gitignored và ZIP gốc. GitHub giữ
  manifest, seed summary, source manifest, train history và bảng metric tổng thể.

## Thao tác khi có dữ liệu/quyền HF

Local đã tải được Train/Test gốc và xác minh các nhóm eval_track. Lệnh download HF có thể trả
thư mục cũ khi remote không truy cập được; luôn kiểm tra file thật, không chỉ exit 0.
Không dựng lại ground truth từ xác suất hoặc nhãn dự đoán để thay dữ liệu thật.

```bash
# Tải các nguồn đầu vào qua HF; hoặc bổ sung từ Kaggle:
python scripts/download_data.py --subdir processed calib stress_test preds reports/tv5
python scripts/rerun_tv5_id_ood.py --handover PATH_TO/tv5_handover.zip
python scripts/compare_tv5_models.py

# Bàn giao checkpoint/C3 thật đang có; token cần quyền ghi hai repo của nhóm:
python scripts/publish_tv5_handover.py --handover PATH_TO/tv5_handover.zip

# Nếu có corrected results, upload cùng checkpoint/C3:
python scripts/publish_tv5_handover.py --handover PATH_TO/tv5_handover.zip --reports-dir reports/tv5_corrected
```

Lệnh publish không tự tạo repo hoặc thay quyền chia sẻ. Nó chỉ ghi vào
`DLProject05/vi-mixed-ai-weights` và `DLProject05/vi-mixed-ai-detection`, từ chối
checkpoint debug/shuffled, kiểm tra tokenizer/tensor, và ghi SHA thực vào manifest.
Nếu upload dataset lỗi sau model upload, manifest vẫn giữ revision model đã thành công.
Không gửi token vào chat; cấu hình HF_TOKEN qua môi trường/.env (gitignored) hoặc
Kaggle Secret. Quyền đọc model/dataset chưa đủ để upload.

## Chạy GPU và bàn giao TV6

Import lại notebook `scripts/kaggle_colab_tv5.ipynb` mới. Bật GPU/Internet và
HF_TOKEN đã có quyền đọc PhoBERT/data-v1. Dùng Save & Run All để chạy nền sau khi
debug thành công; mặc định dùng một GPU. Sanity và 3 seed là các lượt train mới,
không phải resume của recipe cũ. Notebook lưu weights/predictions/results trong ZIP.

Cell publish mặc định PUBLISH=False để lượt train không thất bại vì token chỉ có
quyền đọc. Khi có quyền ghi, bật PUBLISH=True; seed được chọn theo Val BCE thấp nhất.
TV6 dùng revision thật trong manifest. Adapter Fast đã đạt smoke CPU 20/20 mẫu,
median request sau warmup khoảng 2.079 giây trên máy kiểm thử; còn cần Docker/web UI.
Không đóng Issue hoặc ghi các thực nghiệm GPU còn thiếu hoàn thành
trước khi có output thực tế.

## Trạng thái chưa hoàn tất

Đã chạy lại 30 Core reports và 4 paired comparisons thật, upload checkpoint/C3,
chạy Fast adapter CPU 20/20 mẫu. Báo cáo chi tiết được upload theo các commit nhỏ.
Chưa train recipe mới/3 seed/sanity, chưa nghiệm thu Docker/web UI. Notebook GPU
là đường chạy đã chuẩn bị, không thay thế bằng chứng thực nghiệm còn thiếu.
