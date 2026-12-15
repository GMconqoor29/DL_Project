# TV5 — Kết quả Kaggle data-v1

**Problem 1 đã chạy lại trên dữ liệu thật:** 30 báo cáo Core Test được chia theo
`eval_track`: ID 389 bài/170 Người, OOD 848 bài/150 Người. Giữ nguyên C3 và ngưỡng
Val; hash dữ liệu/dự đoán và metric overall đều được kiểm tra không đổi. Bảng chính
đã cập nhật. 66 báo cáo Stress không chịu ảnh hưởng được giữ nguyên từ lượt gốc.
Không sử dụng breakdown ID/OOD trong ZIP cũ; dùng báo cáo HF đã sửa theo manifest.

Các JSON được lấy từ `tv5_handover.zip` do người dùng tải từ lượt chạy Kaggle.
Xác minh ngày 14/12/2026: ZIP qua CRC, 8 hash nguồn khớp code TV5; checkpoint
đọc an toàn bằng weights_only, 209 tensor hữu hạn. Đây là kết quả thật, tách khỏi
các kiểm thử offline dùng encoder nhỏ.

Điểm bắt đầu review:

- [Báo cáo triển khai và giới hạn](../TV5_IMPLEMENTATION_REPORT.md).
- [Lịch sử Train/Val seed 42](training_history_seed42.json): best epoch 4 trong 7 epoch.
- [Bảng chính đã sửa](main_summary.json): metric tổng thể và ID/OOD đúng.
- [Paired bootstrap](paired_summary.json): 4 cặp model, 1.000 replicate/cặp.
- [HF checkpoint/C3 revisions](hf_handover_manifest.json).
- [HF reports revisions](hf_reports_manifest.json).
- [Fast CPU smoke thật](fast_real_smoke.json): 20/20 mẫu, không mock.
- [Tổng hợp seed Doc/Hybrid](seed_summary.json).
- [Manifest](manifest.json): 96 evaluation reports, 30 model/biến thể, missing=[].
- [Hash nguồn tại thời điểm chạy](source_manifest.json).

Không có weights, token hay C3 đầy đủ trong thư mục này. Checkpoint dùng cho TV6 là
`weights/phobert_boundary/phobert_boundary_seed42/best_model.pt` trong ZIP bàn giao,
không phải bản `seed42_debug`. Weights và C3 đã có trên hai repo HF của nhóm;
cần dùng đúng revision trong manifest. Các đường dẫn `/kaggle/working/...` trong JSON là provenance
của lượt chạy, không phải đường dẫn có sẵn trên máy người review.

Theo review PR #19, JSON chi tiết đã được bỏ khỏi Git để giảm diff. Bản đầy đủ
của lượt cũ còn trong ZIP bàn giao và `reports/tv5_archive/` ở local (gitignored).
Bản đầy đủ đã sửa và paired comparisons được upload HF theo nhóm tối đa 10 file
mỗi commit. Xem `hf_reports_manifest.json` để biết revision đã thành công.

PhoBERT step: Sentence-F1=0.8639, MAE=2.3378 câu; baseline giữa bài MAE=2.0309.
Đã có paired bootstrap trực tiếp và Fast smoke CPU thật. Đối chứng đảo nhãn thật,
recipe v2 đủ 3 seed và nghiệm thu Docker/web UI vẫn chưa hoàn tất.
