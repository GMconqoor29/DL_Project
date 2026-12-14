# TV5 — Kết quả Kaggle data-v1

**Cảnh báo review problem 1:** các mục `id_ood`, `id_ood_ci95` và
`paired_difference_id_ood` trong JSON Core Test hiện tại là kết quả cũ, chia sai
150 bài Người OOD sang ID. Không sử dụng các mục này trong báo cáo cuối. Code đã
chuyển sang `eval_track`; chưa chạy lại dữ liệu thật vì local thiếu dữ liệu và
chưa có quyền đọc HF. Các metric `overall` không bị lỗi chia nhóm này ảnh hưởng.
Chạy lại bằng `scripts/rerun_tv5_id_ood.py` sau khi có data-v1; kết quả mới được
lưu riêng trong `reports/tv5_corrected/` và chỉ thay thế kết quả cũ sau khi kiểm tra.

Các JSON được lấy từ `tv5_handover.zip` do người dùng tải từ lượt chạy Kaggle.
Xác minh ngày 14/12/2026: ZIP qua CRC, 8 hash nguồn khớp code TV5; checkpoint
đọc an toàn bằng weights_only, 209 tensor hữu hạn. Đây là kết quả thật, tách khỏi
các kiểm thử offline dùng encoder nhỏ.

Điểm bắt đầu review:

- [Báo cáo triển khai và giới hạn](../TV5_IMPLEMENTATION_REPORT.md).
- [Lịch sử Train/Val seed 42](training_history_seed42.json): best epoch 4 trong 7 epoch.
- [PhoBERT raw](phobert_boundary_seed42_raw_test.json) và
  [PhoBERT step](phobert_boundary_seed42_step_test.json): metrics, CI95 và raw/step paired differences.
- [SeqXGPT](seqxgpt_step_test.json), [SeqXGPT Lite](seqxgpt_lite_step_test.json): đối chiếu số liệu.
- [Tổng hợp seed Doc/Hybrid](seed_summary.json).
- [Manifest](manifest.json): 96 evaluation reports, 30 model/biến thể, missing=[].
- [Hash nguồn tại thời điểm chạy](source_manifest.json).

Không có weights, token hay C3 đầy đủ trong thư mục này. Checkpoint dùng cho TV6 là
`weights/phobert_boundary/phobert_boundary_seed42/best_model.pt` trong ZIP bàn giao,
không phải bản `seed42_debug`. Cần công bố weights qua HF hoặc kênh bàn giao của nhóm
trước khi hoàn tất demo. Các đường dẫn `/kaggle/working/...` trong JSON là provenance
của lượt chạy, không phải đường dẫn có sẵn trên máy người review.

PhoBERT step: Sentence-F1=0.8639, MAE=2.3378 câu; baseline giữa bài MAE=2.0309.
Chưa có paired bootstrap giữa PhoBERT và SeqXGPT, đối chứng đảo nhãn thật hoặc
smoke test Fast với checkpoint thật. Xem báo cáo triển khai trước khi nghiệm thu.
