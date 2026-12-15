# TV5 review v2 — kết quả ba seed và sanity

Nguồn: `tv5_handover (1).zip` do người dùng cung cấp từ Kaggle. Đây là ba **seed**
42/43/44, không phải ba epoch. Recipe v2 dùng encoder LR 2e-5, head LR 1e-3,
weight decay 0.01 và linear warmup 10%. Run commit: `bedea35`; hash nguồn và dữ liệu
được giữ trong [provenance](training/run_provenance.json).

## Kiểm tra đầu ra

- ZIP 372 file, khoảng 2.37 GiB, CRC hợp lệ.
- Ba checkpoint chính thức và checkpoint shuffled đều đọc được, mỗi checkpoint
  có 209 tensor hữu hạn và 5 file tokenizer nhúng. Không commit weights lên Git.
- Mỗi seed có đủ 1.237 C3 Test; 14.701 câu. Đã tính lại metrics từ C3, khớp báo cáo.
- Core Test chia đúng eval_track: ID 389 bài, OOD 848 bài.
- 100 báo cáo đánh giá, 12 báo cáo paired comparisons; manifest gốc không thiếu artifact.
- Xem [metric từng seed](main_summary.json), [mean/std](seed_summary.json),
  [lịch sử và recipe](training/) và [paired summaries](paired_summary.json).

## Kết quả sau step decoding

| Seed | Epoch chạy | Epoch được chọn | Val BCE thấp nhất | Sentence-F1 | MAE (câu) |
|---|---:|---:|---:|---:|---:|
| 42 | 4 | 1 | 0.9313 | 0.7850 | 3.8977 |
| 43 | 5 | 2 | 1.2468 | 0.8217 | 3.0212 |
| 44 | 5 | 2 | **0.6387** | 0.8595 | 2.1853 |

Mean ± population std của ba seed: Sentence-F1 **0.8221 ± 0.0304**;
MAE **3.0347 ± 0.6991**. Std qua seed không phải CI bootstrap qua tài liệu.
Seed 44 được chọn bằng **Val BCE**, không chọn bằng Test. Dao động seed còn lớn.

## So với lượt v1 và các đối chứng

V2 seed44 MAE=2.1853, v1 seed42 MAE=2.3378. Paired delta v2-v1=-0.1525 câu,
CI95 [-0.3441, 0.0185] chứa 0: chưa có bằng chứng rõ MAE cải thiện. Sentence-F1
delta=-0.0044, CI95 [-0.0140, 0.0050]. Pure-doc accuracy giảm 0.0431, CI95
[-0.0707,-0.0160]. So sánh hai checkpoint khác seed không tách riêng tác động recipe.
Xem [paired v2/v1](v2_vs_v1.json).

Seed44 vẫn kém baseline cắt giữa bài về MAE (2.0309). SeqXGPT step có MAE=1.6834,
delta so với seed44=-0.5019, CI95 [-0.7353,-0.2539]; Lite có MAE=1.5560,
delta=-0.6293, CI95 [-0.8769,-0.3541]. Không tuyên bố v2 vượt baseline hoặc SeqXGPT.

## Sanity: đã chạy, chưa nghiệm thu đạt

Shuffled control chọn epoch1, Val BCE=0.6914, **sentence AUROC=0.5770**.
Bootstrap 1.000 lần theo tài liệu, phân tầng doc_label trên 749 bài Val:
CI95 **[0.5498,0.6024]**, không chứa 0.5. Đây là AUROC **mức câu**, không phải mức bài.

Chưa xác lập hành vi gần ngẫu nhiên như yêu cầu sanity. Cần điều tra đối chứng,
tín hiệu pretrained và cấu trúc câu; kết quả này không tự chứng minh rò rỉ dữ liệu.
Xem [sanity đầy đủ](sanity_check.json). Không đánh dấu sanity đã đạt hoặc toàn bộ Issue đã xong.

## Phạm vi bàn giao

PR này chỉ bổ sung bằng chứng thực nghiệm và phân tích; không sửa code huấn luyện.
Không thay checkpoint mặc định HF/TV6, không upload artifact v2 hoặc tạo revision HF giả.
Weights, C3 và báo cáo chi tiết vẫn nằm trong ZIP; model v1 đã bàn giao trước đó giữ nguyên.
Chưa chạy smoke/Docker với checkpoint v2. Ba seed đã hoàn thành; sanity acceptance,
phân tích lỗi và quyết định checkpoint cuối vẫn còn mở. Không tune hyperparameter trên Test.
