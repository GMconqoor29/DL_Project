# Báo cáo kiểm thử Web Demo TV6

Ngày 12/12/2026 (Asia/Bangkok).

| Nhóm | Đạt | Lỗi | Chưa chạy / skip | Kết quả |
|---|---:|---:|---:|---|
| Suite Python TV1–TV6 (`PYTHONUTF8=1`, pytest) | 71 | 0 | 1 | 65 subtest đạt; smoke Fast thật bị skip |
| Docker: build, chạy, HTTP 200, restart | 4 | 0 | 0 | `localhost:7860` trả HTTP 200 trước và sau restart |
| Docker: tải weights lần đầu, tái sử dụng cache weights | 0 | 0 | 2 | Chưa thể tải checkpoint Fast |

Smoke test mới đọc đúng 20 mẫu `data/sample_debug.jsonl` (7 Human, 5 AI, 8 Mixed) qua `full_text` và kiểm tra mọi kết quả inference thật khi Fast có thể chạy. Hiện test này **chưa thực thi inference**: `phobert_boundary.path` trong `config/weights_manifest.json` là `null`, chưa có source/model TV5 cung cấp `predict_sentences`, và Fast chưa được đăng ký tự động. Checkpoint PhoBERT Doc của TV3 đã có cục bộ. Không dùng mock để thay thế kết quả model.

Unit test có mock đã kiểm tra đầu vào rỗng, dưới 50 từ, dưới 3 câu, văn bản tiếng Việt có ký tự đặc biệt/khoảng trắng, ba loại nhãn, độ dài `sent_probs`, NaN/Inf, boundary ngoài `[0, N]`, phép đổi boundary sang số thứ tự câu, thiếu checkpoint/HF_TOKEN, lazy loading và phần cứng không hỗ trợ. Adapter Fast mock xác nhận Doc chỉ load một lần; adapter Lite/Full dùng extractor một lần trong mỗi request. Các phép đo inference thật và tăng RAM qua nhiều dự đoán liên tiếp **chưa chạy**.

Docker CPU build thành công. Container có hai volume cho checkpoint và HF cache. Log ở cả hai lần khởi động đều dừng chuẩn bị Fast vì thiếu đường dẫn checkpoint TV5; giao diện vẫn mở và ẩn Fast. Vì không có weights tải vào volume, **chưa thể xác nhận cache weights được tái sử dụng**. RAM container lúc nhàn rỗi đo được khoảng 114.2 MiB; đây không phải RAM khi inference.

Suite chung ban đầu thiếu `pytest`, `matplotlib`, `lightgbm` và gặp lỗi mã hóa console Windows ở subprocess TV2. Sau khi cài dependency vào `.venv` và chạy với `PYTHONUTF8=1`, suite đạt 71/71 test đã chạy. Có 2 cảnh báo deprecation của LightGBM trong TV3, không sửa code TV1–TV5.

**Còn cần hoàn thành:** TV5 bàn giao boundary checkpoint/source; xác minh đường dẫn và cấu hình Fast, đăng ký Fast khi tài nguyên có đủ; chạy lại smoke 20 mẫu và đo thời gian khởi động, inference, RAM qua nhiều lần dự đoán; kiểm tra Docker tải weights lần đầu và tái sử dụng cache sau restart.
