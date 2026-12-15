# Bàn giao TV6 — 15/12/2026 (Asia/Bangkok)

## Phạm vi đã hoàn thành

Đã tích hợp Fast CPU với PhoBERT Doc TV3, PhoBERT Boundary TV5 và `step_decode` TV4; tự đăng ký Fast khi hai checkpoint và RAM khả dụng ít nhất 2 GiB. Nếu thiếu snapshot backbone riêng, Fast khởi tạo Doc từ cấu hình/tokenizer nhúng trong checkpoint Boundary rồi nạp toàn bộ trọng số Doc. Container mặc định chạy inference thật, không bật `--dev` và không chuyển ngầm sang mock.

### Bốn lỗi P0 từ review PR #17

| Lỗi | Cách sửa và bằng chứng |
| --- | --- |
| `_prepare_text()` làm mất câu kết thúc `!`, câu kết luận/CTA, câu ngắn | Tách câu bảo toàn văn bản và span sau chuẩn hóa, không gọi bộ lọc làm sạch dữ liệu TV1. Unit test bao phủ dấu `!`, câu ngắn, kết luận, dấu ba chấm, xuống dòng, câu lặp và câu cuối không dấu; probe Docker kiểm tra đủ số câu HighlightedText. |
| Nhãn `Lai` khi Boundary trả `b_hat == N` | Chỉ gán `Lai` khi Doc vượt ngưỡng và `0 < b_hat < N`; `b_hat == N` giữ kết luận cấp Doc là `AI` và UI nêu không xác định được điểm chuyển. Doc kết luận Người nhưng Boundary báo AI cũng được hiển thị rõ là hai dự đoán khác nhau. Unit test Fast/Lite/Full và UI bao phủ trường hợp biên. |
| Thanh nghi ngờ AI dùng trực tiếp `doc_score` nên mâu thuẫn với ngưỡng Youden | Hiển thị chỉ số 0–100 quy đổi theo ngưỡng quyết định của checkpoint, mốc 50 là ngưỡng; màu theo nhãn Doc. UI ghi cả score gốc và ngưỡng, nói rõ chỉ số không phải xác suất tài liệu do AI viết. Unit test và 4 request Gradio kiểm tra điểm, màu và kết luận. |
| Gradio 5/6 khác vị trí tham số `css`, `theme` | Đặt tham số theo chữ ký `Blocks`/`launch` của phiên bản đang cài. Unit test kiểm tra hai API; Docker thật chạy Gradio 5.49.1, local smoke chạy Gradio 6.33.0. |

### Checkpoint đã xác minh

| Model | Path trong `DLProject05/vi-mixed-ai-weights` | Revision | SHA-256 |
| --- | --- | --- | --- |
| PhoBERT Boundary, seed 42 | `phobert_boundary/best_model.pt` | `97bd0e77c80fb0295d40d097ca0a69f2d559365f` | `0b98167bde41e5bc9ec309a76327d44d073d3cc1cb5653088d9e527a46d77031` |
| PhoBERT Doc, seed 43 | `phobert_doc/best_model.pt` | `15a841e0141134efb84090794f3d378b7d827b4e` | `e8a7ad836ea4933283db27deff27a876ed6bc304ed0767ede875b6e5f5c96e89` (đo trong Docker) |

Boundary SHA-256 khớp manifest TV5 và được kiểm khi tải/trước khi đăng ký Fast. Ngưỡng Doc đọc từ checkpoint là `val_youden_thr = 0.9757161305979631`. Không có weights `.pt` trong commit.

## Kết quả kiểm thử

| Phạm vi | Kết quả |
| --- | --- |
| Unit/regression TV6, không tính real smoke | 53 PASS, 0 FAIL, 0 SKIP; 66 subtest PASS; gồm test tương thích Gradio |
| Fast real smoke offline CPU | 2 PASS, 0 FAIL, 0 SKIP; 20/20 mẫu (7 Human, 5 AI, 8 Mixed), thêm 3 lượt lặp cùng model |
| Suite toàn dự án, không lặp real smoke | 93 PASS, 0 FAIL, 0 SKIP; 90 subtest PASS; 2 cảnh báo deprecation LightGBM từ TV3 |
| Tổng test case khác nhau toàn dự án | 95 PASS, 0 FAIL, 0 SKIP; 130 subtest PASS |
| Docker CPU và Web UI thật | Build/chạy thành công, HTTP 200, Fast hiện trong dropdown, endpoint `/analyze` trả 4/4 kết quả suy luận thật sau rebuild; `pip check` đạt |

Real smoke chạy với `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, không dùng mock. Cả 20 mẫu được kiểm tra hợp đồng C1, số câu/xác suất, xác suất hữu hạn, `b_hat == step_decode(sent_probs)`, nhãn, boundary và span. Lượt 14/12: khám phá mode/nạp Boundary 18.224 giây; nạp Doc 3.352 giây; trung vị inference 20 mẫu 4.519 giây; tổng 101.725 giây. RSS tiến trình Windows sau nạp model 2,092.6 MiB, sau 20 mẫu 2,123.3 MiB, sau 3 lượt lặp 2,124.5 MiB. Lượt chạy lại 15/12: khám phá 16.750 giây, nạp Doc 3.365 giây, trung vị 4.580 giây, tổng 91.621 giây; RSS trước inference 2,092.9 MiB, sau 20 mẫu 1,249.5 MiB, sau lặp 1,126.5 MiB. RSS thay đổi theo thu hồi bộ nhớ của tiến trình/OS; đây không phải RAM container hoặc kiểm định rò rỉ dài hạn.

Docker lần đầu tải checkpoint từ Hub; lần rebuild tái sử dụng cache. Snapshot `vinai/phobert-base-v2` trả 403 với token hiện có, nhưng Fast dùng cấu hình/tokenizer trong Boundary và vẫn suy luận. Container sau rebuild có lúc đo khoảng 2.864 GiB / 7.6 GiB. Container cũ từng thoát mã 137 khi chủ động recreate; nguyên nhân chưa xác định. Ngày 15/12 kiểm tra lại: container `Up`, `/config` HTTP 200, 4/4 request Fast đạt. [Probe Docker](tv6_docker_acceptance_probe.py) lưu cách kiểm tra API; [báo cáo tích hợp](tv6_integrated_test_report_2026-12-14.md) và [nghiệm thu Docker/Web UI](tv6_docker_web_acceptance_2026-12-14.md) lưu số đo và lệnh.

## Giới hạn chất lượng và phạm vi nghiệm thu

TV5 công bố PhoBERT Boundary step trên Core Test: Sentence-F1 **0.8639**, MAE Mixed **2.3378 câu** (CI95 **[2.1089, 2.5575]**). Baseline cắt giữa bài có MAE Mixed **2.0309 câu**; SeqXGPT step có MAE Mixed **1.6834 câu**. TV5 ghi nhận dấu hiệu overfit; hiện mới có một seed Boundary thật, chưa chạy đối chứng đảo nhãn thật và recipe v2 ba seed. Không đổi các kết quả này, không tuyên bố PhoBERT Boundary chính xác hơn baseline. Smoke 20/20 và API 4/4 chỉ là kiểm tra hoạt động, không phải accuracy hay đánh giá chất lượng mô hình.

Lite chưa có inference thật vì thiếu snapshot PhoBERT và RAM khả dụng dưới ngưỡng 8 GiB. Full và Docker GPU chưa có inference thật vì môi trường không có CUDA/VRAM cần thiết. Đây là giới hạn phạm vi demo đã ghi trong PR, không được tính là kiểm thử đạt cho hai mode đó. Trạng thái PR cần reviewer xác nhận; báo cáo này không thay quyết định merge.
